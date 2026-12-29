#include "encoder.h"
#include "metalsci/core/contracts.h"
#include "metalsci/core/validation.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace metalsci::graph {
bool broadcast_shape(int na, const int64_t *a, int nb, const int64_t *b,
                     int64_t *out) {
  return broadcast_extents(na, a, nb, b, out);
}

std::vector<int> assign_slots(const std::vector<Value> &values) {
  if (values.empty() || values.size() > 1024)
    throw std::invalid_argument("invalid graph size");
  int n = values.size();
  std::vector<int> slots(n), uses(n);
  std::unordered_map<int64_t, std::vector<int>> free;
  for (int i = 0; i < n; ++i) {
    auto v = values[i];
    if (v.elements < 1 || v.elements > UINT32_MAX)
      throw std::invalid_argument("value size");
    for (auto src : {v.lhs, v.rhs}) {
      if (src < -1 || src >= i)
        throw std::invalid_argument("invalid producer");
      if (src >= 0)
        ++uses[src];
    }
  }
  for (int i = 0; i < n; ++i) {
    auto v = values[i];
    auto &candidates = free[v.elements];
    slots[i] = i;
    if (i + 1 < n && !candidates.empty()) {
      slots[i] = candidates.back();
      candidates.pop_back();
    }
    for (auto src : {v.lhs, v.rhs})
      if (src >= 0 && !--uses[src])
        free[values[src].elements].push_back(slots[src]);
  }
  return slots;
}

DynamicPlan::DynamicPlan(int rank, bool product, int axis, bool mean)
    : rank_(rank), axis_(axis), product_(product), mean_(mean) {
  if (rank < 1 || rank > 16 || (product && rank != 2 && rank != 3) ||
      axis >= rank || axis < -1 || (axis < 0 && (!product || mean)))
    throw std::invalid_argument("dynamic topology");
}
void DynamicPlan::run(Storage a, const Storage &b, const Storage &out,
                      const int64_t *dims, int64_t k) const {
  if (!dims || !a || !out || bool(b) != product_ || a == out || b == out)
    throw std::invalid_argument("dynamic operands");
  int64_t size = 1, inner = 1;
  for (int j = 0; j < rank_; ++j) {
    if (dims[j] < 1 || dims[j] > UINT32_MAX / size)
      throw std::invalid_argument("dynamic shape");
    size *= dims[j];
    if (j > axis_)
      inner *= dims[j];
  }
  const auto width = axis_ < 0 ? 1 : dims[axis_];
  if (buffer(out).num_elements() != size / width)
    throw std::invalid_argument("dynamic output");
  std::vector<Node> nodes;
  if (product_) {
    auto m = dims[rank_ - 2], n = dims[rank_ - 1],
         batch = rank_ == 3 ? dims[0] : 1;
    if (k < 1 || k > UINT32_MAX / batch / m || k > UINT32_MAX / batch / n ||
        buffer(a).num_elements() != batch * m * k ||
        buffer(b).num_elements() != batch * k * n)
      throw std::invalid_argument("dynamic matrix");
    auto target = axis_ < 0 ? out : workspace().acquire(size);
    Node mm;
    mm.step = {a, b, target, ops::linalg_matmul.code};
    mm.flags = rank_ == 3 ? ops::linalg_bmm.flags : 0;
    mm.left[0] = m;
    mm.left[1] = k;
    mm.left[2] = n;
    mm.left[3] = batch;
    nodes.push_back(mm);
    a = target;
  }
  if (axis_ >= 0) {
    if (buffer(a).num_elements() != size)
      throw std::invalid_argument("dynamic reduction");
    Node reduce;
    reduce.step = {a, {}, out, ops::sum_axis.code};
    reduce.left[0] = width;
    reduce.left[1] = inner;
    reduce.flags = mean_ ? ops::mean.flags : 0;
    nodes.push_back(reduce);
  }
  Plan(std::move(nodes)).run();
}

Plan::Plan(std::vector<Node> nodes) : nodes_(std::move(nodes)) {
  if (nodes_.empty() || nodes_.size() > 1024)
    throw std::invalid_argument("invalid graph size");
  for (auto &v : nodes_) {
    const auto &s = v.step;
    if (!s.a || !s.out || s.out == s.a || s.out == s.b || v.rank < 0 ||
        v.rank > 16)
      throw std::invalid_argument("invalid graph operand");
    int64_t dims[16];
    if (s.op <= ops::fmin.code && v.rank &&
        (!s.b || !broadcast_shape(v.rank, v.left, v.rank, v.right, dims)))
      throw std::invalid_argument("invalid broadcast");
  }
}

// The caller establishes sole adjacent use. Check both operands before
// changing either: a single transpose may feed both sides of the product.
static bool fold_transpose(const Node &view, Node &product) {
  const auto &src = view.step;
  auto &use = product.step;
  if (src.op != ops::graph_code::gather || use.op != ops::linalg_matmul.code ||
      view.rank != 2 || view.offset != 0 || view.right[0] != 1 ||
      view.right[1] != view.left[0] || view.left[0] <= 0 || view.left[1] <= 0 ||
      __int128(view.left[0]) * view.left[1] != src.a->num_elements())
    return false;

  const bool left = use.a == src.out, right = use.b == src.out;
  if (!left && !right)
    return false;
  if (left && ((product.flags & 1) || view.left[0] != product.left[0] ||
               view.left[1] != product.left[1]))
    return false;
  if (right && ((product.flags & 2) || view.left[0] != product.left[1] ||
                view.left[1] != product.left[2]))
    return false;
  if (left) {
    use.a = src.a;
    product.parameter_a = view.parameter_a;
    product.flags |= 1;
  }
  if (right) {
    use.b = src.a;
    product.parameter_b = view.parameter_a;
    product.flags |= 2;
  }
  return true;
}

Plan Plan::expression(std::vector<Node> nodes) {
  Plan result(std::move(nodes));
  std::unordered_set<MetalBuffer *> live{result.nodes_.back().step.out.get()};
  std::vector<Node> kept;
  // Kill the current definition before following operands: slots may be
  // recycled.
  for (auto it = result.nodes_.rbegin(); it != result.nodes_.rend(); ++it) {
    const auto &s = it->step;
    if (!live.erase(s.out.get()))
      continue;
    // Fold only a sole use in the immediately following live instruction.
    // Reused physical slots end the current value's lifetime at the next write.
    bool sole = !kept.empty() &&
                (s.op == ops::neg.code || s.op == ops::graph_code::gather);
    for (auto j = kept.rbegin(); sole && j != kept.rend(); ++j) {
      if (j != kept.rbegin() && (j->step.a == s.out || j->step.b == s.out))
        sole = false;
      if (j->step.out == s.out)
        break;
    }
    if (sole && kept.back().step.out != s.a && !s.b &&
        s.out->num_elements() == s.a->num_elements()) {
      auto &next = kept.back();
      auto &use = next.step;
      if (use.a == s.out && !use.b && !it->rank && !next.rank &&
          s.op == ops::neg.code && use.op == ops::abs.code) {
        use.a = s.a;
        next.parameter_a = it->parameter_a;
        live.insert(s.a.get());
        continue;
      }
      if (fold_transpose(*it, next)) {
        live.insert(s.a.get());
        continue;
      }
    }
    kept.push_back(*it);
    live.insert(s.a.get());
    if (s.b)
      live.insert(s.b.get());
  }
  std::reverse(kept.begin(), kept.end());
  return Plan(std::move(kept));
}

Plan Plan::bind_parameters(const std::vector<Storage> &inputs) const {
  std::unordered_set<MetalBuffer *> written;
  for (const auto &v : nodes_)
    written.insert(v.step.out.get());
  for (const auto &input : inputs)
    if (!input || input->dtype() != DType::F32 || written.count(input.get()))
      throw std::invalid_argument("invalid parameter storage");
  auto nodes = nodes_;
  auto replace = [&](Storage &operand, int slot) {
    if (slot == -1)
      return;
    if (!operand || slot < 0 || size_t(slot) >= inputs.size() ||
        written.count(operand.get()) ||
        operand->num_elements() != inputs[slot]->num_elements())
      throw std::invalid_argument("incompatible parameter");
    operand = inputs[slot];
  };
  for (auto &v : nodes) {
    replace(v.step.a, v.parameter_a);
    replace(v.step.b, v.parameter_b);
  }
  return Plan(std::move(nodes));
}

Plan Plan::bind(const std::vector<std::pair<Storage, Storage>> &inputs) const {
  std::unordered_map<MetalBuffer *, Storage> replacements;
  for (const auto &[src, dst] : inputs) {
    if (!src || !dst || src->num_elements() != dst->num_elements() ||
        dst->dtype() != DType::F32 ||
        !replacements.emplace(src.get(), dst).second)
      throw std::invalid_argument("invalid binding");
  }
  auto nodes = nodes_;
  for (auto &v : nodes) {
    for (auto &pair : inputs)
      if (pair.first == v.step.out || pair.second == v.step.out)
        throw std::invalid_argument("cannot bind a written buffer");
    for (auto *h : {&v.step.a, &v.step.b}) {
      auto found = replacements.find(h->get());
      if (found != replacements.end())
        *h = found->second;
    }
  }
  return Plan(std::move(nodes));
}

struct Event::Impl {
  Dispatcher dispatch{MetalContext::instance()};
  std::vector<Node> retained;
  std::shared_ptr<Event> after;
  std::once_flag completed;
  std::exception_ptr failure;

  // Destruction must drain the queue; only explicit waiters rethrow failures.
  void finish() {
    std::call_once(completed, [this] {
      try {
        dispatch.wait();
      } catch (...) {
        failure = std::current_exception();
      }
      try {
        if (after)
          after->wait();
      } catch (...) {
        failure = std::current_exception();
      }
      retained.clear();
      after.reset();
    });
  }
};
Event::Event(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Event::~Event() { impl_->finish(); }
void Event::wait() const {
  impl_->finish();
  if (impl_->failure)
    std::rethrow_exception(impl_->failure);
}
std::shared_ptr<Event> Plan::submit(std::shared_ptr<Event> after) const {
  auto job = std::make_unique<Event::Impl>();
  job->retained = nodes_;
  job->after = std::move(after); // Already committed to the same ordered queue.
  job->dispatch.begin_batch();
  for (auto &v : nodes_)
    encode_node(arithmetic(), job->dispatch, v);
  auto event = std::shared_ptr<Event>(new Event(std::move(job)));
  event->impl_->dispatch.commit();
  return event;
}
void Plan::run() const { submit()->wait(); }
void Plan::repeat(Storage initial, Storage state, int64_t repetitions) const {
  if (repetitions < 1 || initial == state)
    throw std::invalid_argument("invalid recurrence");
  const int count = nodes_.size();
  auto &lib = arithmetic();
  auto output = nodes_[count - 1].step.out;
  auto size = buffer(initial).num_elements();
  if (size < 1 || size > UINT32_MAX || buffer(state).num_elements() != size ||
      buffer(output).num_elements() != size)
    throw std::invalid_argument("recurrence operands");
  for (int i = 0; i < count; ++i)
    if (nodes_[i].step.out == initial || nodes_[i].step.out == state)
      throw std::invalid_argument("recurrence operands");
  // Keep command buffers bounded while preserving serial hazard tracking.
  const int chunk = std::max(1, 1024 / (count + 1));
  run_chunks(
      MetalContext::instance(), repetitions, chunk,
      [&](Dispatcher &disp, int64_t begin, int64_t end) {
        for (auto done = begin; done < end; ++done) {
          disp.dispatch_1d(lib.pipeline("ew_copy"),
                           {&buffer(done ? output : initial), &buffer(state)},
                           size);
          for (int i = 0; i < count; ++i)
            encode_node(lib, disp, nodes_[i]);
        }
      },
      [] { return true; });
}
} // namespace metalsci::graph

#include "../buffer_handle.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/core/contracts.h"
#include "metalsci/core/tensor.h"
#include "metalsci/core/workspace.h"
#include "metalsci/graph/expression.h"
#include "plan_adapter.h"
#include <algorithm>
#include <unordered_map>

using namespace metalsci;

void *metal_dynamic_plan(int rank, int product, int axis, int mean) {
  metalsci::capi::clear_last_error();
  try {
    return new graph::DynamicPlan(rank, product, axis, mean);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
int metal_dynamic_run(void *plan, void *a, void *b, void *out,
                      const int64_t *dims, int64_t k) {
  metalsci::capi::clear_last_error();
  if (!plan || !a || !out)
    return 2;
  try {
    static_cast<graph::DynamicPlan *>(plan)->run(
        *static_cast<BufferHandle *>(a),
        b ? *static_cast<BufferHandle *>(b) : nullptr,
        *static_cast<BufferHandle *>(out), dims, k);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void metal_dynamic_free(void *plan) {
  delete static_cast<graph::DynamicPlan *>(plan);
}

void *metal_expression_new(int arity, int count, const uint32_t *codes,
                           const uint32_t *bits) {
  metalsci::capi::clear_last_error();
  try {
    return new graph::Expression(arity, count, codes, bits);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
int metal_expression_run(void *plan, int n, void *const *inputs, void *out) {
  metalsci::capi::clear_last_error();
  return metal_expression_broadcast(plan, n, inputs, out, 0, nullptr);
}
int metal_expression_broadcast(void *plan, int n, void *const *inputs,
                               void *out, int rank, const int64_t *shapes) {
  metalsci::capi::clear_last_error();
  return metal_expression_sum(plan, n, inputs, out, rank, shapes, nullptr, 0,
                              0);
}
int metal_expression_sum(void *plan, int n, void *const *inputs, void *out,
                         int rank, const int64_t *shapes, void *sum,
                         int64_t width, int64_t inner) {
  metalsci::capi::clear_last_error();
  if (!plan || !inputs || !out || n < 1 || n > 8)
    return 2;
  try {
    std::vector<MetalBuffer *> args;
    for (int i = 0; i < n; ++i) {
      if (!inputs[i])
        return 2;
      args.push_back(static_cast<BufferHandle *>(inputs[i])->get());
    }
    static_cast<graph::Expression *>(plan)->run(
        args, **static_cast<BufferHandle *>(out), rank, shapes,
        sum ? static_cast<BufferHandle *>(sum)->get() : nullptr, width, inner);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
// Eight operand slots per stage; INT32_MIN terminates a short list.
void *metal_stages_new(int arity, int count, void *const *programs,
                       const int *operands) {
  metalsci::capi::clear_last_error();
  if (!programs || !operands || count < 1)
    return nullptr;
  try {
    std::vector<graph::Stages::Step> steps;
    for (int j = 0; j < count; ++j, operands += 8) {
      if (!programs[j])
        return nullptr;
      std::vector<int> ids;
      for (int i = 0; i < 8 && operands[i] != INT32_MIN; ++i)
        ids.push_back(operands[i]);
      steps.push_back(
          {*static_cast<graph::Expression *>(programs[j]), std::move(ids)});
    }
    return new graph::Stages(arity, std::move(steps));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
int metal_stages_run(void *plan, int n, void *const *inputs, void *out,
                     int rank, const int64_t *layouts) {
  metalsci::capi::clear_last_error();
  if (!plan || !inputs || !out || n < 1)
    return 2;
  try {
    std::vector<MetalBuffer *> args;
    for (int i = 0; i < n; ++i) {
      if (!inputs[i])
        return 2;
      args.push_back(static_cast<BufferHandle *>(inputs[i])->get());
    }
    static_cast<graph::Stages *>(plan)->run(
        args, **static_cast<BufferHandle *>(out), rank, layouts);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void metal_stages_free(void *plan) {
  delete static_cast<graph::Stages *>(plan);
}
void metal_expression_free(void *plan) {
  delete static_cast<graph::Expression *>(plan);
}

uint64_t metal_workspace_stat(int hits) {
  metalsci::capi::clear_last_error();
  try {
    return hits ? workspace().hits() : workspace().cached_bytes();
  } catch (const std::exception &e) {
    return metalsci::capi::fail(0, e.what());
  } catch (...) {
    return metalsci::capi::fail(0, "unknown error");
  }
}

void *metal_tensor_create(void *h, int rank, int64_t *sizes, int64_t *strides,
                          int64_t *offset, int strided) {
  metalsci::capi::clear_last_error();
  if (!h || rank < 1 || !sizes || !strides || !offset)
    return nullptr;
  try {
    auto storage = *static_cast<BufferHandle *>(h);
    std::vector<int64_t> dims(sizes, sizes + rank);
    auto tensor =
        strided
            ? Tensor(storage, Shape(dims), {strides, strides + rank}, *offset)
            : Tensor(storage, Shape::infer(dims, storage->num_elements()));
    std::copy_n(tensor.shape().sizes().data(), rank, sizes);
    std::copy_n(tensor.strides().data(), rank, strides);
    *offset = tensor.offset();
    return new Tensor(std::move(tensor));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void metal_tensor_free(void *h) { delete static_cast<Tensor *>(h); }

int metal_broadcast_shape(int na, const int64_t *a, int nb, const int64_t *b,
                          int64_t *out) {
  metalsci::capi::clear_last_error();
  return graph::broadcast_shape(na, a, nb, b, out) ? 0 : 2;
}

// Iterator descriptors use element strides. Missing and singleton axes never
// advance.
int metal_tensor_binary(int op, void *lhs, void *rhs, void *out) {
  metalsci::capi::clear_last_error();
  if (!lhs || !rhs || !out || op < 0 || op > ops::fmin.code)
    return 2;
  auto &a = *static_cast<Tensor *>(lhs);
  auto &b = *static_cast<Tensor *>(rhs);
  auto &dst = *static_cast<BufferHandle *>(out);
  if (dst.get() == &a.buffer() || dst.get() == &b.buffer())
    return 2;
  metal_node_t l{}, r{};
  const auto &x = a.shape().sizes();
  const auto &y = b.shape().sizes();
  if (metal_broadcast_shape(x.size(), x.data(), y.size(), y.data(), l.left))
    return 2;
  auto prepare = [&](metal_node_t &desc, const Tensor &t) {
    const auto &dims = t.shape().sizes();
    desc.rank = std::max(x.size(), y.size());
    desc.offset = t.offset();
    for (size_t i = 0; i < dims.size(); ++i)
      desc.right[desc.rank - dims.size() + i] =
          dims[i] == 1 ? 0 : t.strides()[i];
  };
  prepare(l, a);
  prepare(r, b);
  auto left = a.storage(), right = b.storage();
  l.step = {&left, &right, out, op, 0};
  return metal_layout_pair(&l, &r);
}

int metal_assign_slots(int n, const int64_t *rows, int *slots) {
  metalsci::capi::clear_last_error();
  if (n < 1 || n > 1024 || !rows || !slots)
    return 2;
  try {
    std::vector<graph::Value> values;
    values.reserve(n);
    for (int64_t i = 0; i < n; ++i)
      values.push_back({rows[3 * i], rows[3 * i + 1], rows[3 * i + 2]});
    auto result = graph::assign_slots(values);
    std::copy(result.begin(), result.end(), slots);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

using graph::Plan;
using Job = std::shared_ptr<graph::Event>;
void *metal_plan_build(const metal_node_t *data, int n, int expression) {
  metalsci::capi::clear_last_error();
  return metal_plan_parameters(data, n, expression, nullptr);
}
void *metal_plan_apply(void *p, void **inputs, int n) {
  metalsci::capi::clear_last_error();
  if (!p || !inputs || n < 1 || n > 2048)
    return nullptr;
  try {
    std::vector<BufferHandle> values;
    values.reserve(n);
    for (int i = 0; i < n; ++i)
      values.push_back(storage(inputs[i]));
    return new Plan(static_cast<Plan *>(p)->bind_parameters(values));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void *metal_plan_parameters(const metal_node_t *data, int n, int expression,
                            const int *slots) {
  metalsci::capi::clear_last_error();
  if (!data || n < 1 || n > 1024)
    return nullptr;
  try {
    std::vector<graph::Node> nodes;
    nodes.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
      nodes.push_back(decode(data[i]));
      if (slots) {
        nodes.back().parameter_a = slots[2 * i];
        nodes.back().parameter_b = slots[2 * i + 1];
      }
    }
    if (expression)
      return new Plan(Plan::expression(std::move(nodes)));
    return new Plan(std::move(nodes));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void *metal_plan_create(const metal_node_t *data, int n) {
  metalsci::capi::clear_last_error();
  return metal_plan_build(data, n, 0);
}
void metal_plan_free(void *p) { delete static_cast<Plan *>(p); }
int metal_plan_size(void *p) { return p ? static_cast<Plan *>(p)->size() : 0; }
int metal_plan_run(void *p, void *initial, void *state, int64_t steps) {
  metalsci::capi::clear_last_error();
  if (!p)
    return 2;
  try {
    auto &plan = *static_cast<Plan *>(p);
    if (!initial && !state && steps == 1)
      plan.run();
    else
      plan.repeat(storage(initial), storage(state), steps);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void *metal_plan_bind(void *p, void **from, void **to, int n) {
  metalsci::capi::clear_last_error();
  if (!p || !from || !to || n < 1 || n > 2048)
    return nullptr;
  try {
    std::vector<std::pair<BufferHandle, BufferHandle>> inputs;
    inputs.reserve(n);
    for (int i = 0; i < n; ++i)
      inputs.emplace_back(storage(from[i]), storage(to[i]));
    return new Plan(static_cast<Plan *>(p)->bind(inputs));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void *metal_plan_submit(void *p, void *after) {
  metalsci::capi::clear_last_error();
  if (!p)
    return nullptr;
  try {
    return new Job(static_cast<Plan *>(p)->submit(
        after ? *static_cast<Job *>(after) : nullptr));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
int metal_event_wait(void *p) {
  metalsci::capi::clear_last_error();
  if (!p)
    return 2;
  try {
    (*static_cast<Job *>(p))->wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void metal_event_free(void *p) { delete static_cast<Job *>(p); }

#include "metalsci/ops/tensor_ops.h"
#include "metalsci/core/contracts.h"
#include "metalsci/core/validation.h"
#include "metalsci/graph/plan.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/cholesky.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/ops/resident_solve.h"
#include "metalsci/runtime/dispatcher.h"

namespace metalsci {
namespace {
void dense(const Tensor &a) {
  checked_extent(a.shape().numel());
  if (a.offset() || a.strides() != a.shape().strides() ||
      a.buffer().num_elements() != a.shape().numel())
    throw std::invalid_argument("expected full contiguous Tensor");
}
Tensor execute(graph::Node node, Shape shape) {
  checked_extent(shape.numel());
  auto out = MetalContext::instance().alloc(shape.sizes(), DType::F32);
  node.step.out = out;
  graph::Plan({node}).run();
  return Tensor(out, std::move(shape));
}
} // namespace

Tensor add(const Tensor &a, const Tensor &b) {
  dense(a);
  dense(b);
  const auto &x = a.shape().sizes();
  const auto &y = b.shape().sizes();
  graph::Node node{{a.storage(), b.storage(), nullptr, ops::add.code}};
  if (x == y)
    return execute(node, a.shape());
  auto rank = std::max(x.size(), y.size());
  std::vector<int64_t> dims(rank);
  if (rank > 16 || !graph::broadcast_shape(x.size(), x.data(), y.size(),
                                           y.data(), dims.data()))
    throw std::invalid_argument("incompatible broadcast");
  node.rank = rank;
  for (size_t i = 0; i < rank; ++i) {
    node.left[i] = i < rank - x.size() ? 1 : x[i - (rank - x.size())];
    node.right[i] = i < rank - y.size() ? 1 : y[i - (rank - y.size())];
  }
  return execute(node, Shape(std::move(dims)));
}

Tensor bmm(const Tensor &a, const Tensor &b) {
  dense(a);
  dense(b);
  const auto &x = a.shape().sizes();
  const auto &y = b.shape().sizes();
  if (x.size() != 3 || y.size() != 3 || x[0] != y[0] || x[2] != y[1])
    throw std::invalid_argument("incompatible batches");
  graph::Node node{{a.storage(), b.storage(), nullptr, ops::linalg_bmm.code}};
  node.flags = ops::linalg_bmm.flags;
  node.left[0] = x[1];
  node.left[1] = x[2];
  node.left[2] = y[2];
  node.left[3] = x[0];
  return execute(node, Shape({x[0], x[1], y[2]}));
}

Tensor matmul(const Tensor &a, const Tensor &b) {
  if (a.shape().sizes().size() == 3)
    return bmm(a, b);
  dense(a);
  dense(b);
  const auto &x = a.shape().sizes();
  const auto &y = b.shape().sizes();
  if (x.size() != 2 || y.size() != 2 || x[1] != y[0])
    throw std::invalid_argument("incompatible matrices");
  graph::Node node{
      {a.storage(), b.storage(), nullptr, ops::linalg_matmul.code}};
  node.left[0] = x[0];
  node.left[1] = x[1];
  node.left[2] = y[1];
  return execute(node, Shape({x[0], y[1]}));
}

static Tensor reduce_axis(const Tensor &a, int64_t axis,
                          const ops::Contract &op, int64_t ddof,
                          bool parallel) {
  dense(a);
  auto dims = a.shape().sizes();
  const auto rank = static_cast<int64_t>(dims.size());
  if (axis < 0)
    axis += rank;
  if (axis < 0 || axis >= rank)
    throw std::invalid_argument("invalid reduction axis");
  if (ddof < 0 || ddof >= dims[axis])
    throw std::invalid_argument("invalid degrees of freedom");
  graph::Node node{{a.storage(), nullptr, nullptr, op.code}};
  node.flags = op.flags | (parallel ? 2 : 0);
  node.left[2] = ddof;
  node.left[0] = dims[axis];
  node.left[1] = a.strides()[axis];
  dims.erase(dims.begin() + axis);
  if (dims.empty())
    dims.push_back(1);
  return execute(node, Shape(std::move(dims)));
}

Tensor sum(const Tensor &a, int64_t axis) {
  return reduce_axis(a, axis, ops::sum_axis, 0, false);
}

Tensor stddev(const Tensor &a, int64_t axis, int64_t ddof, bool parallel) {
  return reduce_axis(a, axis, ops::std, ddof, parallel);
}

namespace linalg {
Tensor cholesky(const Tensor &a) {
  dense(a);
  const auto &dims = a.shape().sizes();
  if (dims.size() != 2 || dims[0] != dims[1])
    throw std::invalid_argument("expected square matrix");
  auto &ctx = MetalContext::instance();
  auto lower = ctx.alloc(dims, DType::F32);
  Dispatcher d(ctx);
  d.dispatch_1d(arithmetic().pipeline("ew_copy"), {&a.buffer(), lower.get()},
                a.shape().numel());
  d.wait();
  const int info = cholesky_f32(ctx, cholesky_lib(), *lower, dims[0]);
  if (info < 0)
    throw std::runtime_error("Cholesky execution failed");
  if (info > 0)
    throw std::domain_error("Cholesky failed at column " +
                            std::to_string(info));
  return Tensor(lower, a.shape());
}

Tensor solve_spd(const Tensor &a, const Tensor &b, int steps, bool parallel) {
  dense(b);
  if (steps < 0 || steps > 32 || b.shape().sizes().size() != 1 ||
      a.shape().sizes().front() != b.shape().numel())
    throw std::invalid_argument("SPD arguments");
  auto lower = cholesky(a);
  auto out = MetalContext::instance().alloc(b.shape().sizes(), DType::F32);
  spd_corrections(a.storage(), lower.storage(), b.storage(), out, steps,
                  parallel);
  return Tensor(out, b.shape());
}
} // namespace linalg
} // namespace metalsci

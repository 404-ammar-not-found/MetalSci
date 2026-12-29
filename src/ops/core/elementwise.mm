#include "metalsci/ops/elementwise.h"

#include "metalsci/core/validation.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"

#include "kernels_elementwise.h" // generated: metalsci::kernels::elementwise_msl

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace metalsci {

void register_elementwise_kernels(KernelLibrary &lib) {
  lib.add_source("elementwise", kernels::elementwise_msl);
}

KernelLibrary &arithmetic() {
  static KernelLibrary lib(MetalContext::instance(),
                           register_elementwise_kernels);
  return lib;
}

void broadcast_into(KernelLibrary &lib, Dispatcher &disp, int op,
                    MetalBuffer &a, MetalBuffer &b, MetalBuffer &out, int rank,
                    const int64_t *left, const int64_t *right) {
  const bool integer = a.dtype() == DType::I32;
  if ((!integer && a.dtype() != DType::F32) || a.dtype() != b.dtype() ||
      out.dtype() != a.dtype() || &a == &out || &b == &out || op < 0 ||
      op > 5 || (integer && op == 3))
    throw std::invalid_argument("invalid broadcast operation");
  struct {
    uint32_t rank, op, size[16], x[16], y[16];
  } p{};
  p.rank = rank;
  p.op = op;
  int64_t dims[16];
  if (!broadcast_extents(rank, left, rank, right, dims))
    throw std::invalid_argument("invalid broadcast shape");
  uint32_t na = 1, nb = 1, n = 1;
  for (int i = rank - 1; i >= 0; --i) {
    const auto x = left[i], y = right[i], d = dims[i];
    p.size[i] = d;
    p.x[i] = x == 1 ? 0 : na;
    p.y[i] = y == 1 ? 0 : nb;
    na *= x;
    nb *= y;
    n *= d;
  }
  if (na != a.num_elements() || nb != b.num_elements() ||
      n != out.num_elements())
    throw std::invalid_argument("broadcast capacity");
  disp.dispatch_1d(lib.pipeline(integer ? "ew_i32_broadcast" : "ew_broadcast"),
                   {&a, &b, &out}, n, &p, sizeof(p));
}

void compare_into(Dispatcher &d, int op, MetalBuffer &a, MetalBuffer *b,
                  float scalar, MetalBuffer &mask) {
  auto n = checked_extent(mask.num_elements());
  if (!n || mask.dtype() != DType::Bool || op < 0 || op > 5)
    throw std::invalid_argument("invalid comparison");
  require_f32(a, n);
  if (b)
    require_f32(*b, n);
  struct {
    uint32_t op, tensor;
    float scalar;
  } p{uint32_t(op), uint32_t(b != nullptr), scalar};
  d.dispatch_1d(arithmetic().pipeline("ew_compare"), {&a, b ? b : &a, &mask}, n,
                &p, sizeof(p));
}

void where_into(Dispatcher &d, MetalBuffer &mask, MetalBuffer *a,
                MetalBuffer *b, float yes, float no, MetalBuffer &out) {
  auto n = checked_extent(mask.num_elements());
  if (!n || mask.dtype() != DType::Bool || a == &out || b == &out)
    throw std::invalid_argument("invalid selection");
  require_f32(out, n);
  if (a)
    require_f32(*a, n);
  if (b)
    require_f32(*b, n);
  struct {
    uint32_t lhs, rhs;
    float yes, no;
  } p{uint32_t(a != nullptr), uint32_t(b != nullptr), yes, no};
  d.dispatch_1d(arithmetic().pipeline("ew_where"),
                {&mask, a ? a : &out, b ? b : &out, &out}, n, &p, sizeof(p));
}

void integer_into(Dispatcher &disp, int op, MetalBuffer &a, MetalBuffer *b,
                  MetalBuffer &out, int32_t scalar, bool first) {
  const auto n = a.num_elements();
  if (op == 8 && &a == &out && !b && n > 0 && n <= UINT32_MAX &&
      out.dtype() == DType::I32) {
    disp.dispatch_1d(arithmetic().pipeline("ew_integer_fill"), {&out}, n,
                     &scalar, sizeof(scalar));
    return;
  }
  if (n < 1 || n > UINT32_MAX || a.dtype() != DType::I32 ||
      out.dtype() != DType::I32 || out.num_elements() != n || &a == &out ||
      b == &out || op < 0 || op > 7 || op == 3 ||
      (b && (op >= 6 || b->dtype() != DType::I32 || b->num_elements() != n)))
    throw std::invalid_argument("invalid int32 operation");
  uint32_t params[] = {uint32_t(op), uint32_t(scalar), uint32_t(b != nullptr),
                       uint32_t(first)};
  disp.dispatch_1d(arithmetic().pipeline("ew_integer"), {&a, b ? b : &a, &out},
                   n, params, sizeof(params));
}

const char *kernel_name(BinaryOp op) {
  switch (op) {
  case BinaryOp::Add:
    return "ew_add";
  case BinaryOp::Sub:
    return "ew_sub";
  case BinaryOp::Mul:
    return "ew_mul";
  case BinaryOp::Div:
    return "ew_div";
  case BinaryOp::Max:
    return "ew_max";
  case BinaryOp::Min:
    return "ew_min";
  }
  throw std::runtime_error("unknown BinaryOp");
}

const char *kernel_name(UnaryOp op) {
  switch (op) {
  case UnaryOp::Neg:
    return "ew_neg";
  case UnaryOp::Abs:
    return "ew_abs";
  case UnaryOp::Exp:
    return "ew_exp";
  case UnaryOp::Sqrt:
    return "ew_sqrt";
  }
  throw std::runtime_error("unknown UnaryOp");
}

namespace {
uint32_t count(MetalBuffer &buf) {
  if (buf.dtype() != DType::F32 || buf.num_elements() < 0 ||
      buf.num_elements() > UINT32_MAX)
    throw std::invalid_argument(
        "elementwise requires an f32 buffer with uint32 count");
  return static_cast<uint32_t>(buf.num_elements());
}

uint32_t check_pair(MetalBuffer &a, MetalBuffer &out) {
  uint32_t n = count(a);
  if (&a == &out || n != count(out))
    throw std::invalid_argument(
        "elementwise requires distinct, equally sized input and output");
  return n;
}
} // namespace

void elementwise_binary_into(KernelLibrary &lib, Dispatcher &disp, BinaryOp op,
                             MetalBuffer &a, MetalBuffer &b, MetalBuffer &out) {
  uint32_t n = check_pair(a, out);
  check_pair(b, out);
  disp.dispatch_1d(lib.pipeline(kernel_name(op)), {&a, &b, &out}, n, &n,
                   sizeof(n));
}

void elementwise_unary_into(KernelLibrary &lib, Dispatcher &disp, UnaryOp op,
                            MetalBuffer &a, MetalBuffer &out) {
  uint32_t n = check_pair(a, out);
  disp.dispatch_1d(lib.pipeline(kernel_name(op)), {&a, &out}, n, &n, sizeof(n));
}

void elementwise_scalar_into(KernelLibrary &lib, Dispatcher &disp, BinaryOp op,
                             MetalBuffer &a, float scalar, bool first,
                             MetalBuffer &out) {
  uint32_t n = check_pair(a, out);
  if (static_cast<uint32_t>(op) > static_cast<uint32_t>(BinaryOp::Min))
    throw std::invalid_argument("unknown scalar operation");
  struct {
    float value;
    uint32_t op, first, n;
  } p{scalar, static_cast<uint32_t>(op), first, n};
  disp.dispatch_1d(lib.pipeline("ew_scalar"), {&a, &out}, n, &p, sizeof(p));
}

void fill_into(KernelLibrary &lib, Dispatcher &disp, MetalBuffer &out,
               float value, int64_t cols) {
  uint32_t n = count(out);
  if (cols < 0 || (cols && n % cols))
    throw std::invalid_argument("invalid column count");
  struct {
    float value;
    uint32_t cols, n;
  } p{value, static_cast<uint32_t>(cols), n};
  disp.dispatch_1d(lib.pipeline("ew_fill"), {&out}, n, &p, sizeof(p));
}

std::shared_ptr<MetalBuffer>
elementwise_binary(MetalContext &ctx, KernelLibrary &lib, Dispatcher &disp,
                   BinaryOp op, MetalBuffer &a, MetalBuffer &b) {
  auto out = ctx.alloc(a.shape(), DType::F32);
  elementwise_binary_into(lib, disp, op, a, b, *out);
  return out;
}

std::shared_ptr<MetalBuffer> elementwise_unary(MetalContext &ctx,
                                               KernelLibrary &lib,
                                               Dispatcher &disp, UnaryOp op,
                                               MetalBuffer &a) {
  auto out = ctx.alloc(a.shape(), DType::F32);
  elementwise_unary_into(lib, disp, op, a, *out);
  return out;
}

} // namespace metalsci

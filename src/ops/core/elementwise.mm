#include "metalsci/ops/elementwise.h"

#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"

#include "kernels_elementwise.h"  // generated: metalsci::kernels::elementwise_msl

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace metalsci {

void register_elementwise_kernels(KernelLibrary& lib) {
  lib.add_source("elementwise", kernels::elementwise_msl);
}

KernelLibrary& arithmetic() {
  static KernelLibrary lib(MetalContext::instance());
  static const bool ready = (register_elementwise_kernels(lib), true);
  (void)ready;
  return lib;
}

void integer_into(Dispatcher& disp, int op, MetalBuffer& a, MetalBuffer* b, MetalBuffer& out,
                  int32_t scalar, bool first) {
  const auto n=a.num_elements();
  if (op==8 && &a==&out && !b && n>0 && n<=UINT32_MAX && out.dtype()==DType::I32) {
    disp.dispatch_1d(arithmetic().pipeline("ew_integer_fill"),{&out},n,&scalar,sizeof(scalar));
    return;
  }
  if (n<1 || n>UINT32_MAX || a.dtype()!=DType::I32 || out.dtype()!=DType::I32 ||
      out.num_elements()!=n || &a==&out || b==&out || op<0 || op>7 || op==3 ||
      (b && (op>=6 || b->dtype()!=DType::I32 || b->num_elements()!=n)))
    throw std::invalid_argument("invalid int32 operation");
  uint32_t params[]={uint32_t(op),uint32_t(scalar),uint32_t(b!=nullptr),uint32_t(first)};
  disp.dispatch_1d(arithmetic().pipeline("ew_integer"),{&a,b ? b : &a,&out},n,params,sizeof(params));
}

const char* kernel_name(BinaryOp op) {
  switch (op) {
    case BinaryOp::Add: return "ew_add";
    case BinaryOp::Sub: return "ew_sub";
    case BinaryOp::Mul: return "ew_mul";
    case BinaryOp::Div: return "ew_div";
    case BinaryOp::Max: return "ew_max";
    case BinaryOp::Min: return "ew_min";
  }
  throw std::runtime_error("unknown BinaryOp");
}

const char* kernel_name(UnaryOp op) {
  switch (op) {
    case UnaryOp::Neg: return "ew_neg";
    case UnaryOp::Abs: return "ew_abs";
    case UnaryOp::Exp: return "ew_exp";
    case UnaryOp::Sqrt: return "ew_sqrt";
  }
  throw std::runtime_error("unknown UnaryOp");
}

namespace {
uint32_t count(MetalBuffer& buf) {
  if (buf.dtype() != DType::F32 || buf.num_elements() < 0 || buf.num_elements() > UINT32_MAX)
    throw std::invalid_argument("elementwise requires an f32 buffer with uint32 count");
  return static_cast<uint32_t>(buf.num_elements());
}

uint32_t check_pair(MetalBuffer& a, MetalBuffer& out) {
  uint32_t n = count(a);
  if (&a == &out || n != count(out))
    throw std::invalid_argument("elementwise requires distinct, equally sized input and output");
  return n;
}
}  // namespace

void elementwise_binary_into(KernelLibrary& lib, Dispatcher& disp, BinaryOp op,
                             MetalBuffer& a, MetalBuffer& b, MetalBuffer& out) {
  uint32_t n = check_pair(a, out);
  check_pair(b, out);
  disp.dispatch_1d(lib.pipeline(kernel_name(op)), {&a, &b, &out}, n, &n, sizeof(n));
}

void elementwise_unary_into(KernelLibrary& lib, Dispatcher& disp, UnaryOp op,
                            MetalBuffer& a, MetalBuffer& out) {
  uint32_t n = check_pair(a, out);
  disp.dispatch_1d(lib.pipeline(kernel_name(op)), {&a, &out}, n, &n, sizeof(n));
}

void elementwise_scalar_into(KernelLibrary& lib, Dispatcher& disp, BinaryOp op,
                             MetalBuffer& a, float scalar, bool first, MetalBuffer& out) {
  uint32_t n = check_pair(a, out);
  if (static_cast<uint32_t>(op) > static_cast<uint32_t>(BinaryOp::Min))
    throw std::invalid_argument("unknown scalar operation");
  struct { float value; uint32_t op, first, n; } p{scalar, static_cast<uint32_t>(op), first, n};
  disp.dispatch_1d(lib.pipeline("ew_scalar"), {&a, &out}, n, &p, sizeof(p));
}

void fill_into(KernelLibrary& lib, Dispatcher& disp, MetalBuffer& out, float value, int64_t cols) {
  uint32_t n = count(out);
  if (cols < 0 || (cols && n % cols)) throw std::invalid_argument("invalid column count");
  struct { float value; uint32_t cols, n; } p{value, static_cast<uint32_t>(cols), n};
  disp.dispatch_1d(lib.pipeline("ew_fill"), {&out}, n, &p, sizeof(p));
}

std::shared_ptr<MetalBuffer> elementwise_binary(MetalContext& ctx, KernelLibrary& lib,
                                                Dispatcher& disp, BinaryOp op,
                                                MetalBuffer& a, MetalBuffer& b) {
  auto out = ctx.alloc(a.shape(), DType::F32);
  elementwise_binary_into(lib, disp, op, a, b, *out);
  return out;
}

std::shared_ptr<MetalBuffer> elementwise_unary(MetalContext& ctx, KernelLibrary& lib,
                                               Dispatcher& disp, UnaryOp op, MetalBuffer& a) {
  auto out = ctx.alloc(a.shape(), DType::F32);
  elementwise_unary_into(lib, disp, op, a, *out);
  return out;
}

}  // namespace metalsci

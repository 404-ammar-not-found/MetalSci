#pragma once
#include <cstdint>
#include <memory>

namespace metalsci {

class MetalContext;
class KernelLibrary;
class Dispatcher;
class MetalBuffer;

// The arithmetic "instruction set" currently supported on the GPU. Each maps to
// one hand-written MSL kernel in kernels/core/elementwise.metal.
// Stable codes: the resident ABI and ew_scalar share the binary values.
enum class BinaryOp { Add = 0, Sub = 1, Mul = 2, Div = 3, Max = 4, Min = 5 };
enum class UnaryOp { Neg = 0, Abs = 1, Exp = 2, Sqrt = 3 };

// Stable full-mask selection or integer gather along a dense axis.
void index_range(MetalBuffer &out);
void assign_indices(MetalBuffer &x, MetalBuffer &ids, MetalBuffer &values);
void normalise_indices(MetalBuffer &ids, MetalBuffer &out, int64_t width);
std::shared_ptr<MetalBuffer> select_rows(MetalBuffer &, MetalBuffer &indices,
                                         int64_t width, int64_t inner);

// Trailing-axis broadcast for dense float32 and modular int32 arithmetic.
void broadcast_into(KernelLibrary &, Dispatcher &, int op, MetalBuffer &,
                    MetalBuffer &, MetalBuffer &, int rank, const int64_t *left,
                    const int64_t *right);
void compare_into(Dispatcher &, int op, MetalBuffer &, MetalBuffer *,
                  float scalar, MetalBuffer &);
void where_into(Dispatcher &, MetalBuffer &mask, MetalBuffer *, MetalBuffer *,
                float, float, MetalBuffer &);

// Same-size int32 execution, using unsigned bit arithmetic for wraparound.
void integer_into(Dispatcher &, int op, MetalBuffer &, MetalBuffer *,
                  MetalBuffer &, int32_t scalar, bool first);
// Encode into a distinct, equally sized f32 output. The caller owns the wait.
void elementwise_binary_into(KernelLibrary &, Dispatcher &, BinaryOp,
                             MetalBuffer &, MetalBuffer &, MetalBuffer &);
void elementwise_unary_into(KernelLibrary &, Dispatcher &, UnaryOp,
                            MetalBuffer &, MetalBuffer &);
void elementwise_scalar_into(KernelLibrary &, Dispatcher &, BinaryOp,
                             MetalBuffer &, float scalar, bool scalar_first,
                             MetalBuffer &);
// columns=0 fills all elements; otherwise fill only the diagonal, zero
// elsewhere.
void fill_into(KernelLibrary &, Dispatcher &, MetalBuffer &, float value,
               int64_t columns = 0);

// Compile + register the elementwise kernel module into `lib`. Call once.
void register_elementwise_kernels(KernelLibrary &lib);
KernelLibrary &arithmetic();

// MSL kernel function name for an op (matches kernels/core/elementwise.metal).
const char *kernel_name(BinaryOp op);
const char *kernel_name(UnaryOp op);

// Run out = op(a, b) elementwise on the GPU (f32). Allocates and returns `out`.
// Submits the dispatch; call Dispatcher::wait() before reading results.
std::shared_ptr<MetalBuffer> elementwise_binary(MetalContext &ctx,
                                                KernelLibrary &lib,
                                                Dispatcher &disp, BinaryOp op,
                                                MetalBuffer &a, MetalBuffer &b);

// Run out = op(a) elementwise on the GPU (f32).
std::shared_ptr<MetalBuffer> elementwise_unary(MetalContext &ctx,
                                               KernelLibrary &lib,
                                               Dispatcher &disp, UnaryOp op,
                                               MetalBuffer &a);

} // namespace metalsci

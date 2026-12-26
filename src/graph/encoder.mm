#include "encoder.h"
#include "metalsci/core/contracts.h"
#include "metalsci/ops/elementwise.h"
#include <stdexcept>
#include "../ops/linalg/mps_submit.h"
#include "metalsci/ops/refine.h"

namespace metalsci::graph {
MetalBuffer& buffer(const Storage& handle) {
  if (!handle || handle->dtype() != DType::F32) throw std::invalid_argument("missing tensor buffer");
  return *handle;
}

void encode_step(KernelLibrary& lib, Dispatcher& disp, int op, const Storage& a,
                 const Storage& b, const Storage& out, float scalar, bool first) {
  if (out==a || out==b || op < 0 || op > ops::sqrt.code || (op >= ops::neg.code && b)) throw std::invalid_argument("invalid tensor op");
  if (op >= ops::neg.code) {
    elementwise_unary_into(lib, disp, static_cast<UnaryOp>(op - ops::neg.code), buffer(a), buffer(out));
  } else if (b) {
    elementwise_binary_into(lib, disp, static_cast<BinaryOp>(op), buffer(a), buffer(b), buffer(out));
  } else {
    elementwise_scalar_into(lib, disp, static_cast<BinaryOp>(op), buffer(a), scalar, first, buffer(out));
  }
}

void broadcast(KernelLibrary& lib, Dispatcher& disp, int op, const Storage& a, const Storage& b,
               const Storage& out, int rank, const int64_t* left, const int64_t* right) {
  if (!left || !right || rank < 1 || rank > 16 || op < 0 || op > ops::fmin.code || out == a || out == b)
    throw std::invalid_argument("broadcast arguments");
  struct { uint32_t rank, op, size[16], x[16], y[16]; } p{};
  p.rank = rank;
  p.op = op;
  int64_t dims[16];
  if (!broadcast_shape(rank,left,rank,right,dims)) throw std::invalid_argument("invalid broadcast shape");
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
  if (na != buffer(a).num_elements() || nb != buffer(b).num_elements() ||
      n != buffer(out).num_elements()) throw std::invalid_argument("broadcast capacity");
  disp.dispatch_1d(lib.pipeline("ew_broadcast"), {&buffer(a), &buffer(b), &buffer(out)},
                   n, &p, sizeof(p));
}

void axis(KernelLibrary& lib, Dispatcher& disp, const Storage& a, const Storage& out,
          int64_t width, int64_t inner, int flags, bool square) {
  const auto n = buffer(a).num_elements();
  if (a == out || width <= 0 || inner <= 0 || n <= 0 || n > UINT32_MAX || n % width ||
      (n / width) % inner || n / width != buffer(out).num_elements())
    throw std::invalid_argument("axis capacity");
  struct { uint32_t width, inner, mean, square; } p{
      uint32_t(width), uint32_t(inner), uint32_t(flags & 1), uint32_t(square)};
  if (flags & 2)
    disp.dispatch_threadgroups(lib.pipeline("ew_axis_parallel"), {&buffer(a), &buffer(out)},
                               n / width, 1, 1, 256, 1, 1, &p, sizeof(p));
  else
    disp.dispatch_1d(lib.pipeline("ew_axis"), {&buffer(a), &buffer(out)}, n / width, &p, sizeof(p));
}

void gather(KernelLibrary& lib, Dispatcher& disp, const Node& v) {
  struct { int64_t offset, stride[16]; uint32_t size[16], rank; } p{};
  if (v.rank < 1 || v.rank > 16) throw std::invalid_argument("view rank");
  p.offset = v.offset;
  p.rank = v.rank;
  __int128 lo = v.offset, hi = v.offset;
  uint32_t n = 1;
  for (int i = 0; i < v.rank; ++i) {
    if (v.left[i] < 1 || v.left[i] > UINT32_MAX/n) throw std::invalid_argument("view size");
    n *= v.left[i];
    p.size[i] = v.left[i];
    p.stride[i] = v.right[i];
    __int128 span = __int128(v.left[i]-1) * v.right[i];
    if (span < 0) lo += span; else hi += span;
  }
  auto& a = buffer(v.step.a);
  auto& out = buffer(v.step.out);
  if (lo < 0 || hi >= a.num_elements() || n != out.num_elements())
    throw std::invalid_argument("view bounds");
  disp.dispatch_1d(lib.pipeline("ew_gather"), {&a, &out}, n, &p, sizeof(p));
}

void encode_node(KernelLibrary& lib, Dispatcher& disp, const Node& v) {
  const auto& s = v.step;
  if (s.out == s.a || s.out == s.b) throw std::invalid_argument("graph alias");
  auto& a = buffer(s.a);
  auto& out = buffer(s.out);
  const auto size = a.num_elements();
  if (size <= 0 || size > UINT32_MAX || out.num_elements() > UINT32_MAX ||
      (s.b && buffer(s.b).num_elements()>UINT32_MAX))
    throw std::invalid_argument("graph capacity");
  if (s.op <= ops::sqrt.code) {
    if (v.rank) broadcast(lib, disp, s.op, s.a, s.b, s.out, v.rank, v.left, v.right);
    else encode_step(lib, disp, s.op, s.a, s.b, s.out, s.scalar, false);
  } else if (s.op == ops::linalg_matmul.code) {
    const auto m = v.left[0], k = v.left[1], n = v.left[2];
    auto& b = buffer(s.b);
    if (m <= 0 || k <= 0 || n <= 0 || m > UINT32_MAX/k || k > UINT32_MAX/n ||
        m > UINT32_MAX/n || size != m*k || b.num_elements() != k*n || out.num_elements() != m*n)
      throw std::invalid_argument("matrix capacity");
    auto cmd = (__bridge id<MTLCommandBuffer>)disp.batch_command_buffer();
    encode_mps_matmul(cmd, a, b, out, m, k, n, v.flags & 1, v.flags & 2);
  } else if (s.op == ops::sum_axis.code || s.op == ops::squared_sum.code) {
    axis(lib, disp, s.a, s.out, v.left[0], v.left[1], v.flags, s.op == ops::squared_sum.code);
  } else if (s.op == 13) {
    gather(lib, disp, v);
  } else if (s.op == ops::linalg_solve_triangular.code) {
    auto& b = buffer(s.b);
    const auto n = v.left[0], cols = v.left[1];
    if (n < 1 || n > 65535 || n*n != size || cols <= 0 || cols > UINT32_MAX/n ||
        n*cols != b.num_elements() || n*cols != out.num_elements())
      throw std::invalid_argument("triangular capacity");
    uint32_t p[] = {uint32_t(n), uint32_t(cols), uint32_t(v.flags&1), uint32_t((v.flags>>1)&1)};
    if (v.flags & 4)
      disp.dispatch_threadgroups(refine_library().pipeline("parallel_tri"), {&a, &b, &out},
                                 cols, 1, 1, 256, 1, 1, p, sizeof(p));
    else disp.dispatch_1d(refine_library().pipeline("resident_tri"), {&a, &b, &out}, cols, p, sizeof(p));
  } else if (s.op == ops::linalg_norm.code) {
    if (out.num_elements() != 1) throw std::invalid_argument("norm capacity");
    uint32_t n = size;
    if (v.flags & 4)
      disp.dispatch_threadgroups(refine_library().pipeline("parallel_norm"), {&a, &out},
                                 1, 1, 1, 256, 1, 1, &n, sizeof(n));
    else disp.dispatch_1d(refine_library().pipeline("resident_norm"), {&a, &out}, 1, &n, sizeof(n));
  } else if (s.op == ops::interp.code) {
    auto& q = buffer(s.b);
    if (size > (1<<24) || q.num_elements() != out.num_elements())
      throw std::invalid_argument("interpolation capacity");
    uint32_t n = size;
    disp.dispatch_1d(lib.pipeline("ew_interp"), {&a, &q, &out}, q.num_elements(), &n, sizeof(n));
  } else if (s.op >= ops::variance.code && s.op <= ops::argmax.code) {
    const auto width = v.left[0], inner = v.left[1], ddof = v.left[2];
    if (width < 1 || width > size || inner < 1 || inner > size/width || size%(width*inner) ||
        ddof < 0 || ddof >= width || (s.op == ops::trapezoid.code && width < 2) ||
        (s.op >= ops::argmin.code && width > (1<<24)) || out.num_elements() != size/width)
      throw std::invalid_argument("axis program capacity");
    struct { uint32_t width, inner, op, ddof; float scale; } p{
        uint32_t(width), uint32_t(inner), uint32_t(s.op), uint32_t(ddof), s.scalar};
    disp.dispatch_1d(lib.pipeline("ew_program"), {&a,&out}, size/width, &p, sizeof(p));
  } else if (s.op == ops::histogram.code) {
    auto& values = s.b ? buffer(s.b) : a;
    auto width = values.num_elements()/size;
    if (width < 1 || width > UINT32_MAX || values.num_elements()%size || out.num_elements()%width ||
        out.num_elements()/width > (1<<24) || (!s.b && size > (1<<24)))
      throw std::invalid_argument("group capacity");
    uint32_t p[] = {uint32_t(size), uint32_t(width), uint32_t(s.b != nullptr)};
    disp.dispatch_1d(lib.pipeline("ew_group"), {&a,&values,&out}, out.num_elements(), p, sizeof(p));
  } else if (s.op == 21) {
    auto& b = buffer(s.b);
    if (b.num_elements() != size || out.num_elements() != 2*size)
      throw std::invalid_argument("grid table capacity");
    disp.dispatch_1d(lib.pipeline("ew_table"), {&a,&b,&out}, size);
  } else if (s.op == 22) {
    auto& q = buffer(s.b);
    if (size%2 || q.num_elements() != out.num_elements()) throw std::invalid_argument("grid capacity");
    uint32_t n = size/2;
    disp.dispatch_1d(lib.pipeline("ew_grid"), {&a,&q,&out}, q.num_elements(), &n, sizeof(n));
  } else throw std::invalid_argument("unknown graph node");
}
}  // namespace metalsci::graph

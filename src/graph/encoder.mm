#include "encoder.h"
#include "metalsci/core/contracts.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/ops/mps_matmul.h"
#include "metalsci/ops/refine.h"
#include <stdexcept>

namespace metalsci::graph {
MetalBuffer &buffer(const Storage &handle) {
  if (!handle || handle->dtype() != DType::F32)
    throw std::invalid_argument("missing tensor buffer");
  return *handle;
}

void encode_step(KernelLibrary &lib, Dispatcher &disp, int op, const Storage &a,
                 const Storage &b, const Storage &out, float scalar,
                 bool first) {
  if (out == a || out == b || op < 0 || op > ops::sqrt.code ||
      (op >= ops::neg.code && b))
    throw std::invalid_argument("invalid tensor op");
  if (op >= ops::neg.code) {
    elementwise_unary_into(lib, disp, static_cast<UnaryOp>(op - ops::neg.code),
                           buffer(a), buffer(out));
  } else if (b) {
    elementwise_binary_into(lib, disp, static_cast<BinaryOp>(op), buffer(a),
                            buffer(b), buffer(out));
  } else {
    elementwise_scalar_into(lib, disp, static_cast<BinaryOp>(op), buffer(a),
                            scalar, first, buffer(out));
  }
}

void broadcast(KernelLibrary &lib, Dispatcher &disp, int op, const Storage &a,
               const Storage &b, const Storage &out, int rank,
               const int64_t *left, const int64_t *right) {
  if (!left || !right || rank < 1 || rank > 16 || op < 0 ||
      op > ops::fmin.code || out == a || out == b)
    throw std::invalid_argument("broadcast arguments");
  broadcast_into(lib, disp, op, buffer(a), buffer(b), buffer(out), rank, left,
                 right);
}

void axis(KernelLibrary &lib, Dispatcher &disp, const Storage &a,
          const Storage &out, int64_t width, int64_t inner, int flags,
          bool square) {
  const auto n = buffer(a).num_elements();
  if (a == out || width <= 0 || inner <= 0 || n <= 0 || n > UINT32_MAX ||
      n % width || (n / width) % inner ||
      n / width != buffer(out).num_elements())
    throw std::invalid_argument("axis capacity");
  struct {
    uint32_t width, inner, mean, square;
  } p{uint32_t(width), uint32_t(inner), uint32_t(flags & 1), uint32_t(square)};
  if (flags & 2)
    disp.dispatch_threadgroups(lib.pipeline("ew_axis_parallel"),
                               {&buffer(a), &buffer(out)}, n / width, 1, 1, 256,
                               1, 1, &p, sizeof(p));
  else
    disp.dispatch_1d(lib.pipeline("ew_axis"), {&buffer(a), &buffer(out)},
                     n / width, &p, sizeof(p));
}

void gather(KernelLibrary &lib, Dispatcher &disp, const Node &v) {
  struct {
    int64_t offset, stride[16];
    uint32_t size[16], rank;
  } p{};
  if (v.rank < 1 || v.rank > 16)
    throw std::invalid_argument("view rank");
  p.offset = v.offset;
  p.rank = v.rank;
  __int128 lo = v.offset, hi = v.offset;
  uint32_t n = 1;
  for (int i = 0; i < v.rank; ++i) {
    if (v.left[i] < 1 || v.left[i] > UINT32_MAX / n)
      throw std::invalid_argument("view size");
    n *= v.left[i];
    p.size[i] = v.left[i];
    p.stride[i] = v.right[i];
    __int128 span = __int128(v.left[i] - 1) * v.right[i];
    if (span < 0)
      lo += span;
    else
      hi += span;
  }
  const auto type =
      v.step.op != ops::graph_code::integer_gather
          ? DType::F32
          : (v.step.a && v.step.a->dtype() == DType::I64 ? DType::I64
                                                         : DType::I32);
  if (!v.step.a || !v.step.out || v.step.a->dtype() != type ||
      v.step.out->dtype() != type)
    throw std::invalid_argument("gather dtype");
  auto &a = *v.step.a;
  auto &out = *v.step.out;
  if (lo < 0 || hi >= a.num_elements() || n != out.num_elements())
    throw std::invalid_argument("view bounds");
  disp.dispatch_1d(
      lib.pipeline(type == DType::I64 ? "ew_gather64" : "ew_gather"),
      {&a, &out}, n, &p, sizeof(p));
}

void encode_node(KernelLibrary &lib, Dispatcher &disp, const Node &v) {
  const auto &s = v.step;
  if (s.out == s.a || s.out == s.b)
    throw std::invalid_argument("graph alias");
  if (s.op == ops::graph_code::integer_gather)
    return gather(lib, disp, v);
  if (s.op == ops::graph_code::convert ||
      s.op == ops::graph_code::integer_sum) {
    if (!s.a || !s.out || s.b || s.a->num_elements() < 1 ||
        s.a->num_elements() > UINT32_MAX)
      throw std::invalid_argument("typed capacity");
    auto &src = *s.a;
    auto &dst = *s.out;
    const auto n = src.num_elements();
    if (s.op == ops::graph_code::integer_sum) {
      const auto w = v.left[0], inner = v.left[1];
      if ((src.dtype() != DType::I32 && src.dtype() != DType::I64) ||
          dst.dtype() != src.dtype() || w < 1 || inner < 1 || n % w ||
          (n / w) % inner || dst.num_elements() != n / w)
        throw std::invalid_argument("integer axis");
      uint32_t dims[] = {uint32_t(w), uint32_t(inner)};
      disp.dispatch_1d(
          lib.pipeline(src.dtype() == DType::I32 ? "ew_intsum" : "ew_longsum"),
          {&src, &dst}, n / w, dims, sizeof(dims));
      return;
    }
    const char *kernel = nullptr;
    if (src.dtype() == DType::F32) {
      if (dst.dtype() == DType::F16)
        kernel = "ew_pack_half";
      if (dst.dtype() == DType::BF16)
        kernel = "ew_pack_bf";
    } else if (src.dtype() == DType::I32 && dst.dtype() == DType::I64) {
      kernel = "ew_extend";
    } else if (dst.dtype() == DType::F32) {
      if (src.dtype() == DType::I64)
        kernel = "ew_longfloat";
      if (src.dtype() == DType::F16)
        kernel = "ew_unpack_half";
      if (src.dtype() == DType::BF16)
        kernel = "ew_unpack_bf";
      if (src.dtype() == DType::I32)
        kernel = "ew_unpack_int";
    }
    if (!kernel || n != dst.num_elements())
      throw std::invalid_argument("invalid conversion");
    disp.dispatch_1d(lib.pipeline(kernel), {&src, &dst}, n);
    return;
  }
  auto &a = buffer(s.a);
  auto &out = buffer(s.out);
  const auto size = a.num_elements();
  if (size <= 0 || size > UINT32_MAX || out.num_elements() > UINT32_MAX ||
      (s.b && buffer(s.b).num_elements() > UINT32_MAX))
    throw std::invalid_argument("graph capacity");
  if (s.op <= ops::sqrt.code) {
    if (v.rank)
      broadcast(lib, disp, s.op, s.a, s.b, s.out, v.rank, v.left, v.right);
    else
      encode_step(lib, disp, s.op, s.a, s.b, s.out, s.scalar, false);
  } else if (s.op == ops::linalg_matmul.code) {
    const auto m = v.left[0], k = v.left[1], n = v.left[2];
    auto &b = buffer(s.b);
    const auto batch = (v.flags & 4) ? v.left[3] : 1;
    if (batch < 1 || batch > UINT32_MAX || m <= 0 || k <= 0 || n <= 0 ||
        m > UINT32_MAX / batch / k || k > UINT32_MAX / batch / n ||
        m > UINT32_MAX / batch / n || size != batch * m * k ||
        b.num_elements() != batch * k * n ||
        out.num_elements() != batch * m * n)
      throw std::invalid_argument("matrix capacity");
    encode_product(disp, a, b, out, m, k, n, v.flags & 1, v.flags & 2, batch);
  } else if (s.op == ops::sum_axis.code || s.op == ops::squared_sum.code) {
    axis(lib, disp, s.a, s.out, v.left[0], v.left[1], v.flags,
         s.op == ops::squared_sum.code);
  } else if (s.op == ops::graph_code::gather) {
    gather(lib, disp, v);
  } else if (s.op == ops::linalg_solve_triangular.code) {
    auto &b = buffer(s.b);
    const auto n = v.left[0], cols = v.left[1];
    if (n < 1 || n > 65535 || n * n != size || cols <= 0 ||
        cols > UINT32_MAX / n || n * cols != b.num_elements() ||
        n * cols != out.num_elements())
      throw std::invalid_argument("triangular capacity");
    uint32_t p[] = {uint32_t(n), uint32_t(cols), uint32_t(v.flags & 1),
                    uint32_t((v.flags >> 1) & 1)};
    if (v.flags & 4)
      disp.dispatch_threadgroups(refine_library().pipeline("parallel_tri"),
                                 {&a, &b, &out}, cols, 1, 1, 256, 1, 1, p,
                                 sizeof(p));
    else
      disp.dispatch_1d(refine_library().pipeline("resident_tri"),
                       {&a, &b, &out}, cols, p, sizeof(p));
  } else if (s.op == ops::linalg_norm.code) {
    if (out.num_elements() != 1)
      throw std::invalid_argument("norm capacity");
    uint32_t n = size;
    if (v.flags & 4)
      disp.dispatch_threadgroups(refine_library().pipeline("parallel_norm"),
                                 {&a, &out}, 1, 1, 1, 256, 1, 1, &n, sizeof(n));
    else
      disp.dispatch_1d(refine_library().pipeline("resident_norm"), {&a, &out},
                       1, &n, sizeof(n));
  } else if (s.op == ops::interp.code) {
    auto &q = buffer(s.b);
    if (size > (1 << 24) || q.num_elements() != out.num_elements())
      throw std::invalid_argument("interpolation capacity");
    uint32_t n = size;
    disp.dispatch_1d(lib.pipeline("ew_interp"), {&a, &q, &out},
                     q.num_elements(), &n, sizeof(n));
  } else if (s.op >= ops::variance.code && s.op <= ops::argmax.code) {
    const auto width = v.left[0], inner = v.left[1], ddof = v.left[2];
    if (width < 1 || width > size || inner < 1 || inner > size / width ||
        size % (width * inner) || ddof < 0 || ddof >= width ||
        (s.op == ops::trapezoid.code && width < 2) ||
        (s.op >= ops::argmin.code && width > (1 << 24)) ||
        out.num_elements() != size / width)
      throw std::invalid_argument("axis program capacity");
    struct {
      uint32_t width, inner, op, ddof;
      float scale;
      uint32_t root;
    } p{uint32_t(width), uint32_t(inner),
        uint32_t(s.op),  uint32_t(ddof),
        s.scalar,        uint32_t(s.op == ops::variance.code && (v.flags & 1))};
    if (s.op == ops::variance.code && (v.flags & 2)) {
      auto pipeline = lib.pipeline("ew_moments_simd");
      disp.dispatch_threadgroups(pipeline, {&a, &out}, size / width, 1, 1,
                                 Dispatcher::execution_width(pipeline), 1, 1,
                                 &p, sizeof(p));
    } else {
      disp.dispatch_1d(lib.pipeline("ew_program"), {&a, &out}, size / width, &p,
                       sizeof(p));
    }
  } else if (s.op == ops::histogram.code) {
    auto &values = s.b ? buffer(s.b) : a;
    auto width = values.num_elements() / size;
    if (width < 1 || width > UINT32_MAX || values.num_elements() % size ||
        out.num_elements() % width || out.num_elements() / width > (1 << 24) ||
        (!s.b && size > (1 << 24)))
      throw std::invalid_argument("group capacity");
    uint32_t p[] = {uint32_t(size), uint32_t(width), uint32_t(s.b != nullptr)};
    disp.dispatch_1d(lib.pipeline("ew_group"), {&a, &values, &out},
                     out.num_elements(), p, sizeof(p));
  } else if (s.op == ops::graph_code::complex_binary) {
    if (size % 2 || out.num_elements() != size ||
        buffer(s.b).num_elements() != size || v.flags < 0 || v.flags > 4)
      throw std::invalid_argument("complex operands");
    uint32_t op = v.flags;
    disp.dispatch_1d(lib.pipeline("ew_complex"), {&a, s.b.get(), &out},
                     size / 2, &op, sizeof(op));
  } else if (s.op == ops::graph_code::biquad) {
    auto &taps = buffer(s.b);
    if (v.left[0] < 1 || size % v.left[0] || size != out.num_elements() ||
        taps.num_elements() != 5)
      throw std::invalid_argument("biquad layout");
    uint32_t width = v.left[0];
    disp.dispatch_1d(lib.pipeline("ew_biquad"), {&a, &taps, &out}, size / width,
                     &width, sizeof(width));
  } else if (s.op == ops::graph_code::simpson) {
    auto w = v.left[0], inner = v.left[1];
    if (s.b || w < 3 || !(w % 2) || inner < 1 || size % w ||
        (size / w) % inner || size / w != out.num_elements())
      throw std::invalid_argument("Simpson layout");
    struct {
      uint32_t width, inner;
      float dx;
    } p{uint32_t(w), uint32_t(inner), s.scalar};
    disp.dispatch_1d(lib.pipeline("ew_simpson"), {&a, &out}, size / w, &p,
                     sizeof(p));
  } else if (s.op == ops::fir.code) {
    auto &taps = buffer(s.b);
    if (v.left[0] < 1 || size % v.left[0] || size != out.num_elements() ||
        taps.num_elements() < 1)
      throw std::invalid_argument("filter capacity");
    uint32_t dims[] = {uint32_t(v.left[0]), uint32_t(taps.num_elements())};
    disp.dispatch_1d(lib.pipeline("ew_fir"), {&a, &taps, &out}, size, dims,
                     sizeof(dims));
  } else if (s.op == ops::graph_code::binary_map) {
    auto &b = buffer(s.b);
    const auto w = v.left[0], inner = v.left[1];
    if (size != b.num_elements() || w < 1 || inner < 1 || size % w ||
        (size / w) % inner || size / w != out.num_elements() || v.flags < 0 ||
        v.flags > 3 || v.left[2] < 0 || v.left[2] > 4 || v.left[3] < 0 ||
        v.left[3] > 3 || (!v.left[3] && w != 1))
      throw std::invalid_argument("binary map capacity");
    struct {
      uint32_t op, tail, mode, width, inner;
      float scalar;
    } p{uint32_t(v.flags), uint32_t(v.left[2]), uint32_t(v.left[3]),
        uint32_t(w),       uint32_t(inner),     s.scalar};
    disp.dispatch_1d(lib.pipeline("ew_map"), {&a, &b, &out}, size / w, &p,
                     sizeof(p));
  } else if (s.op == ops::graph_code::scalar_chain) {
    if (s.b || v.flags < 2 || v.flags > 16 || out.num_elements() != size)
      throw std::invalid_argument("invalid scalar chain");
    struct {
      uint32_t count, op[16], bits[16];
    } p{};
    p.count = v.flags;
    for (int i = 0; i < v.flags; ++i) {
      if (v.left[i] < 0 || v.left[i] > 3 || v.right[i] < 0 ||
          v.right[i] > UINT32_MAX)
        throw std::invalid_argument("invalid scalar instruction");
      p.op[i] = v.left[i];
      p.bits[i] = v.right[i];
    }
    disp.dispatch_1d(lib.pipeline("ew_chain"), {&a, &out}, size, &p, sizeof(p));
  } else if (s.op == ops::graph_code::grid_pack) {
    auto &b = buffer(s.b);
    if (b.num_elements() != size || out.num_elements() != 2 * size)
      throw std::invalid_argument("grid table capacity");
    disp.dispatch_1d(lib.pipeline("ew_table"), {&a, &b, &out}, size);
  } else if (s.op == ops::graph_code::grid_interp) {
    auto &q = buffer(s.b);
    if (size % 2 || q.num_elements() != out.num_elements())
      throw std::invalid_argument("grid capacity");
    uint32_t n = size / 2;
    disp.dispatch_1d(lib.pipeline("ew_grid"), {&a, &q, &out}, q.num_elements(),
                     &n, sizeof(n));
  } else
    throw std::invalid_argument("unknown graph node");
}
} // namespace metalsci::graph

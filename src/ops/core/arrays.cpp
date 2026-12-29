#include "metalsci/ops/arrays.h"
#include "kernels_arrays.h"
#include "kernels_spectral.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include <stdexcept>

namespace metalsci {
namespace {
void require(bool ok) {
  if (!ok)
    throw std::invalid_argument("invalid array descriptor");
}

MetalBuffer &checked(const graph::Storage &h) {
  require(h != nullptr);
  auto &b = *h;
  require(b.dtype() == DType::F32 && b.num_elements() > 0 &&
          b.num_elements() <= UINT32_MAX);
  return b;
}

struct Library {
  KernelLibrary lib{MetalContext::instance()};
  Library() {
    lib.add_source("arrays", kernels::arrays_msl);
    lib.add_source("spectral", kernels::spectral_msl);
  }
};

void encode(KernelLibrary &lib, Dispatcher &d, const graph::Node &v,
            const graph::Node *rhs = nullptr) {
  const auto &s = v.step;
  require(s.a != s.out && s.b != s.out);
  auto &a = checked(s.a);
  auto &out = checked(s.out);
  auto &b = s.b ? checked(s.b) : a;
  const int64_t n = a.num_elements(), m = b.num_elements(),
                count = out.num_elements();
  if (s.op >= 0 && s.op <= 11) {
    struct {
      int64_t offset, stride[16], other, step[16];
      uint32_t size[16], rank, op, rhs;
      float scalar;
    } p{};
    require(v.rank >= 1 && v.rank <= 16 && (!s.b || rhs || m == count));
    require(!rhs || (s.op < 6 && s.b));
    p.other = rhs ? rhs->offset : 0;
    __int128 low = p.other, high = p.other;
    p.rank = v.rank;
    p.op = s.op;
    p.rhs = rhs ? 2 : s.b ? 1 : v.flags == 1 ? 3 : 0;
    p.scalar = s.scalar;
    p.offset = v.offset;
    __int128 lo = v.offset, hi = v.offset;
    int64_t total = 1;
    for (int k = 0; k < v.rank; ++k) {
      require(v.left[k] > 0 && v.left[k] <= UINT32_MAX / total);
      total *= v.left[k];
      p.size[k] = v.left[k];
      p.stride[k] = v.right[k];
      __int128 span = __int128(v.left[k] - 1) * v.right[k];
      if (span < 0)
        lo += span;
      else
        hi += span;
      if (rhs) {
        p.step[k] = rhs->right[k];
        span = __int128(v.left[k] - 1) * p.step[k];
        if (span < 0)
          low += span;
        else
          high += span;
      }
    }
    if (s.op >= 10)
      total /= p.size[v.rank - 1];
    require(lo >= 0 && hi < n && total == count && low >= 0 && high < m);
    d.dispatch_1d(lib.pipeline("layout_compute"), {&a, &b, &out}, count, &p,
                  sizeof(p));
  } else if (s.op == 12) {
    uint32_t p[5];
    for (int i = 0; i < 5; ++i) {
      require(v.left[i] >= 0 && v.left[i] <= UINT32_MAX);
      p[i] = v.left[i];
    }
    require(p[0] && p[1] && p[2] && n % p[0] == 0 && count % p[1] == 0 &&
            n / p[0] == count / p[1]);
    require(v.left[3] + p[2] <= p[0] && v.left[4] + p[2] <= p[1]);
    d.dispatch_1d(lib.pipeline("copy_region"), {&a, &out}, n / p[0] * p[2], p,
                  sizeof(p));
  } else if (s.op == 13) {
    int64_t width = v.left[0];
    require(n == count && n >= 4 && !(n & (n - 1)) && width >= 2 &&
            width <= n / 2 && !(width & (width - 1)));
    uint32_t p[] = {uint32_t(n / 2), uint32_t(width), uint32_t(v.flags != 0),
                    0};
    d.dispatch_1d(lib.pipeline("fft_stage"), {&a, &out}, n / 4, p, sizeof(p));
  } else if (s.op == 14) {
    require(s.b && count == n + m - 1);
    uint32_t p[] = {uint32_t(n), uint32_t(m)};
    d.dispatch_1d(lib.pipeline("convolve_full"), {&a, &b, &out}, count, p,
                  sizeof(p));
  } else if (s.op == 15) {
    require(s.b && n % 2 == 0 && m == count);
    uint32_t size = n / 2;
    d.dispatch_1d(lib.pipeline("grid_interp"), {&a, &b, &out}, count, &size,
                  sizeof(size));
  } else if (s.op == 17) {
    const auto width = v.left[0];
    require(s.b && width > 0 && width <= n && n % width == 0 &&
            m % width == 0 && count == n / width && m / width <= (1 << 24));
    uint32_t p[] = {uint32_t(width), uint32_t(m / width)};
    d.dispatch_1d(lib.pipeline("nearest_center"), {&a, &b, &out}, count, p,
                  sizeof(p));
  } else {
    require(s.op == 16 && n == count && (v.flags == 0 || v.flags == 1));
    d.dispatch_1d(lib.pipeline("special_unary"), {&a, &out}, count, &v.flags,
                  sizeof(v.flags));
  }
}
Library &arrays() {
  static Library library;
  return library;
}
} // namespace

void layout_pair(const graph::Node &lhs, const graph::Node &rhs) {
  require(lhs.step.op >= 0 && lhs.step.op < 6);
  Dispatcher d(MetalContext::instance());
  encode(arrays().lib, d, lhs, &rhs);
  d.wait();
}

void array_ops(const std::vector<graph::Node> &nodes) {
  require(!nodes.empty() && nodes.size() <= 1024);
  auto &library = arrays();
  Dispatcher d(MetalContext::instance());
  d.begin_batch();
  for (const auto &node : nodes)
    encode(library.lib, d, node);
  d.wait();
}
} // namespace metalsci

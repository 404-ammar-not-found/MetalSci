// Host side of the reproducible reductions (kernels/numerics/repro.metal). See
// include/metalsci/ops/repro.h. Each op encodes all its passes into ONE command
// buffer (one encoder, serial dispatch => pass 2 sees pass 1's writes) and
// waits.
#import <Metal/Metal.h>

#include "metalsci/ops/repro.h"

#include "metalsci/cpu/repro_cpu.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"

#include "kernels_repro.h" // generated: metalsci::kernels::repro_msl

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace metalsci {
namespace {

constexpr int kNL =
    repro::kLimbs; // must equal NL in kernels/numerics/repro.metal
constexpr int64_t kMaxTG = 1024;
// Default pass-1 shape: tg=256, ~64+ elements per thread, at most 160
// threadgroups
// (~41k threads). Measured sweep in
// docs/features/numerics/REPRODUCIBLE_REDUCTIONS.md: more groups cost more than
// they gain, because every threadgroup pays a fixed 20-limb normalise + merge
// at the end.
constexpr int64_t kDefaultSumGroups = 160;
constexpr int64_t kElemsPerThread = 64;
constexpr int64_t kDefaultRowGroups = 4096;
constexpr int64_t kU32Max = 0xffffffffll;

struct ReproDims {
  uint32_t n;
  uint32_t mode;
}; // byte-match .metal
struct RowDims {
  uint32_t rows, cols, rs, cs, mode;
};
struct ResDims {
  uint32_t n;
  uint32_t has_alo;
};

id<MTLComputePipelineState> pso_of(void *p) {
  return (__bridge id<MTLComputePipelineState>)p;
}
id<MTLBuffer> buf_of(MetalBuffer &b) {
  return (__bridge id<MTLBuffer>)b.mtl_handle();
}

int64_t check_tg(id<MTLComputePipelineState> pso, int64_t tg) {
  if (tg < 1 || tg > kMaxTG)
    throw std::invalid_argument("repro: tg must be in [1, 1024], got " +
                                std::to_string(tg));
  if (static_cast<NSUInteger>(tg) > pso.maxTotalThreadsPerThreadgroup)
    throw std::invalid_argument(
        "repro: tg=" + std::to_string(tg) + " exceeds pipeline limit " +
        std::to_string(pso.maxTotalThreadsPerThreadgroup));
  return tg;
}

void check_n(int64_t n, const char *what) {
  if (n < 0 || n > kU32Max)
    throw std::invalid_argument(std::string("repro: ") + what +
                                " out of range [0, 2^32)");
}

void check_matrix(int64_t m, int64_t n) {
  check_n(m, "rows");
  check_n(n, "columns");
  if (m && n > kU32Max / m)
    throw std::invalid_argument("repro: matrix exceeds uint32 indexing");
}

// One command buffer + compute encoder; dispatches are serial (default dispatch
// type), so later passes observe earlier writes.
class Encoder {
public:
  Encoder() {
    id<MTLCommandQueue> q =
        (__bridge id<MTLCommandQueue>)MetalContext::instance().queue_handle();
    cmd_ = [q commandBuffer];
    enc_ = [cmd_ computeCommandEncoder];
    if (!cmd_ || !enc_)
      throw std::runtime_error("repro: failed to create command encoder");
  }
  void dispatch(id<MTLComputePipelineState> pso,
                const std::vector<MetalBuffer *> &bufs, const void *bytes,
                size_t nbytes, int64_t groups, int64_t tg) {
    [enc_ setComputePipelineState:pso];
    NSUInteger i = 0;
    for (MetalBuffer *b : bufs)
      [enc_ setBuffer:buf_of(*b) offset:0 atIndex:i++];
    [enc_ setBytes:bytes length:nbytes atIndex:i];
    [enc_
         dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tg), 1, 1)];
  }
  void finish() {
    [enc_ endEncoding];
    [cmd_ commit];
    [cmd_ waitUntilCompleted];
    if (cmd_.status == MTLCommandBufferStatusError) {
      std::string msg = "repro: GPU command buffer failed";
      if (cmd_.error)
        msg += std::string(": ") + cmd_.error.localizedDescription.UTF8String;
      throw std::runtime_error(msg);
    }
  }

private:
  id<MTLCommandBuffer> cmd_;
  id<MTLComputeCommandEncoder> enc_;
};

// Two-pass sum/dot with explicit pipelines (so the fast-math test can swap
// them).
uint32_t run_reduce(id<MTLComputePipelineState> p1,
                    id<MTLComputePipelineState> fin, MetalBuffer &x,
                    MetalBuffer *y, int64_t n, ReproLaunch l) {
  check_n(n, "n");
  const int64_t tg = check_tg(p1, l.tg);
  check_tg(fin, tg);
  int64_t groups =
      l.groups > 0 ? l.groups
                   : std::max<int64_t>(
                         1, std::min<int64_t>(kDefaultSumGroups,
                                              (n + tg * kElemsPerThread - 1) /
                                                  (tg * kElemsPerThread)));
  if (groups > kU32Max / tg || groups > kU32Max / kNL)
    throw std::invalid_argument("repro: groups too large");
  MetalContext &ctx = MetalContext::instance();
  // partial limbs are int64: 2 f32 slots each
  auto part = ctx.alloc({groups * kNL * 2}, DType::F32);
  auto pflags = ctx.alloc({groups}, DType::I32);
  auto out = ctx.alloc({2}, DType::I32);
  Encoder e;
  ReproDims d1{static_cast<uint32_t>(n), 0};
  if (y)
    e.dispatch(p1, {&x, y, part.get(), pflags.get()}, &d1, sizeof(d1), groups,
               tg);
  else
    e.dispatch(p1, {&x, part.get(), pflags.get()}, &d1, sizeof(d1), groups, tg);
  ReproDims d2{static_cast<uint32_t>(groups), 0};
  e.dispatch(fin, {part.get(), pflags.get(), out.get()}, &d2, sizeof(d2), 1,
             tg);
  e.finish();
  uint32_t bits;
  std::memcpy(&bits, out->contents(), 4);
  return bits;
}

float as_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

} // namespace

void register_repro_kernels(KernelLibrary &lib) {
  lib.add_source("repro", kernels::repro_msl);
}

KernelLibrary &repro_library() {
  static KernelLibrary lib(MetalContext::instance(), register_repro_kernels);
  return lib;
}

float repro_sum_f32(KernelLibrary &lib, MetalBuffer &x, int64_t n,
                    ReproLaunch l) {
  if (x.dtype() != DType::F32 || x.size_bytes() < static_cast<size_t>(n) * 4)
    throw std::invalid_argument("repro_sum: buffer too small");
  return as_float(run_reduce(pso_of(lib.pipeline("repro_sum_partials")),
                             pso_of(lib.pipeline("repro_finish")), x, nullptr,
                             n, l));
}

float repro_dot_f32(KernelLibrary &lib, MetalBuffer &x, MetalBuffer &y,
                    int64_t n, ReproLaunch l) {
  if (x.dtype() != DType::F32 || y.dtype() != DType::F32 ||
      x.size_bytes() < static_cast<size_t>(n) * 4 ||
      y.size_bytes() < static_cast<size_t>(n) * 4)
    throw std::invalid_argument("repro_dot: buffer too small");
  return as_float(run_reduce(pso_of(lib.pipeline("repro_dot_partials")),
                             pso_of(lib.pipeline("repro_finish")), x, &y, n,
                             l));
}

namespace {
void run_rows(KernelLibrary &lib, MetalBuffer &A, MetalBuffer &x,
              MetalBuffer &y, const RowDims &d, ReproLaunch l) {
  if (&A == &y || &x == &y || A.dtype() != DType::F32 ||
      x.dtype() != DType::F32 || y.dtype() != DType::F32)
    throw std::invalid_argument("repro: invalid row storage");
  if (d.rows == 0)
    return;
  id<MTLComputePipelineState> p = pso_of(lib.pipeline("repro_rows"));
  const int64_t tg = check_tg(p, l.tg);
  const int64_t groups =
      l.groups > 0 ? l.groups : std::min<int64_t>(d.rows, kDefaultRowGroups);
  Encoder e;
  e.dispatch(p, {&A, &x, &y}, &d, sizeof(d), groups, tg);
  e.finish();
}
} // namespace

void repro_gemv_f32(KernelLibrary &lib, MetalBuffer &A, MetalBuffer &x,
                    MetalBuffer &y, int64_t M, int64_t N, ReproLaunch l) {
  check_matrix(M, N);
  if (A.size_bytes() < static_cast<size_t>(M * N) * 4 ||
      x.size_bytes() < static_cast<size_t>(N) * 4 ||
      y.size_bytes() < static_cast<size_t>(M) * 4)
    throw std::invalid_argument("repro_gemv: buffer too small");
  RowDims d{static_cast<uint32_t>(M), static_cast<uint32_t>(N),
            static_cast<uint32_t>(N), 1, 1};
  run_rows(lib, A, x, y, d, l);
}

void reduce_sum_axis0_repro(KernelLibrary &lib, MetalBuffer &a,
                            MetalBuffer &out, int64_t M, int64_t N,
                            ReproLaunch l) {
  check_matrix(M, N);
  if (a.size_bytes() < static_cast<size_t>(M * N) * 4 ||
      out.size_bytes() < static_cast<size_t>(N) * 4)
    throw std::invalid_argument("reduce_sum_axis0_repro: buffer too small");
  // "rows" of the kernel are the N output columns; each reduces M strided
  // elements.
  RowDims d{static_cast<uint32_t>(N), static_cast<uint32_t>(M), 1,
            static_cast<uint32_t>(N), 0};
  run_rows(lib, a, a /*unused x*/, out, d, l);
}

void repro_residual_df64(KernelLibrary &lib, MetalBuffer &a_hi,
                         MetalBuffer *a_lo, MetalBuffer &x_hi,
                         MetalBuffer &x_lo, MetalBuffer &b_hi,
                         MetalBuffer &b_lo, MetalBuffer &r, int64_t n,
                         ReproLaunch l) {
  check_matrix(n, n);
  if (n == 0)
    return;
  for (auto *buf : {&a_hi, a_lo, &x_hi, &x_lo, &b_hi, &b_lo})
    if (buf && (buf == &r || buf->dtype() != DType::F32))
      throw std::invalid_argument("repro: invalid limb");
  if (r.dtype() != DType::F32)
    throw std::invalid_argument("repro: invalid residual");
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n) * 4;
  if (a_hi.size_bytes() < nn || (a_lo && a_lo->size_bytes() < nn) ||
      x_hi.size_bytes() < static_cast<size_t>(n) * 4 ||
      x_lo.size_bytes() < static_cast<size_t>(n) * 4 ||
      b_hi.size_bytes() < static_cast<size_t>(n) * 4 ||
      b_lo.size_bytes() < static_cast<size_t>(n) * 4 ||
      r.size_bytes() < static_cast<size_t>(n) * 8)
    throw std::invalid_argument("repro_residual: buffer too small");
  id<MTLComputePipelineState> p = pso_of(lib.pipeline("repro_residual_rows"));
  const int64_t tg = check_tg(p, l.tg);
  const int64_t groups =
      l.groups > 0 ? l.groups : std::min<int64_t>(n, kDefaultRowGroups);
  ResDims d{static_cast<uint32_t>(n), a_lo ? 1u : 0u};
  Encoder e;
  e.dispatch(p, {&a_hi, a_lo ? a_lo : &a_hi, &x_hi, &x_lo, &b_hi, &b_lo, &r},
             &d, sizeof(d), groups, tg);
  e.finish();
}

// ---- host-pointer conveniences
// ----------------------------------------------------
namespace {
std::shared_ptr<MetalBuffer> upload(const void *p, int64_t nelem) {
  MetalContext &ctx = MetalContext::instance();
  auto b = ctx.alloc({std::max<int64_t>(nelem, 1)}, DType::F32);
  if (nelem > 0)
    std::memcpy(b->contents(), p, static_cast<size_t>(nelem) * 4);
  return b;
}
} // namespace

float repro_sum(const float *x, int64_t n, ReproLaunch l) {
  check_n(n, "n");
  if (n > 0 && !x)
    throw std::invalid_argument("repro_sum: null input");
  auto b = upload(x, n);
  return repro_sum_f32(repro_library(), *b, n, l);
}

float repro_dot(const float *x, const float *y, int64_t n, ReproLaunch l) {
  check_n(n, "n");
  if (n > 0 && (!x || !y))
    throw std::invalid_argument("repro_dot: null input");
  auto bx = upload(x, n), by = upload(y, n);
  return repro_dot_f32(repro_library(), *bx, *by, n, l);
}

void repro_gemv(const float *A, const float *x, float *y, int64_t M, int64_t N,
                ReproLaunch l) {
  check_matrix(M, N);
  if (M == 0)
    return;
  if (!A || !x || !y)
    throw std::invalid_argument("repro_gemv: null pointer");
  auto bA = upload(A, M * N), bx = upload(x, N);
  auto by = MetalContext::instance().alloc({M}, DType::F32);
  repro_gemv_f32(repro_library(), *bA, *bx, *by, M, N, l);
  std::memcpy(y, by->contents(), static_cast<size_t>(M) * 4);
}

void repro_sum_axis0(const float *a, float *out, int64_t M, int64_t N,
                     ReproLaunch l) {
  check_matrix(M, N);
  if (N == 0)
    return;
  if (!a || !out)
    throw std::invalid_argument("repro_sum_axis0: null pointer");
  auto ba = upload(a, M * N);
  auto bo = MetalContext::instance().alloc({N}, DType::F32);
  reduce_sum_axis0_repro(repro_library(), *ba, *bo, M, N, l);
  std::memcpy(out, bo->contents(), static_cast<size_t>(N) * 4);
}

void repro_residual(const double *A, const double *x, const double *b,
                    double *out, int n, int groups, int tg) {
  check_matrix(n, n);
  if (n == 0)
    return;
  if (!A || !x || !b || !out)
    throw std::invalid_argument("repro_residual: null pointer");
  const int64_t nn = static_cast<int64_t>(n) * n;
  MetalContext &ctx = MetalContext::instance();
  auto ah = ctx.alloc({nn}, DType::F32), al = ctx.alloc({nn}, DType::F32);
  auto xh = ctx.alloc({n}, DType::F32), xl = ctx.alloc({n}, DType::F32);
  auto bh = ctx.alloc({n}, DType::F32), bl = ctx.alloc({n}, DType::F32);
  auto r = ctx.alloc({2 * static_cast<int64_t>(n)}, DType::F32);
  float *pah = static_cast<float *>(ah->contents());
  float *pal = static_cast<float *>(al->contents());
  for (int64_t i = 0; i < nn; ++i)
    if (!repro_split_df64(A[i], &pah[i], &pal[i]))
      throw std::invalid_argument(
          "repro_residual: A outside f32 exponent range");
  float *pxh = static_cast<float *>(xh->contents());
  float *pxl = static_cast<float *>(xl->contents());
  float *pbh = static_cast<float *>(bh->contents());
  float *pbl = static_cast<float *>(bl->contents());
  for (int i = 0; i < n; ++i)
    if (!repro_split_df64(x[i], &pxh[i], &pxl[i]) ||
        !repro_split_df64(b[i], &pbh[i], &pbl[i]))
      throw std::invalid_argument(
          "repro_residual: x or b outside f32 exponent range");
  ReproLaunch l;
  l.groups = groups > 0 ? groups : 0;
  l.tg = tg > 0 ? tg : 256;
  repro_residual_df64(repro_library(), *ah, al.get(), *xh, *xl, *bh, *bl, *r, n,
                      l);
  const float *pr = static_cast<const float *>(r->contents());
  for (int64_t i = 0; i < n; ++i)
    out[i] =
        static_cast<double>(pr[2 * i]) + static_cast<double>(pr[2 * i + 1]);
}

// ---- test-only fast-math build
// -----------------------------------------------------
float repro_sum_fastmath_for_test(const float *x, int64_t n, ReproLaunch l) {
  static id<MTLComputePipelineState> p1 = nil, fin = nil;
  static std::once_flag once;
  std::call_once(once, [] {
    id<MTLDevice> dev =
        (__bridge id<MTLDevice>)MetalContext::instance().device_handle();
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) &&                                 \
    __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored                                               \
    "-Wdeprecated-declarations" // Pre-15 negative control only.
      opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = YES;
#endif
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:kernels::repro_msl];
    if (!src)
      throw std::runtime_error("repro MSL source is not UTF-8");
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib)
      throw std::runtime_error("repro fast-math compile failed");
    id<MTLFunction> partials = [lib newFunctionWithName:@"repro_sum_partials"];
    id<MTLFunction> finish = [lib newFunctionWithName:@"repro_finish"];
    if (!partials || !finish)
      throw std::runtime_error("repro fast-math functions missing");
    p1 = [dev newComputePipelineStateWithFunction:partials error:&err];
    fin = [dev newComputePipelineStateWithFunction:finish error:&err];
    if (!p1 || !fin)
      throw std::runtime_error("repro fast-math pipeline failed");
  });
  auto b = upload(x, n);
  return as_float(run_reduce(p1, fin, *b, nullptr, n, l));
}

} // namespace metalsci

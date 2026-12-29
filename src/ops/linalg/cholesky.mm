#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metalsci/ops/cholesky.h"

#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"

#include "kernels_cholesky.h" // generated: metalsci::kernels::cholesky_msl

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "metalsci/core/validation.h"

namespace metalsci {

// Block size. Capped by THREADGROUP MEMORY, not by GEMM efficiency: the panel
// kernels hold an NB x NB block in threadgroup memory, so NB=64 is 16 KB
// against the 32 KB Apple GPUs provide. NB=128 would need 64 KB and does not
// fit. Must match CHOL_NB in kernels/linalg/cholesky.metal.
constexpr int64_t kCholNB = 64;
constexpr NSUInteger kCholTG = 256; // must match CHOL_TG
// Block-column strips per trailing update. A22 is symmetric but MPS has no
// SYRK, so one square GEMM computes both triangles and wastes half the FLOPs; P
// strips would cut the computed area from m^2 to m^2(P+1)/2P. Measured at
// N=4096, P=1 -> 46.1 ms, P=2 -> 46.1, P=4 -> 48.7, P=8 -> 57.6, P=16 -> 71.1.
// Halving the FLOPs does not help because the trailing GEMM is not
// compute-bound at rank 64 (502 GFLOP/s at M=2048), so narrower strips land in
// an even less efficient regime and add an MPS encode each. Production does not
// accept strip-count overrides.
constexpr int64_t kCholStrips = 1;

namespace {
struct CholDims {
  uint32_t n, k, nb, m;
};

// A row-major [rows, cols] f32 window into a larger matrix of leading dimension
// `ld`. rowBytes stays ld*4 so the view is a genuine submatrix, not a copy.
MPSMatrix *window(id<MTLBuffer> buf, int64_t row, int64_t col, int64_t rows,
                  int64_t cols, int64_t ld) {
  MPSMatrixDescriptor *d = [MPSMatrixDescriptor
      matrixDescriptorWithRows:(NSUInteger)rows
                       columns:(NSUInteger)cols
                      rowBytes:(NSUInteger)ld * sizeof(float)
                      dataType:MPSDataTypeFloat32];
  return [[MPSMatrix alloc]
      initWithBuffer:buf
              offset:(NSUInteger)((row * ld + col) * (int64_t)sizeof(float))
          descriptor:d];
}
} // namespace

KernelLibrary &cholesky_lib() {
  static KernelLibrary lib(MetalContext::instance(), register_cholesky_kernels);
  return lib;
}

void register_cholesky_kernels(KernelLibrary &lib) {
  lib.add_source("cholesky", kernels::cholesky_msl);
}

int cholesky_f32(MetalContext &ctx, KernelLibrary &lib, MetalBuffer &A,
                 int64_t N) {
  if (!N)
    return 0;
  require_f32(A, checked_extent(N, N));

  id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device_handle();
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.queue_handle();
  id<MTLBuffer> a = (__bridge id<MTLBuffer>)A.mtl_handle();

  auto pso = [&](const char *name) {
    return (__bridge id<MTLComputePipelineState>)lib.pipeline(name);
  };
  id<MTLComputePipelineState> pso_panel = pso("chol_panel");
  static const bool kChunkedTrsm = [] {
    if (const char *e = getenv("METALSCI_CHOL_TRSM_CHUNKED"))
      return atoi(e) != 0;
    return false;
  }();
  id<MTLComputePipelineState> pso_zero = pso("chol_zero_upper");

  // TRSM strategy: "gemm" inverts the diagonal block and turns the panel solve
  // into an MPS GEMM; "kernel" uses the hand-written per-row substitution.
  static const bool kGemmTrsm = [] {
    if (const char *e = getenv("METALSCI_CHOL_TRSM"))
      return std::string(e) == "gemm";
    return true;
  }();
  auto status = ctx.alloc({1}, DType::I32);
  *static_cast<uint32_t *>(status->contents()) = 0u; // nothing in flight yet
  id<MTLBuffer> st = (__bridge id<MTLBuffer>)status->mtl_handle();

  // Profiling sums GPUStartTime/GPUEndTime in separate command buffers.
  // Execute every phase: skipping one changes the inputs to subsequent phases.
  // Extra round trips make the ratios more useful than the total time.
  static const bool kProfilePhases = [] {
    const char *e = getenv("METALSCI_CHOL_PROFILE");
    return e && atoi(e) != 0;
  }();
  double g_panel = 0.0, g_trsm = 0.0, g_gemm = 0.0;

  @autoreleasepool {
    // ONE command buffer for every block step. Metal hazard-tracks within a
    // command buffer, so the panel -> trsm -> GEMM read-after-write chain is
    // ordered without explicit barriers, and the driver round trip is paid once
    // for the whole factorisation instead of once per block.
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = nil;
    auto begin = [&]() {
      if (!enc)
        enc = [cmd computeCommandEncoder];
    };
    auto flush = [&]() {
      if (enc) {
        [enc endEncoding];
        enc = nil;
      }
    };

    // Opt-in MPS panel solve. At N=4096 the full factorisation takes 62.2 ms
    // with MPS versus 47.3 ms with the default one-thread-per-row kernel.
    static const bool kMpsTrsm = [] {
      if (const char *e = getenv("METALSCI_CHOL_MPS_TRSM"))
        return atoi(e) != 0;
      return false;
    }();

    constexpr int64_t kNB = kCholNB;
    // Every block with a trailing panel has width kNB. Prepare only the
    // selected path, and no TRSM resources for a single-block factorization.
    const bool solve_panel = N > kNB;
    const bool use_gemm = solve_panel && kGemmTrsm;
    id<MTLComputePipelineState> pso_trsm = nil, pso_inv = nil, pso_copy = nil;
    std::shared_ptr<MetalBuffer> linv, panel;
    id<MTLBuffer> bl = nil, bp = nil;
    if (use_gemm) {
      pso_inv = pso("chol_invert_panel");
      pso_copy = pso("chol_copy_panel");
      linv = ctx.alloc({kCholNB, kCholNB}, DType::F32);
      // MPS cannot alias the input. The first trailing panel is the largest.
      panel = ctx.alloc({N - kCholNB, kCholNB}, DType::F32);
      bl = (__bridge id<MTLBuffer>)linv->mtl_handle();
      bp = (__bridge id<MTLBuffer>)panel->mtl_handle();
    } else if (solve_panel && !kMpsTrsm) {
      pso_trsm =
          pso(kChunkedTrsm ? "chol_trsm_right_chunked" : "chol_trsm_right");
    }
    auto phase_end = [&](double *acc) {
      if (!kProfilePhases)
        return;
      flush();
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("Cholesky phase failed");
      *acc += cmd.GPUEndTime - cmd.GPUStartTime;
      cmd = [queue commandBuffer];
    };

    for (int64_t k = 0; k < N; k += kNB) {
      const int64_t nb = std::min<int64_t>(kNB, N - k);
      const int64_t m = N - k - nb;
      CholDims d{(uint32_t)N, (uint32_t)k, (uint32_t)nb, (uint32_t)m};

      // (1) factor the diagonal block, one threadgroup.
      begin();
      [enc setComputePipelineState:pso_panel];
      [enc setBuffer:a offset:0 atIndex:0];
      [enc setBytes:&d length:sizeof(d) atIndex:1];
      [enc setBuffer:st offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(kCholTG, 1, 1)];
      phase_end(&g_panel);

      if (m > 0) {
        if (use_gemm) {
          // GEMM panel solve: invert L11 once, then L21 = A21 * (L11^-1)^T.
          begin();
          [enc setComputePipelineState:pso_inv];
          [enc setBuffer:a offset:0 atIndex:0];
          [enc setBuffer:bl offset:0 atIndex:1];
          [enc setBytes:&d length:sizeof(d) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(kCholTG, 1, 1)];
          flush();

          MPSMatrix *a21 = window(a, k + nb, k, m, nb, N);
          MPSMatrix *mli = window(bl, 0, 0, nb, nb, nb);
          MPSMatrix *mpanel = window(bp, 0, 0, m, nb, nb);
          MPSMatrixMultiplication *mm =
              [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                transposeLeft:NO
                                               transposeRight:YES
                                                   resultRows:(NSUInteger)m
                                                resultColumns:(NSUInteger)nb
                                              interiorColumns:(NSUInteger)nb
                                                        alpha:1.0
                                                         beta:0.0];
          [mm encodeToCommandBuffer:cmd
                         leftMatrix:a21
                        rightMatrix:mli
                       resultMatrix:mpanel];

          begin();
          [enc setComputePipelineState:pso_copy];
          [enc setBuffer:bp offset:0 atIndex:0];
          [enc setBuffer:a offset:0 atIndex:1];
          [enc setBytes:&d length:sizeof(d) atIndex:2];
          [enc dispatchThreads:MTLSizeMake((NSUInteger)(m * nb), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(kCholTG, 1, 1)];
        } else if (kMpsTrsm) {
          // Right-side triangular solve of order nb with m independent rows.
          flush();
          MPSMatrix *l11 = window(a, k, k, nb, nb, N);
          MPSMatrix *a21 = window(a, k + nb, k, m, nb, N);
          MPSMatrixSolveTriangular *ts =
              [[MPSMatrixSolveTriangular alloc] initWithDevice:dev
                                                         right:YES
                                                         upper:NO
                                                     transpose:YES
                                                          unit:NO
                                                         order:(NSUInteger)nb
                                        numberOfRightHandSides:(NSUInteger)m
                                                         alpha:1.0];
          // Solves in place: rightHandSide and solution are the same window.
          // Apple does not document whether that is legal, exactly as with the
          // GEMM aliasing below -- CholeskyMatchesLapack is what establishes
          // it.
          [ts encodeToCommandBuffer:cmd
                       sourceMatrix:l11
                rightHandSideMatrix:a21
                     solutionMatrix:a21];
        } else {
          begin();
          // (2) L21 = A21 · L11⁻ᵀ. Each thread handles one independent row.
          [enc setComputePipelineState:pso_trsm];
          [enc setBuffer:a offset:0 atIndex:0];
          [enc setBytes:&d length:sizeof(d) atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((m + kCholTG - 1) /
                                                             kCholTG),
                                                1, 1)
              threadsPerThreadgroup:MTLSizeMake(kCholTG, 1, 1)];
        }

        // (3) trailing update A22 -= L21 · L21ᵀ, via MPS. This is where all the
        // FLOPs are. Both operands and the result are disjoint windows of the
        // SAME buffer; MPS documents in-place only for the decomposition
        // kernels and is silent about GEMM aliasing, so CholeskyMatchesLapack
        // is what establishes that disjoint windows are safe here.
        phase_end(&g_trsm);

        // A22 is symmetric, so only its lower triangle is needed — but MPS has
        // no SYRK, and one square GEMM computes both triangles, wasting half
        // the FLOPs. Instead the update is issued as kCholStrips block-COLUMN
        // strips, each covering only the rows at or below its first column:
        //
        //     A22[c0:m, c0:c1] -= L21[c0:m, :] · L21[c0:c1, :]ᵀ
        //
        // which walks the lower triangle in a staircase. With P strips the
        // computed area is m²(P+1)/2P against the m²/2 actually needed, so
        // waste falls from 2.00x (P=1) to 1.25x (P=4) — at the cost of P MPS
        // encodes per block step instead of one. The strict upper triangle of
        // A22 is left stale, which is safe because every later step reads only
        // the lower triangle, and chol_zero_upper clears it at the end.
        flush();
        const int64_t strips =
            std::min<int64_t>(kCholStrips, std::max<int64_t>(1, m / nb));
        const int64_t w = (m + strips - 1) / strips;
        for (int64_t c0 = 0; c0 < m; c0 += w) {
          const int64_t cw = std::min<int64_t>(w, m - c0);
          const int64_t rows = m - c0;
          MPSMatrix *lhs = window(a, k + nb + c0, k, rows, nb, N);
          MPSMatrix *rhs = window(a, k + nb + c0, k, cw, nb, N);
          MPSMatrix *dst = window(a, k + nb + c0, k + nb + c0, rows, cw, N);
          MPSMatrixMultiplication *mm =
              [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                transposeLeft:NO
                                               transposeRight:YES
                                                   resultRows:(NSUInteger)rows
                                                resultColumns:(NSUInteger)cw
                                              interiorColumns:(NSUInteger)nb
                                                        alpha:-1.0
                                                         beta:1.0];
          [mm encodeToCommandBuffer:cmd
                         leftMatrix:lhs
                        rightMatrix:rhs
                       resultMatrix:dst];
        }
        phase_end(&g_gemm);
      }
    }

    // Leave a clean L rather than L over the caller's original upper triangle.
    CholDims dz{(uint32_t)N, 0, 0, 0};
    begin();
    [enc setComputePipelineState:pso_zero];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBytes:&dz length:sizeof(dz) atIndex:1];
    [enc dispatchThreads:MTLSizeMake((NSUInteger)(N * N), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kCholTG, 1, 1)];
    flush();

    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      return -1;
  }

  if (kProfilePhases) {
    fprintf(stderr, "[chol N=%lld] panel=%.1fms trsm=%.1fms gemm=%.1fms\n",
            (long long)N, g_panel * 1e3, g_trsm * 1e3, g_gemm * 1e3);
  }
  return (int)*static_cast<const uint32_t *>(status->contents());
}

} // namespace metalsci

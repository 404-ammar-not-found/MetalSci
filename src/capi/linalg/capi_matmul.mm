#include "metalsci/capi/metal_capi.h"
#include "../buffer_handle.h"
#include "metalsci/cpu/cpu_matmul.h"
#include "metalsci/core/validation.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/kernel_library.h"
#include <algorithm>
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/matmul.h"
#include "metalsci/ops/mps_matmul.h"
#include "metalsci/runtime/dispatcher.h"
#include <cstring>

using namespace metalsci;

namespace {

// Matmul kernel is compiled once, on first use.
KernelLibrary& matmul_lib() {
  static KernelLibrary lib(MetalContext::instance());
  static int once = (register_matmul_kernel(lib), 0);
  (void)once;
  return lib;
}

// FLOP (2*M*N*K) crossover above which the end-to-end GPU path beats CPU BLAS
// for HOST operands. The GPU arm is MPS (MetalPerformanceShaders) — Apple's
// tuned matmul, the same one PyTorch MPS uses.
//
// Calibration on Apple M4 Pro (f32):
//  * MPS *resident* (data already on GPU) beats Accelerate from N>=2048
//    (1.5-1.75x; ~5.5 vs ~3.0 TFLOP/s) — the real GPU win, see
//    metal_mps_matmul_resident.
//  * MPS *host/e2e* (this path, incl. H2D/D2H copies + per-call setup) only
//    reaches break-even around N~4096-5120; below that the CPU wins. So the
//    host-operand router favors the CPU until the work is large, and the robust
//    GPU advantage lives in the resident path (a pipeline / the PJRT backend,
//    where operands stay on-device — which is exactly why PyTorch/JAX keep
//    tensors resident rather than auto-routing per op).
constexpr double kAutoGpuFlopThreshold = 1.4e11;  // ~2*4096^3; measured e2e crossover

}  // namespace

int metal_matmul_f32(const float* A, const float* B, float* C,
                     int64_t M, int64_t K, int64_t N) {
  if (!A || !B || !C || !valid_product(M,K,N)) return 2;
  try {
    MetalContext& ctx = MetalContext::instance();
    Dispatcher disp(ctx);
    auto da = ctx.from_host(A, {M, K}, DType::F32);
    auto db = ctx.from_host(B, {K, N}, DType::F32);
    auto out = matmul(ctx, matmul_lib(), disp, *da, *db);
    disp.wait();
    std::memcpy(C, out->contents(), sizeof(float) * static_cast<size_t>(M * N));
    return 0;
  } catch (...) {
    return 1;
  }
}

int metal_matmul_resident(metal_buffer_t A, metal_buffer_t B, metal_buffer_t C,
                          int64_t M, int64_t K, int64_t N) {
  if (!A || !B || !C) return 2;
  try {
    auto& a = *static_cast<BufferHandle*>(A);
    auto& b = *static_cast<BufferHandle*>(B);
    auto& c = *static_cast<BufferHandle*>(C);
    Dispatcher disp(MetalContext::instance());
    matmul_into(matmul_lib(), disp, *a, *b, *c, M, K, N);
    disp.wait();
    return 0;
  } catch (...) {
    return 1;
  }
}

int metal_mps_matmul_f32(const float* A, const float* B, float* C,
                         int64_t M, int64_t K, int64_t N) {
  if (!A || !B || !C || !valid_product(M,K,N)) return 2;
  try {
    MetalContext& ctx = MetalContext::instance();
    auto da = ctx.from_host(A, {M, K}, DType::F32);
    auto db = ctx.from_host(B, {K, N}, DType::F32);
    auto dc = ctx.alloc({M, N}, DType::F32);
    mps_matmul_into(ctx, *da, *db, *dc, M, K, N);
    std::memcpy(C, dc->contents(), sizeof(float) * static_cast<size_t>(M * N));
    return 0;
  } catch (...) {
    return 1;
  }
}

int metal_bmm_f32(void* a, void* b, void* out, int64_t batch, int64_t m, int64_t k, int64_t n) {
  if (!a || !b || !out) return 2;
  try {
    mps_bmm_into(MetalContext::instance(), **static_cast<BufferHandle*>(a),
                 **static_cast<BufferHandle*>(b), **static_cast<BufferHandle*>(out), batch,m,k,n);
    return 0;
  } catch (...) { return 1; }
}

int metal_mps_matmul_resident(metal_buffer_t A, metal_buffer_t B, metal_buffer_t C,
                              int64_t M, int64_t K, int64_t N) {
  if (!A || !B || !C) return 2;
  try {
    auto& a = *static_cast<BufferHandle*>(A);
    auto& b = *static_cast<BufferHandle*>(B);
    auto& c = *static_cast<BufferHandle*>(C);
    mps_matmul_into(MetalContext::instance(), *a, *b, *c, M, K, N);
    return 0;
  } catch (...) {
    return 1;
  }
}

void metal_cpu_matmul_f32(const float* A, const float* B, float* C,
                          int64_t M, int64_t K, int64_t N) {
  cpu_matmul_f32(A, B, C, M, K, N);
}

// Calibrated on Apple M4 Pro (f32): for host operands the GPU only wins once the
// work is large enough to amortize the H2D/D2H copies (~2*M*N*K FLOPs). Below the
// threshold Accelerate/BLAS wins. See benchmarks/linalg/bench_matmul.py + calibration.
static bool auto_prefer_gpu(int64_t M, int64_t K, int64_t N) {
  // 2*M*N*K FLOPs; threshold picked from the measured crossover.
  const double work = 2.0 * static_cast<double>(M) * static_cast<double>(N) *
                      static_cast<double>(K);
  return work >= kAutoGpuFlopThreshold;
}

int metal_matmul_auto_f32(const float* A, const float* B, float* C,
                          int64_t M, int64_t K, int64_t N, int* used_gpu) {
  if (!A || !B || !C || !valid_product(M,K,N) || std::max({M,K,N})>INT32_MAX) return 2;
  const bool gpu = auto_prefer_gpu(M, K, N);
  if (used_gpu) *used_gpu = gpu ? 1 : 0;
  if (gpu) return metal_mps_matmul_f32(A, B, C, M, K, N);  // MPS: Apple's tuned GPU matmul
  cpu_matmul_f32(A, B, C, M, K, N);
  return 0;
}

#include "metalsci/ops/curve_fit.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include "kernels_curve_fit.h"
#include "kernels_fit_peaks.h"
#import <Metal/Metal.h>
#include <cstring>
#include <stdexcept>

namespace metalsci {
void curve_fit_f32(const float* x, const float* y, const float* initial,
                        float* params, float* rss, int32_t* status, int32_t* iterations,
                        int64_t batch, int64_t samples, int n, int limit, bool peaks) {
  if (!x || !y || !initial || !params || !rss || !status || !iterations ||
      (n != 4 && n != (peaks ? 6 : 3)) || samples < n || samples > INT32_MAX ||
      batch < 1 || batch > INT32_MAX / samples || batch > INT32_MAX / 32 ||
      limit < 1 || limit > 256) throw std::invalid_argument("invalid curve fit arguments");
  auto& ctx = MetalContext::instance();
  static auto load = [](const char* name, const char* source) {
    auto lib = std::make_unique<KernelLibrary>(MetalContext::instance());
    lib->add_source(name, source);
    auto pipeline = lib->pipeline(name);
    if ([(__bridge id<MTLComputePipelineState>)pipeline threadExecutionWidth] != 32)
      throw std::runtime_error("curve fitting requires SIMD width 32");
    return std::make_pair(std::move(lib), pipeline);
  };
  void* pipeline;
  if (peaks) {
    static auto state = load("fit_peaks_f32", kernels::fit_peaks_msl);
    pipeline = state.second;
  } else {
    static auto state = load("curve_fit_f32", kernels::curve_fit_msl);
    pipeline = state.second;
  }
  auto dx = ctx.from_host(x, {n == 6 ? 2 : 1, samples}, DType::F32);
  auto dy = ctx.from_host(y, {batch, samples}, DType::F32);
  auto start = ctx.from_host(initial, {batch, n}, DType::F32);
  auto p = ctx.alloc({batch, n}, DType::F32);
  auto cost = ctx.alloc({batch}, DType::F32);
  auto flags = ctx.alloc({batch}, DType::I32);
  auto count = ctx.alloc({batch}, DType::I32);
  uint32_t dims[] = {uint32_t(samples), uint32_t(n), uint32_t(limit)};
  Dispatcher disp(ctx);
  disp.dispatch_threadgroups(pipeline, {dx.get(), dy.get(), start.get(), p.get(),
                                       cost.get(), flags.get(), count.get()},
                             batch, 1, 1, 32, 1, 1, dims, sizeof(dims));
  disp.wait();
  std::memcpy(params, p->contents(), batch*n*sizeof(float));
  std::memcpy(rss, cost->contents(), batch*sizeof(float));
  std::memcpy(status, flags->contents(), batch*sizeof(int32_t));
  std::memcpy(iterations, count->contents(), batch*sizeof(int32_t));
}
}  // namespace metalsci

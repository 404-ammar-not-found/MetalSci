#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include "kernels_multi_peak.h"
#include "kernels_voigt.h"
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

// Private ctypes entry. Packed columns: amplitudes, background, then shape
// parameters (center and one or two widths) for each peak.
extern "C" int metal_multi_peak_f32(const float* x, const float* y, const float* start,
    float* params, float* residual, int32_t* status, int32_t* iterations,
    int64_t batch, int64_t samples, int peaks, int model, int bg, int limit) {
  using namespace metalsci;
  if (!x || !y || !start || !params || !residual || !status || !iterations ||
      peaks < 1 || peaks > 3 || model < 0 || model > 2 || bg < 1 || bg > 2 ||
      limit < 1 || limit > 256) return 2;
  const int n = peaks*(model == 2 ? 4 : 3) + bg;
  if (samples < n || samples > INT32_MAX || batch < 1 || batch > INT32_MAX/32 ||
      batch > INT32_MAX/samples) return 2;
  @autoreleasepool {
    try {
      auto& ctx = MetalContext::instance();
      static auto state = [] {
        auto lib = std::make_unique<KernelLibrary>(MetalContext::instance());
        lib->add_source("multi_peak", std::string(kernels::voigt_msl)+"\n"+kernels::multi_peak_msl);
        auto pipeline = lib->pipeline("multi_peak");
        if ([(__bridge id<MTLComputePipelineState>)pipeline threadExecutionWidth] != 32)
          throw std::runtime_error("multi_peak requires SIMD width 32");
        return std::make_pair(std::move(lib), pipeline);
      }();
      auto grid = ctx.from_host(x, {samples}, DType::F32);
      auto data = ctx.from_host(y, {batch,samples}, DType::F32);
      auto p = ctx.from_host(start, {batch,n}, DType::F32);
      auto r = ctx.alloc({batch,samples}, DType::F32);
      auto flags = ctx.alloc({batch}, DType::I32);
      auto count = ctx.alloc({batch}, DType::I32);
      uint32_t dims[] = {uint32_t(samples), uint32_t(peaks), uint32_t(model),
                         uint32_t(bg), uint32_t(limit)};
      Dispatcher disp(ctx);
      disp.dispatch_threadgroups(state.second, {grid.get(), data.get(), p.get(), r.get(),
          flags.get(), count.get()}, batch, 1, 1, 32, 1, 1, dims, sizeof(dims));
      disp.wait();
      std::memcpy(params, p->contents(), batch*n*sizeof(float));
      std::memcpy(residual, r->contents(), batch*samples*sizeof(float));
      std::memcpy(status, flags->contents(), batch*sizeof(int32_t));
      std::memcpy(iterations, count->contents(), batch*sizeof(int32_t));
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "multi_peak: %s\n", e.what());
      return 1;
    } catch (...) { return 1; }
  }
}

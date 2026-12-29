#include "../../ops/optimize/fit_workspace.h"
#include "../last_error.h"
#include "kernels_multi_peak.h"
#include "kernels_voigt.h"
#include "metalsci/metal/kernel_library.h"
#import <Metal/Metal.h>
#include <cstring>
#include <stdexcept>

// Private ctypes entry. Packed columns: amplitudes, background, then shape
// parameters (center and one or two widths) for each peak.
extern "C" int metal_multi_peak_f32(const float *x, const float *y,
                                    const float *start, float *params,
                                    float *residual, int32_t *status,
                                    int32_t *iterations, int64_t batch,
                                    int64_t samples, int peaks, int model,
                                    int bg, int limit) {
  metalsci::capi::clear_last_error();
  using namespace metalsci;
  if (!x || !y || !start || !params || !residual || !status || !iterations ||
      peaks < 1 || peaks > 3 || model < 0 || model > 2 || bg < 1 || bg > 2 ||
      limit < 1 || limit > 256)
    return metalsci::capi::fail(2, "invalid arguments");
  const int n = peaks * (model == 2 ? 4 : 3) + bg;
  if (samples < n || samples > INT32_MAX || batch < 1 ||
      batch > INT32_MAX / 32 || batch > INT32_MAX / samples)
    return metalsci::capi::fail(2, "invalid arguments");
  @autoreleasepool {
    try {
      static auto state = [] {
        auto lib = std::make_unique<KernelLibrary>(MetalContext::instance());
        lib->add_source("multi_peak", std::string(kernels::voigt_msl) + "\n" +
                                          kernels::multi_peak_msl);
        auto pipeline = lib->pipeline("multi_peak");
        if ([(__bridge id<MTLComputePipelineState>)
                    pipeline threadExecutionWidth] != 32)
          throw std::runtime_error("multi_peak requires SIMD width 32");
        return std::make_pair(std::move(lib), pipeline);
      }();
      detail::FitWorkspace ws(x, y, start, batch, samples, n);
      auto *r = ws.lease.alloc({batch, samples});
      uint32_t dims[] = {uint32_t(samples), uint32_t(peaks), uint32_t(model),
                         uint32_t(bg), uint32_t(limit)};
      ws.dispatch(state.second,
                  {ws.grid, ws.data, ws.start, r, ws.flags, ws.count}, dims,
                  sizeof(dims));
      std::memcpy(params, ws.start->contents(), ws.start->size_bytes());
      std::memcpy(residual, r->contents(), r->size_bytes());
      ws.diagnostics(status, iterations);
      return 0;
    } catch (const std::exception &e) {
      return metalsci::capi::fail(1, e.what());
    } catch (...) {
      return metalsci::capi::fail(1, "unknown error");
    }
  }
}

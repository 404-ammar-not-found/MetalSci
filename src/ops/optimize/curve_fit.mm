#include "metalsci/ops/curve_fit.h"
#include "fit_workspace.h"
#include "kernels_curve_fit.h"
#include "kernels_fit_peaks.h"
#include "kernels_voigt.h"
#include "metalsci/metal/kernel_library.h"
#import <Metal/Metal.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace metalsci {
void curve_fit_f32(const float *x, const float *y, const float *initial,
                   float *params, float *rss, int32_t *status,
                   int32_t *iterations, int64_t batch, int64_t samples, int n,
                   int limit, bool peaks, const float *weights,
                   const float *bounds, float *cov, bool absolute) {
  fit_loss_f32(x, y, initial, params, rss, status, iterations, batch, samples,
               n, limit, peaks, weights, bounds, cov, absolute, 0, 1, nullptr);
}

void fit_loss_f32(const float *x, const float *y, const float *initial,
                  float *params, float *rss, int32_t *status,
                  int32_t *iterations, int64_t batch, int64_t samples, int n,
                  int limit, bool peaks, const float *weights,
                  const float *bounds, float *cov, bool absolute, int loss,
                  float scale, float *objective) {
  if (loss < 0 || loss > 2 || !(scale > 0 && std::isnormal(scale)) ||
      (loss && (cov || !objective)) || (objective && !bounds))
    throw std::invalid_argument("invalid loss options");
  if (!x || !y || !initial || !params || !rss || !status || !iterations ||
      (!bounds && (weights || cov)) || (cov && batch > INT32_MAX / 36) ||
      (bounds ? (n < 3 || n > 6) : (n != 4 && n != (peaks ? 6 : 3))) ||
      samples < n || samples > INT32_MAX || batch < 1 ||
      batch > INT32_MAX / samples || batch > INT32_MAX / 32 || limit < 1 ||
      limit > 256)
    throw std::invalid_argument("invalid curve fit arguments");
  static auto load = [](const char *name, const char *source) {
    auto lib = std::make_unique<KernelLibrary>(MetalContext::instance());
    lib->add_source(name, source);
    auto pipeline = lib->pipeline(name);
    if ([(__bridge id<MTLComputePipelineState>)pipeline threadExecutionWidth] !=
        32)
      throw std::runtime_error("curve fitting requires SIMD width 32");
    return std::make_pair(std::move(lib), pipeline);
  };
  void *pipeline;
  if (peaks || bounds) {
    static auto state = load("fit_peaks_f32", (std::string(kernels::voigt_msl) +
                                               "\n" + kernels::fit_peaks_msl)
                                                  .c_str());
    pipeline = state.second;
  } else {
    static auto state = load("curve_fit_f32", kernels::curve_fit_msl);
    pipeline = state.second;
  }
  detail::FitWorkspace ws(x, y, initial, batch, samples, n, n == 6 ? 2 : 1);
  auto *p = ws.lease.alloc({batch, n});
  auto *cost = ws.lease.alloc({batch});
  uint32_t dims[] = {uint32_t(samples),
                     uint32_t(n),
                     uint32_t(limit),
                     uint32_t(peaks),
                     uint32_t(weights != nullptr),
                     uint32_t(cov != nullptr),
                     uint32_t(absolute),
                     uint32_t(loss),
                     0,
                     uint32_t(objective != nullptr)};
  std::memcpy(&dims[8], &scale, sizeof(scale));
  std::vector<MetalBuffer *> args{ws.grid, ws.data,  ws.start, p,
                                  cost,    ws.flags, ws.count};
  MetalBuffer *covariance = nullptr, *obj = nullptr;
  if (peaks || bounds) {
    float defaults[12];
    for (int k = 0; k < n; ++k) {
      defaults[k] = (k == n - 2 || (n == 6 && k == 3)) ? 1e-37f : -INFINITY;
      defaults[n + k] = INFINITY;
    }
    auto *box = ws.lease.upload(bounds ? bounds : defaults, {2, n});
    auto *w = weights ? ws.lease.upload(weights, {batch, samples}) : ws.data;
    covariance = cov ? ws.lease.alloc({batch, n, n}) : ws.lease.alloc({1});
    obj = objective ? ws.lease.alloc({batch}) : cost;
    args.insert(args.end(), {w, box, covariance, obj});
  }
  ws.dispatch(pipeline, args, dims,
              peaks || bounds ? sizeof(dims) : 3 * sizeof(uint32_t));
  if (objective)
    std::memcpy(objective, obj->contents(), obj->size_bytes());
  if (cov)
    std::memcpy(cov, covariance->contents(), covariance->size_bytes());
  std::memcpy(params, p->contents(), p->size_bytes());
  std::memcpy(rss, cost->contents(), cost->size_bytes());
  ws.diagnostics(status, iterations);
}
} // namespace metalsci

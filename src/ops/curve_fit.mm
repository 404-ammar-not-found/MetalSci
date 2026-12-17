#include "metalsci/ops/curve_fit.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include "kernels_curve_fit.h"
#include "kernels_fit_peaks.h"
#include "kernels_voigt.h"
#include <cmath>
#import <Metal/Metal.h>
#include <cstring>
#include <stdexcept>

namespace metalsci {
void curve_fit_f32(const float* x, const float* y, const float* initial,
                        float* params, float* rss, int32_t* status, int32_t* iterations,
                        int64_t batch, int64_t samples, int n, int limit, bool peaks,
                        const float* weights, const float* bounds, float* cov, bool absolute) {
  fit_loss_f32(x,y,initial,params,rss,status,iterations,batch,samples,n,limit,
               peaks,weights,bounds,cov,absolute,0,1,nullptr);
}

void fit_loss_f32(const float* x, const float* y, const float* initial,
                  float* params, float* rss, int32_t* status, int32_t* iterations,
                  int64_t batch, int64_t samples, int n, int limit, bool peaks,
                  const float* weights, const float* bounds, float* cov, bool absolute,
                  int loss, float scale, float* objective) {
  if (loss<0 || loss>2 || !(scale>0 && std::isnormal(scale)) ||
      (loss && (cov || !objective)) || (objective && !bounds))
    throw std::invalid_argument("invalid loss options");
  if (!x || !y || !initial || !params || !rss || !status || !iterations ||
      (!bounds && (weights || cov)) || (cov && batch > INT32_MAX / 36) ||
      (bounds ? (n<3 || n>6) : (n != 4 && n != (peaks ? 6 : 3))) || samples < n || samples > INT32_MAX ||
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
  if (peaks || bounds) {
    static auto state = load("fit_peaks_f32", (std::string(kernels::voigt_msl)+"\n"+kernels::fit_peaks_msl).c_str());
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
  uint32_t dims[] = {uint32_t(samples), uint32_t(n), uint32_t(limit), uint32_t(peaks),
                     uint32_t(weights!=nullptr), uint32_t(cov!=nullptr), uint32_t(absolute),
                     uint32_t(loss), 0, uint32_t(objective!=nullptr)};
  std::memcpy(&dims[8], &scale, sizeof(scale));
  std::vector<MetalBuffer*> args{dx.get(),dy.get(),start.get(),p.get(),cost.get(),flags.get(),count.get()};
  std::shared_ptr<MetalBuffer> w, box, covariance, obj;
  if (peaks || bounds) {
    float defaults[12];
    for (int k=0; k<n; ++k) {
      defaults[k] = (k==n-2 || (n==6 && k==3)) ? 1e-37f : -INFINITY;
      defaults[n+k] = INFINITY;
    }
    box = ctx.from_host(bounds ? bounds : defaults, {2,n}, DType::F32);
    if (weights) w = ctx.from_host(weights, {batch,samples}, DType::F32);
    covariance = ctx.alloc({cov ? batch*n*n : 1}, DType::F32);
    if (objective) obj = ctx.alloc({batch}, DType::F32);
    args.insert(args.end(), {weights ? w.get() : dy.get(),box.get(),covariance.get(),
                             objective ? obj.get() : cost.get()});
  }
  Dispatcher disp(ctx);
  disp.dispatch_threadgroups(pipeline, args, batch, 1, 1, 32, 1, 1, dims,
                             peaks || bounds ? sizeof(dims) : 3*sizeof(uint32_t));
  disp.wait();
  if (objective) std::memcpy(objective,obj->contents(),batch*sizeof(float));
  if (cov) std::memcpy(cov,covariance->contents(),batch*n*n*sizeof(float));
  std::memcpy(params, p->contents(), batch*n*sizeof(float));
  std::memcpy(rss, cost->contents(), batch*sizeof(float));
  std::memcpy(status, flags->contents(), batch*sizeof(int32_t));
  std::memcpy(iterations, count->contents(), batch*sizeof(int32_t));
}
}  // namespace metalsci

#include "../last_error.h"
#include "kernels_arrays.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/core/tensor.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/emeans.h"
#include "metalsci/runtime/dispatcher.h"
#include <algorithm>
#include <stdexcept>

namespace {
using namespace metalsci;
struct Library {
  KernelLibrary lib{MetalContext::instance()};
  Library() { lib.add_source("arrays", kernels::arrays_msl); }
};

// One allocation per workspace tensor per epoch, including the partial batch.
struct MetalAssignment {
  int64_t k, d;
  Tensor samples, centers, labels;
  static Tensor allocate(int64_t rows, int64_t cols) {
    Shape shape({rows, cols});
    if (shape.numel() > UINT32_MAX)
      throw std::invalid_argument("cluster capacity");
    return Tensor(MetalContext::instance().alloc({shape.numel()}, DType::F32),
                  shape);
  }
  MetalAssignment(int64_t batch, int64_t clusters, int64_t width)
      : k(clusters), d(width), samples(allocate(batch, d)),
        centers(allocate(k, d)), labels(allocate(batch, 1)) {}

  void operator()(const double *x, const double *c, int64_t rows,
                  int64_t *output) {
    static Library module;
    std::copy_n(x, rows * d, static_cast<float *>(samples.buffer().contents()));
    std::copy_n(c, k * d, static_cast<float *>(centers.buffer().contents()));
    uint32_t dims[] = {uint32_t(d), uint32_t(k)};
    Dispatcher dispatch(MetalContext::instance());
    dispatch.dispatch_1d(
        module.lib.pipeline("nearest_center"),
        {&samples.buffer(), &centers.buffer(), &labels.buffer()}, rows, dims,
        sizeof(dims));
    dispatch.wait();
    std::copy_n(static_cast<float *>(labels.buffer().contents()), rows, output);
  }
};
} // namespace

int metal_emeans_epoch(const double *data, const int64_t *order, int64_t n,
                       int64_t d, int64_t k, int64_t batch, int64_t epoch,
                       int64_t epochs, double peak, double *centers,
                       double *sums, double *counts, int64_t *labels, int gpu,
                       double threshold, metal_revival_fn callback,
                       double scale, double *inertia) {
  metalsci::capi::clear_last_error();
  try {
    if (!inertia || k < 1 || k > n || batch < 1 || batch > n || d < 1 ||
        n > INT64_MAX / 8 / d || (gpu && k > (1 << 24)) ||
        !(threshold >= 0 && threshold < 1) || (threshold && !callback))
      return 2;
    Assignment assign;
    if (gpu)
      assign = MetalAssignment(batch, k, d);
    Revival revive;
    if (threshold)
      revive = [=](double *, double *count) {
        // Avoid entering Python unless a donor draw might be needed. A
        // conservative guard leaves the exact threshold comparison to NumPy
        // near the boundary.
        const auto bounds = std::minmax_element(count, count + k);
        if (*bounds.first <= threshold * *bounds.second && callback())
          throw std::runtime_error("revival failed");
      };
    emeans_epoch(data, order, n, d, k, batch, epoch, epochs, peak, centers,
                 sums, counts, labels, assign, revive);
    if (epoch == epochs - 1)
      *inertia = emeans_finalize(data, n, d, k, batch, scale, centers, sums,
                                 counts, labels, assign);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

#pragma once

#include "../../metal/scratch_pool.h"
#include "metalsci/runtime/dispatcher.h"
#include <cstdlib>

namespace metalsci::detail {

inline ScratchPool &fit_pool() {
  // Zero retention in a fresh benchmark process gives the allocation baseline.
  static ScratchPool pool(std::getenv("METALSCI_DISABLE_FIT_POOL") ? 0
                                                                   : 64u << 20);
  return pool;
}

// The two fitting kernels share grid, observations, initial values and row
// diagnostics. Multi-peak updates the initial values in place; curve_fit has
// separate parameter output and may take a two-coordinate grid.
struct FitWorkspace {
  ScratchPool::Lease lease{fit_pool(), 11}; // maximum bindings with all options
  MetalBuffer *grid, *data, *start, *flags, *count;

  FitWorkspace(const float *x, const float *y, const float *initial,
               int64_t batch, int64_t samples, int n, int coordinates = 1)
      : grid(lease.upload(x, {coordinates, samples})),
        data(lease.upload(y, {batch, samples})),
        start(lease.upload(initial, {batch, n})),
        flags(lease.alloc({batch}, DType::I32)),
        count(lease.alloc({batch}, DType::I32)) {}

  void dispatch(void *pipeline, const std::vector<MetalBuffer *> &args,
                const uint32_t *dims, size_t bytes) {
    Dispatcher disp(MetalContext::instance());
    lease.run([&] {
      disp.dispatch_threadgroups(pipeline, args, flags->num_elements(), 1, 1,
                                 32, 1, 1, dims, bytes);
      disp.wait();
    });
  }

  void diagnostics(int32_t *status, int32_t *iterations) const {
    std::memcpy(status, flags->contents(), flags->size_bytes());
    std::memcpy(iterations, count->contents(), count->size_bytes());
  }
};

} // namespace metalsci::detail

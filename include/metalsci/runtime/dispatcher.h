#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace metalsci {

class MetalContext;
class MetalBuffer;

// Encodes and submits compute passes to the GPU. Kept deliberately small: a 1-D
// dispatch that binds buffers in order, appends optional push-constant bytes at
// the next binding index, and launches one thread per element.
class Dispatcher {
public:
  explicit Dispatcher(MetalContext &ctx);
  ~Dispatcher();

  // Group subsequent dispatches into one serial command buffer until wait().
  void begin_batch();
  // The caller owns all workspace leases through completion. If encoding
  // throws, unwinding destroys this dispatcher without committing the batch.
  template <class Encode> void batch(Encode encode) {
    begin_batch();
    encode();
    wait();
  }
  // End compute encoding for an external encoder; caller must not commit.
  void *batch_command_buffer();

  static uint32_t execution_width(void *pipeline);

  // Bind `buffers` at indices 0..k-1; if push_constants != null, bind those
  // bytes at index k (via setBytes:). Launch `n_threads` threads (1-D grid).
  // Submits the command buffer but does not block; call wait() to synchronize.
  void dispatch_1d(void *pipeline_state,
                   const std::vector<MetalBuffer *> &buffers, int64_t n_threads,
                   const void *push_constants = nullptr,
                   size_t push_constants_bytes = 0);

  // Blocking dispatch with a zeroed uint32 status appended to the buffers.
  uint32_t status_1d(void *pipeline, std::vector<MetalBuffer *> buffers,
                     int64_t threads, const void *args, size_t bytes);

  // Launch a grid of `groups_{x,y,z}` threadgroups, each `tg_{x,y,z}` threads
  // (dispatchThreadgroups:). Used by tiled kernels that rely on a fixed,
  // uniform threadgroup shape for threadgroup memory + barriers; the kernel is
  // responsible for guarding global-index bounds. Same buffer/push-constant
  // binding convention as dispatch_1d.
  void dispatch_threadgroups(void *pipeline_state,
                             const std::vector<MetalBuffer *> &buffers,
                             int64_t groups_x, int64_t groups_y,
                             int64_t groups_z, int64_t tg_x, int64_t tg_y,
                             int64_t tg_z, const void *push_constants = nullptr,
                             size_t push_constants_bytes = 0);

  void commit(); // Submit a pending batch without a host wait.
  // Block until the most recently submitted command buffer completes.
  void wait();
  double
  gpu_seconds() const; // Last completed command buffer, zero if unavailable.

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Encode bounded, ordered chunks. Inspect shared state only after completion;
// a false completion callback cancels remaining chunks (e.g. converged CG).
template <class Encode, class Continue>
void run_chunks(MetalContext &ctx, int64_t count, int64_t limit, Encode encode,
                Continue proceed) {
  if (count < 0 || limit < 1)
    throw std::invalid_argument("invalid chunk bounds");
  for (int64_t begin = 0; begin < count;) {
    const auto end = begin + std::min(limit, count - begin);
    Dispatcher dispatch(ctx);
    dispatch.batch([&] { encode(dispatch, begin, end); });
    if (!proceed())
      break;
    begin = end;
  }
}
} // namespace metalsci

#import <Metal/Metal.h>

#include "completion.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include <stdexcept>

namespace metalsci {

struct Dispatcher::Impl {
  void dispatch(id<MTLComputePipelineState> pso,
                const std::vector<MetalBuffer *> &buffers,
                const void *constants, size_t bytes, MTLSize grid,
                MTLSize group, bool uniform);

  MetalContext *ctx = nullptr;
  id<MTLCommandBuffer> batch = nil;
  id<MTLComputeCommandEncoder> encoder = nil;
  id<MTLCommandBuffer> last; // most recently submitted, for wait()
};

Dispatcher::Dispatcher(MetalContext &ctx) : impl_(std::make_unique<Impl>()) {
  impl_->ctx = &ctx;
  impl_->last = nil;
}

uint32_t Dispatcher::status_1d(void *pipeline,
                               std::vector<MetalBuffer *> buffers,
                               int64_t threads, const void *args,
                               size_t bytes) {
  if (impl_->batch)
    throw std::logic_error("status dispatch requires a completion boundary");
  uint32_t zero = 0;
  auto status = impl_->ctx->from_host(&zero, {1}, DType::I32);
  buffers.push_back(status.get());
  dispatch_1d(pipeline, buffers, threads, args, bytes);
  wait();
  return *static_cast<uint32_t *>(status->contents());
}

Dispatcher::~Dispatcher() {
  // An exception during encoding must not submit a partial batch.
  if (impl_->encoder)
    [impl_->encoder endEncoding];
}

void Dispatcher::begin_batch() {
  if (impl_->batch)
    throw std::logic_error("nested batch");
  auto queue = (__bridge id<MTLCommandQueue>)impl_->ctx->queue_handle();
  impl_->batch = [queue commandBuffer];
  impl_->encoder = [impl_->batch computeCommandEncoder];
  if (!impl_->encoder)
    throw std::runtime_error("cannot create batch encoder");
}

void *Dispatcher::batch_command_buffer() {
  if (!impl_->batch)
    throw std::logic_error("no active batch");
  [impl_->encoder endEncoding];
  impl_->encoder = nil;
  return (__bridge void *)impl_->batch;
}

namespace {
void check_arguments(void *pipeline, const std::vector<MetalBuffer *> &buffers,
                     const void *constants, size_t bytes) {
  if (!pipeline || bytes > 4096 || (bytes && !constants) ||
      buffers.size() + (bytes != 0) > 31)
    throw std::invalid_argument("invalid Metal dispatch arguments");
  for (auto *buffer : buffers)
    if (!buffer || !buffer->mtl_handle())
      throw std::invalid_argument("missing Metal storage");
}
} // namespace

uint32_t Dispatcher::execution_width(void *pipeline) {
  if (!pipeline)
    throw std::invalid_argument("missing pipeline");
  return [(__bridge id<MTLComputePipelineState>)pipeline threadExecutionWidth];
}

void Dispatcher::Impl::dispatch(id<MTLComputePipelineState> pso,
                                const std::vector<MetalBuffer *> &buffers,
                                const void *constants, size_t bytes,
                                MTLSize grid, MTLSize group, bool uniform) {
  auto queue = (__bridge id<MTLCommandQueue>)ctx->queue_handle();
  id<MTLCommandBuffer> cmd = batch ?: [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = encoder ?: [cmd computeCommandEncoder];
  if (batch)
    encoder = enc;
  if (!enc || !pso)
    throw std::runtime_error(uniform ? "cannot encode grid"
                                     : "cannot encode Metal dispatch");
  [enc setComputePipelineState:pso];

  NSUInteger idx = 0;
  for (MetalBuffer *b : buffers) {
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b->mtl_handle();
    [enc setBuffer:mb offset:0 atIndex:idx++];
  }
  if (bytes) {
    [enc setBytes:constants length:bytes atIndex:idx];
  }

  if (uniform)
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
  else
    [enc dispatchThreads:grid threadsPerThreadgroup:group];
  if (batch)
    return;

  [enc endEncoding];
  [cmd commit];
  last = cmd;
}

void Dispatcher::dispatch_1d(void *pipeline_state,
                             const std::vector<MetalBuffer *> &buffers,
                             int64_t n_threads, const void *push_constants,
                             size_t push_constants_bytes) {
  if (n_threads < 0 || n_threads > UINT32_MAX)
    throw std::invalid_argument("invalid grid size");
  if (!n_threads)
    return;
  check_arguments(pipeline_state, buffers, push_constants,
                  push_constants_bytes);

  auto pso = (__bridge id<MTLComputePipelineState>)pipeline_state;
  // One thread per element. dispatchThreads: uses non-uniform threadgroups
  // (supported on Apple GPUs), so it never launches threads past n_threads.
  NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;
  if (static_cast<NSUInteger>(n_threads) < tg)
    tg = static_cast<NSUInteger>(n_threads);
  if (tg == 0)
    tg = 1;
  MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(n_threads), 1, 1);
  MTLSize threadgroup = MTLSizeMake(tg, 1, 1);
  impl_->dispatch(pso, buffers, push_constants, push_constants_bytes, grid,
                  threadgroup, false);
}

void Dispatcher::dispatch_threadgroups(
    void *pipeline_state, const std::vector<MetalBuffer *> &buffers,
    int64_t groups_x, int64_t groups_y, int64_t groups_z, int64_t tg_x,
    int64_t tg_y, int64_t tg_z, const void *push_constants,
    size_t push_constants_bytes) {
  for (auto dim : {groups_x, groups_y, groups_z})
    if (dim < 0 || dim > UINT32_MAX)
      throw std::invalid_argument("invalid grid size");
  if (!groups_x || !groups_y || !groups_z)
    return;
  check_arguments(pipeline_state, buffers, push_constants,
                  push_constants_bytes);

  id<MTLComputePipelineState> pso =
      (__bridge id<MTLComputePipelineState>)pipeline_state;
  const int64_t limit = pso.maxTotalThreadsPerThreadgroup;
  if (tg_x < 1 || tg_y < 1 || tg_z < 1 || tg_x > limit / tg_y / tg_z)
    throw std::invalid_argument("invalid threadgroup size");

  MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(groups_x),
                             static_cast<NSUInteger>(groups_y),
                             static_cast<NSUInteger>(groups_z));
  MTLSize threadgroup =
      MTLSizeMake(static_cast<NSUInteger>(tg_x), static_cast<NSUInteger>(tg_y),
                  static_cast<NSUInteger>(tg_z));
  impl_->dispatch(pso, buffers, push_constants, push_constants_bytes, grid,
                  threadgroup, true);
}

void Dispatcher::commit() {
  if (impl_->batch) {
    [impl_->encoder endEncoding];
    impl_->encoder = nil;
    impl_->last = impl_->batch;
    impl_->batch = nil;
    [impl_->last commit];
  }
}

double Dispatcher::gpu_seconds() const {
  auto cmd = impl_->last;
  if (!cmd || cmd.status != MTLCommandBufferStatusCompleted ||
      cmd.GPUStartTime <= 0)
    return 0;
  return std::max(0.0, cmd.GPUEndTime - cmd.GPUStartTime);
}

void Dispatcher::wait() {
  commit();
  if (!impl_->last)
    return;
  wait_and_check(impl_->last);
}

} // namespace metalsci

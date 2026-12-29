#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metalsci/core/validation.h"
#include "metalsci/runtime/dispatcher.h"
#include "mps_submit.h"
#include <stdexcept>

#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"

#include "../../runtime/completion.h"

namespace metalsci {

void encode_product(Dispatcher &d, MetalBuffer &a, MetalBuffer &b,
                    MetalBuffer &out, int64_t m, int64_t k, int64_t n, bool ta,
                    bool tb, int64_t batch) {
  auto cmd = (__bridge id<MTLCommandBuffer>)d.batch_command_buffer();
  encode_mps_matmul(cmd, a, b, out, m, k, n, ta, tb, batch);
}

void mps_matmul_into(MetalContext &ctx, MetalBuffer &a, MetalBuffer &b,
                     MetalBuffer &out, int64_t M, int64_t K, int64_t N) {
  id<MTLCommandBuffer> cmd = submit_mps_matmul(ctx, a, b, out, M, K, N);
  wait_and_check(cmd);
}

id<MTLCommandBuffer> submit_mps_matmul(MetalContext &ctx, MetalBuffer &a,
                                       MetalBuffer &b, MetalBuffer &out,
                                       int64_t M, int64_t K, int64_t N) {
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.queue_handle();
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  encode_mps_matmul(cmd, a, b, out, M, K, N);
  [cmd commit];
  return cmd;
}

void mps_bmm_into(MetalContext &ctx, MetalBuffer &a, MetalBuffer &b,
                  MetalBuffer &out, int64_t batch, int64_t m, int64_t k,
                  int64_t n) {
  @autoreleasepool {
    auto queue = (__bridge id<MTLCommandQueue>)ctx.queue_handle();
    auto cmd = [queue commandBuffer];
    encode_mps_matmul(cmd, a, b, out, m, k, n, false, false, batch);
    [cmd commit];
    wait_and_check(cmd);
  }
}

void encode_mps_matmul(id<MTLCommandBuffer> cmd, MetalBuffer &a, MetalBuffer &b,
                       MetalBuffer &out, int64_t M, int64_t K, int64_t N,
                       bool ta, bool tb, int64_t batch) {
  require_product(a, b, out, M, K, N);
  if (batch != 1) {
    if (batch <= 0)
      throw std::invalid_argument("invalid batch size");
    require_f32(a, checked_extent(batch, M * K));
    require_f32(b, checked_extent(batch, K * N));
    require_f32(out, checked_extent(batch, M * N));
  }
  if (!cmd)
    throw std::runtime_error("MPS command buffer unavailable");
  id<MTLDevice> dev = cmd.device;
  id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.mtl_handle();
  id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b.mtl_handle();
  id<MTLBuffer> cb = (__bridge id<MTLBuffer>)out.mtl_handle();

  auto matrix = [batch](NSUInteger rows, NSUInteger cols) {
    if (batch == 1)
      return [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                   columns:cols
                                                  rowBytes:cols * sizeof(float)
                                                  dataType:MPSDataTypeFloat32];
    return [MPSMatrixDescriptor
        matrixDescriptorWithRows:rows
                         columns:cols
                        matrices:batch
                        rowBytes:cols * sizeof(float)
                     matrixBytes:rows * cols * sizeof(float)
                        dataType:MPSDataTypeFloat32];
  };
  auto ad = matrix(ta ? K : M, ta ? M : K);
  auto bd = matrix(tb ? N : K, tb ? K : N);
  auto cd = matrix(M, N);

  MPSMatrix *am = [[MPSMatrix alloc] initWithBuffer:ab descriptor:ad];
  MPSMatrix *bm = [[MPSMatrix alloc] initWithBuffer:bb descriptor:bd];
  MPSMatrix *cm = [[MPSMatrix alloc] initWithBuffer:cb descriptor:cd];

  MPSMatrixMultiplication *mm =
      [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                        transposeLeft:ta
                                       transposeRight:tb
                                           resultRows:M
                                        resultColumns:N
                                      interiorColumns:K
                                                alpha:1.0
                                                 beta:0.0];

  // The ordinary (retaining) command buffer keeps all encoded MTLBuffers alive
  // through completion even if both the caller and the job release them early.
  if (!mm || !am || !bm || !cm)
    throw std::runtime_error("MPS setup failed");
  if (batch != 1)
    mm.batchSize = batch;
  [mm encodeToCommandBuffer:cmd leftMatrix:am rightMatrix:bm resultMatrix:cm];
}

} // namespace metalsci

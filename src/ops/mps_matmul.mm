#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "mps_submit.h"
#include <stdexcept>

#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"

namespace metalsci {

void mps_matmul_into(MetalContext& ctx, MetalBuffer& a, MetalBuffer& b, MetalBuffer& out,
                     int64_t M, int64_t K, int64_t N) {
  id<MTLCommandBuffer> cmd = submit_mps_matmul(ctx, a, b, out, M, K, N);
  [cmd waitUntilCompleted];
}

id<MTLCommandBuffer> submit_mps_matmul(MetalContext& ctx, MetalBuffer& a, MetalBuffer& b,
                                        MetalBuffer& out, int64_t M, int64_t K, int64_t N) {
  id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx.device_handle();
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.queue_handle();
  id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.mtl_handle();
  id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b.mtl_handle();
  id<MTLBuffer> cb = (__bridge id<MTLBuffer>)out.mtl_handle();

  const NSUInteger fsz = sizeof(float);
  MPSMatrixDescriptor* ad =
      [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * fsz
                                           dataType:MPSDataTypeFloat32];
  MPSMatrixDescriptor* bd =
      [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:N * fsz
                                           dataType:MPSDataTypeFloat32];
  MPSMatrixDescriptor* cd =
      [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * fsz
                                           dataType:MPSDataTypeFloat32];

  MPSMatrix* am = [[MPSMatrix alloc] initWithBuffer:ab descriptor:ad];
  MPSMatrix* bm = [[MPSMatrix alloc] initWithBuffer:bb descriptor:bd];
  MPSMatrix* cm = [[MPSMatrix alloc] initWithBuffer:cb descriptor:cd];

  MPSMatrixMultiplication* mm =
      [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                        transposeLeft:NO
                                       transposeRight:NO
                                           resultRows:M
                                        resultColumns:N
                                       interiorColumns:K
                                                alpha:1.0
                                                 beta:0.0];

  // The ordinary (retaining) command buffer keeps all encoded MTLBuffers alive
  // through completion even if both the caller and the job release them early.
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  if (!cmd || !mm || !am || !bm || !cm) throw std::runtime_error("MPS setup failed");
  [mm encodeToCommandBuffer:cmd leftMatrix:am rightMatrix:bm resultMatrix:cm];
  [cmd commit];
  return cmd;
}

}  // namespace metalsci

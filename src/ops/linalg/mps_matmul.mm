#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "mps_submit.h"
#include "metalsci/core/validation.h"
#include <stdexcept>

#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"

#include "../../runtime/completion.h"

namespace metalsci {

void mps_matmul_into(MetalContext& ctx, MetalBuffer& a, MetalBuffer& b, MetalBuffer& out,
                     int64_t M, int64_t K, int64_t N) {
  id<MTLCommandBuffer> cmd = submit_mps_matmul(ctx, a, b, out, M, K, N);
  wait_and_check(cmd);
}

id<MTLCommandBuffer> submit_mps_matmul(MetalContext& ctx, MetalBuffer& a, MetalBuffer& b,
                                        MetalBuffer& out, int64_t M, int64_t K, int64_t N) {
  id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)ctx.queue_handle();
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  encode_mps_matmul(cmd, a, b, out, M, K, N);
  [cmd commit];
  return cmd;
}

void encode_mps_matmul(id<MTLCommandBuffer> cmd, MetalBuffer& a, MetalBuffer& b,
                       MetalBuffer& out, int64_t M, int64_t K, int64_t N, bool ta, bool tb) {
  require_product(a,b,out,M,K,N);
  if (!cmd) throw std::runtime_error("MPS command buffer unavailable");
  id<MTLDevice> dev = cmd.device;
  id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a.mtl_handle();
  id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b.mtl_handle();
  id<MTLBuffer> cb = (__bridge id<MTLBuffer>)out.mtl_handle();

  const NSUInteger fsz = sizeof(float);
  MPSMatrixDescriptor* ad =
      [MPSMatrixDescriptor matrixDescriptorWithRows:(ta ? K : M) columns:(ta ? M : K) rowBytes:(ta ? M : K) * fsz
                                           dataType:MPSDataTypeFloat32];
  MPSMatrixDescriptor* bd =
      [MPSMatrixDescriptor matrixDescriptorWithRows:(tb ? N : K) columns:(tb ? K : N) rowBytes:(tb ? K : N) * fsz
                                           dataType:MPSDataTypeFloat32];
  MPSMatrixDescriptor* cd =
      [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * fsz
                                           dataType:MPSDataTypeFloat32];

  MPSMatrix* am = [[MPSMatrix alloc] initWithBuffer:ab descriptor:ad];
  MPSMatrix* bm = [[MPSMatrix alloc] initWithBuffer:bb descriptor:bd];
  MPSMatrix* cm = [[MPSMatrix alloc] initWithBuffer:cb descriptor:cd];

  MPSMatrixMultiplication* mm =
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
  if (!cmd || !mm || !am || !bm || !cm) throw std::runtime_error("MPS setup failed");
  [mm encodeToCommandBuffer:cmd leftMatrix:am rightMatrix:bm resultMatrix:cm];
}

}  // namespace metalsci

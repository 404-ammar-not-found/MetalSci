#pragma once
#include "metalsci/ops/mps_matmul.h"
#import <Metal/Metal.h>

namespace metalsci {
void encode_mps_matmul(id<MTLCommandBuffer> cmd, MetalBuffer &a, MetalBuffer &b,
                       MetalBuffer &out, int64_t M, int64_t K, int64_t N,
                       bool ta = false, bool tb = false, int64_t batch = 1);
// Private ObjC++ primitive shared by blocking and asynchronous callers.
// Returns a committed command buffer with retained resource references.
id<MTLCommandBuffer> submit_mps_matmul(MetalContext &ctx, MetalBuffer &a,
                                       MetalBuffer &b, MetalBuffer &out,
                                       int64_t M, int64_t K, int64_t N);
} // namespace metalsci

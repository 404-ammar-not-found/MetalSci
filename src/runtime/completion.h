#pragma once
#import <Metal/Metal.h>
#include <stdexcept>

namespace metalsci {
inline void wait_and_check(id<MTLCommandBuffer> cmd) {
  [cmd waitUntilCompleted];
  if (!cmd || cmd.status != MTLCommandBufferStatusCompleted)
    throw std::runtime_error(cmd.error.localizedDescription.UTF8String
                                 ?: "Metal dispatch failed");
}
} // namespace metalsci

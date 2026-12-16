#pragma once

#include "metalsci/metal/metal_buffer.h"
#include <memory>

namespace metalsci {
// All resident C entry points share the same opaque handle representation.
using BufferHandle = std::shared_ptr<MetalBuffer>;
}  // namespace metalsci

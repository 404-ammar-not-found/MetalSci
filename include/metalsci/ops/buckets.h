#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <memory>
namespace metalsci {
class Dispatcher;
// Scratch for stable tiled counting sort. Keep alive through completion.
struct Buckets {
  uint32_t capacity, groups, tile;
  std::shared_ptr<MetalBuffer> rows, offsets;
  Buckets(uint32_t n, uint32_t k);
  uint32_t encode(Dispatcher &, MetalBuffer &labels, MetalBuffer *order,
                  uint32_t start, uint32_t count, bool integer_ids);
};
void grouped_sum(MetalBuffer &labels, MetalBuffer *values, MetalBuffer &output);
} // namespace metalsci

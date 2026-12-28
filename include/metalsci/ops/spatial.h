#pragma once
#include "metalsci/metal/metal_buffer.h"

namespace metalsci {
struct Spatial {
  int metric, rows, count, width, k;
};
void train_ivf(int n, int width, int lists, int steps, MetalBuffer& x, MetalBuffer& centers,
               MetalBuffer& starts, MetalBuffer& order);
void ivf(Spatial shape, int lists, int probes, MetalBuffer& queries, MetalBuffer& database,
         MetalBuffer& offsets, MetalBuffer& order, MetalBuffer& selected,
         MetalBuffer& values, MetalBuffer& indices);
void spatial(Spatial shape, MetalBuffer& queries, MetalBuffer* database,
             MetalBuffer& values, MetalBuffer* indices);
}

#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <memory>

namespace metalsci {
struct Spatial {
  int metric, rows, count, width, k;
};
struct SearchTiming {
  double gpu, norms, product, selection, merge;
};
class SearchPlan;
std::shared_ptr<SearchPlan> prepare_search(Spatial p,
                                           std::shared_ptr<MetalBuffer> db,
                                           std::shared_ptr<MetalBuffer> norms);
void run_search(SearchPlan &, MetalBuffer &queries, MetalBuffer &scores,
                MetalBuffer &ids, SearchTiming *timing, bool split);
void train_ivf(int n, int width, int lists, int steps, MetalBuffer &x,
               MetalBuffer &centers, MetalBuffer &starts, MetalBuffer &order);
void ivf(Spatial shape, int lists, int probes, MetalBuffer &queries,
         MetalBuffer &database, MetalBuffer &offsets, MetalBuffer &order,
         MetalBuffer &selected, MetalBuffer &values, MetalBuffer &indices);
void spatial(Spatial shape, MetalBuffer &queries, MetalBuffer *database,
             MetalBuffer &values, MetalBuffer *indices,
             MetalBuffer *norms = nullptr);
} // namespace metalsci

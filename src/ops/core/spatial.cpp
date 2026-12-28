#include "metalsci/ops/spatial.h"
#include "metalsci/ops/buckets.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include "kernels_spatial.h"
#include <algorithm>
#include <stdexcept>

namespace metalsci {
static bool fits(MetalBuffer& b, int64_t n, DType type) {
  return n <= UINT32_MAX && b.num_elements() == n && b.dtype() == type;
}

static KernelLibrary& spatial_library() {
  static KernelLibrary lib(MetalContext::instance());
  static const bool ready = (lib.add_source("spatial", kernels::spatial_msl), true);
  (void)ready;
  return lib;
}

// Bound intermediate winners to 8 MiB across all query rows.
static int tile_count(int tiles, int64_t size) {
  return std::min<int64_t>(tiles, std::max<int64_t>(1, (1 << 20) / size));
}

template<class Select>
static void select_tiles(Spatial p, int tiles, MetalBuffer& out, MetalBuffer& ids, Select select) {
  const int64_t size = int64_t(p.rows) * p.k;
  tiles = tile_count(tiles, size);
  auto values = tiles > 1 ? workspace().acquire(size * tiles) : nullptr;
  auto indices = tiles > 1 ? workspace().acquire(size * tiles, DType::I32) : nullptr;
  Dispatcher d(MetalContext::instance());
  d.batch([&] {
    select(d, tiles, values ? values.get() : &out, indices ? indices.get() : &ids);
    if (tiles > 1) {
      p.count = tiles;
      d.dispatch_threadgroups(spatial_library().pipeline("merge_rows_k"),
          {values.get(), indices.get(), &out, &ids}, p.rows, 1, 1, 32, 1, 1, &p, sizeof(p));
    }
  });
}

void train_ivf(int n, int width, int lists, int steps, MetalBuffer& x, MetalBuffer& centers,
               MetalBuffer& starts, MetalBuffer& order) {
  if (lists < 1 || lists > n || n > (1<<24) || steps < 1 || &x == &centers || &starts == &order ||
      !fits(x,int64_t(n)*width,DType::F32) || !fits(centers,int64_t(lists)*width,DType::F32) ||
      !fits(starts,lists+1,DType::I32) || !fits(order,n,DType::I32))
    throw std::invalid_argument("invalid IVF training buffers");
  auto& ctx = MetalContext::instance();
  auto& lib = spatial_library();
  auto assign = lib.pipeline("assign_list");
  if (Dispatcher::execution_width(assign) != 32) throw std::runtime_error("expected 32 SIMD lanes");
  Buckets buckets(n,lists);
  auto labels = workspace().acquire(n,DType::I32);
  uint32_t zero = 0;
  auto bad = ctx.from_host(&zero,{1},DType::I32);
  int args[] = {n,width,lists,0};
  Dispatcher d(ctx);
  d.batch([&] {
    for (int step=0;; ++step) {
      d.dispatch_threadgroups(assign,{&x,&centers,labels.get(),bad.get()},n,1,1,32,1,1,args,sizeof(args));
      args[3] = buckets.encode(d,*labels,nullptr,0,n,true);
      if (step==steps) break;
      d.dispatch_1d(lib.pipeline("update_centers"),{&x,buckets.rows.get(),buckets.offsets.get(),&centers},
                    centers.num_elements(),args,sizeof(args));
    }
    d.dispatch_1d(lib.pipeline("list_sizes"),{buckets.offsets.get(),&starts},lists,args,sizeof(args));
    d.dispatch_1d(lib.pipeline("list_prefix"),{&starts},1,args,sizeof(args));
    d.dispatch_threadgroups(lib.pipeline("list_order"),{buckets.rows.get(),buckets.offsets.get(),&starts,&order},
                            lists,1,1,32,1,1,args,sizeof(args));
  });
  if (*static_cast<uint32_t*>(bad->contents())) throw std::domain_error("nonfinite IVF score");
}

void ivf(Spatial p, int lists, int probes, MetalBuffer& q, MetalBuffer& db,
         MetalBuffer& offsets, MetalBuffer& order, MetalBuffer& selected,
         MetalBuffer& out, MetalBuffer& ids) {
  if (p.metric != 1 || p.rows < 1 || p.count < 1 || p.width < 1 || lists < 1 ||
      probes < 1 || probes > std::min(32, lists) || p.k < 1 || p.k > std::min(32, p.count) ||
      !fits(q, int64_t(p.rows)*p.width, DType::F32) || !fits(db, int64_t(p.count)*p.width, DType::F32) ||
      !fits(offsets, int64_t(lists)+1, DType::I32) || !fits(order, p.count, DType::I32) ||
      !fits(selected, int64_t(p.rows)*probes, DType::I32) || !fits(out, int64_t(p.rows)*p.k, DType::F32) ||
      !fits(ids, int64_t(p.rows)*p.k, DType::I32) || &out == &q || &out == &db ||
      &ids == &offsets || &ids == &order || &ids == &selected)
    throw std::invalid_argument("invalid IVF buffers");
  auto& ctx = MetalContext::instance();
  auto scan = spatial_library().pipeline("ivf_search");
  if (Dispatcher::execution_width(scan) != 32) throw std::runtime_error("expected 32 SIMD lanes");
  uint32_t zero = 0;
  auto bad = ctx.from_host(&zero, {1}, DType::I32);
  struct { Spatial shape; int lists, probes; } args{p, lists, probes};
  select_tiles(p, probes, out, ids, [&](Dispatcher& d, int tiles, MetalBuffer* scores, MetalBuffer* indices) {
    d.dispatch_threadgroups(scan, {&q,&db,&offsets,&order,&selected,scores,indices,bad.get()},
                            tiles,p.rows,1,32,1,1,&args,sizeof(args));
  });
  if (*static_cast<uint32_t*>(bad->contents())) throw std::domain_error("invalid IVF candidate");
}

void spatial(Spatial p, MetalBuffer& q, MetalBuffer* db, MetalBuffer& out, MetalBuffer* ids) {
  int64_t size = int64_t(p.rows) * (p.k ? p.k : p.count);
  if (p.rows < 1 || p.count < 1 || p.width < 1 || p.metric < 0 || p.metric > 5 ||
      p.k < 0 || p.k > std::min(32, p.count) || bool(ids) != (p.k != 0) ||
      bool(db) != (p.metric < 4) || (!db && (!ids || p.width != 1)) ||
      &out == &q || &out == db || !fits(out, size, DType::F32) ||
      !fits(q, int64_t(p.rows) * (db ? p.width : p.count), DType::F32) ||
      (db && !fits(*db, int64_t(p.count) * p.width, DType::F32)) ||
      (ids && !fits(*ids, size, DType::I32)))
    throw std::invalid_argument("invalid spatial buffers");

  auto& ctx = MetalContext::instance();
  auto& lib = spatial_library();
  uint32_t zero = 0;
  auto bad = ctx.from_host(&zero, {1}, DType::I32);
  if (!ids) {
    Dispatcher d(ctx);
    d.dispatch_1d(lib.pipeline("pair_scores"), {&q, db, &out, bad.get()}, size, &p, sizeof(p));
    d.wait();
  } else {
    int blocks = 1 + (p.count-1)/256;
    bool tiled = p.metric < 2 && p.width%4 == 0 && p.rows >= 4 && p.count >= 128 && tile_count(blocks,size) == blocks;
    auto select = lib.pipeline(tiled ? "l2_tile" : "select_rows_k");
    if (Dispatcher::execution_width(select) != 32) throw std::runtime_error("expected 32 SIMD lanes");
    select_tiles(p, blocks, out, *ids,
        [&](Dispatcher& d, int tiles, MetalBuffer* scores, MetalBuffer* indices) {
      d.dispatch_threadgroups(select, {&q, db ? db : &q, scores, indices, bad.get()},
                              tiles, tiled ? 1+(p.rows-1)/4 : p.rows, 1, 32, 1, 1, &p, sizeof(p));
    });
  }
  if (*static_cast<uint32_t*>(bad->contents()))
    throw std::domain_error("nonfinite spatial score");
}
}

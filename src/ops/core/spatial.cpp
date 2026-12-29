#include "metalsci/ops/spatial.h"
#include "kernels_spatial.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/buckets.h"
#include "metalsci/ops/mps_matmul.h"
#include "metalsci/runtime/dispatcher.h"
#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace metalsci {
static bool fits(MetalBuffer &b, int64_t n, DType type) {
  return n <= UINT32_MAX && b.num_elements() == n && b.dtype() == type;
}

static KernelLibrary &spatial_library() {
  static KernelLibrary lib(MetalContext::instance(), "spatial",
                           kernels::spatial_msl);
  return lib;
}

// Bound intermediate winners to 8 MiB across all query rows.
static int tile_count(int tiles, int64_t size) {
  return std::min<int64_t>(tiles, std::max<int64_t>(1, (1 << 20) / size));
}

struct Tiles {
  int count;
  std::shared_ptr<MetalBuffer> scores, ids;
  void *merge = nullptr;

  Tiles(Spatial p, int blocks) {
    int64_t size = int64_t(p.rows) * p.k;
    count = tile_count(blocks, size);
    if (count == 1)
      return;
    scores = workspace().acquire(size * count);
    ids = workspace().acquire(size * count, DType::I32);
    merge = spatial_library().pipeline("merge_rows_k");
  }

  void finish(Dispatcher &d, Spatial p, MetalBuffer &out,
              MetalBuffer &indices) const {
    p.count = count;
    d.dispatch_threadgroups(merge, {scores.get(), ids.get(), &out, &indices},
                            p.rows, 1, 1, 32, 1, 1, &p, sizeof(p));
  }
};

void train_ivf(int n, int width, int lists, int steps, MetalBuffer &x,
               MetalBuffer &centers, MetalBuffer &starts, MetalBuffer &order) {
  if (lists < 1 || lists > n || n > (1 << 24) || steps < 1 || &x == &centers ||
      &starts == &order || !fits(x, int64_t(n) * width, DType::F32) ||
      !fits(centers, int64_t(lists) * width, DType::F32) ||
      !fits(starts, lists + 1, DType::I32) || !fits(order, n, DType::I32))
    throw std::invalid_argument("invalid IVF training buffers");
  auto &ctx = MetalContext::instance();
  auto &lib = spatial_library();
  auto assign = lib.pipeline("assign_list");
  if (Dispatcher::execution_width(assign) != 32)
    throw std::runtime_error("expected 32 SIMD lanes");
  Buckets buckets(n, lists);
  auto labels = workspace().acquire(n, DType::I32);
  uint32_t zero = 0;
  auto bad = ctx.from_host(&zero, {1}, DType::I32);
  int args[] = {n, width, lists, 0};
  Dispatcher d(ctx);
  d.batch([&] {
    for (int step = 0;; ++step) {
      d.dispatch_threadgroups(assign, {&x, &centers, labels.get(), bad.get()},
                              n, 1, 1, 32, 1, 1, args, sizeof(args));
      args[3] = buckets.encode(d, *labels, nullptr, 0, n, true);
      if (step == steps)
        break;
      d.dispatch_1d(lib.pipeline("update_centers"),
                    {&x, buckets.rows.get(), buckets.offsets.get(), &centers},
                    centers.num_elements(), args, sizeof(args));
    }
    d.dispatch_1d(lib.pipeline("list_sizes"), {buckets.offsets.get(), &starts},
                  lists, args, sizeof(args));
    d.dispatch_1d(lib.pipeline("list_prefix"), {&starts}, 1, args,
                  sizeof(args));
    d.dispatch_threadgroups(
        lib.pipeline("list_order"),
        {buckets.rows.get(), buckets.offsets.get(), &starts, &order}, lists, 1,
        1, 32, 1, 1, args, sizeof(args));
  });
  if (*static_cast<uint32_t *>(bad->contents()))
    throw std::domain_error("nonfinite IVF score");
}

void ivf(Spatial p, int lists, int probes, MetalBuffer &q, MetalBuffer &db,
         MetalBuffer &offsets, MetalBuffer &order, MetalBuffer &selected,
         MetalBuffer &out, MetalBuffer &ids) {
  if (p.metric != 1 || p.rows < 1 || p.count < 1 || p.width < 1 || lists < 1 ||
      probes < 1 || probes > std::min(32, lists) || p.k < 1 ||
      p.k > std::min(32, p.count) ||
      !fits(q, int64_t(p.rows) * p.width, DType::F32) ||
      !fits(db, int64_t(p.count) * p.width, DType::F32) ||
      !fits(offsets, int64_t(lists) + 1, DType::I32) ||
      !fits(order, p.count, DType::I32) ||
      !fits(selected, int64_t(p.rows) * probes, DType::I32) ||
      !fits(out, int64_t(p.rows) * p.k, DType::F32) ||
      !fits(ids, int64_t(p.rows) * p.k, DType::I32) || &out == &q ||
      &out == &db || &ids == &offsets || &ids == &order || &ids == &selected)
    throw std::invalid_argument("invalid IVF buffers");
  auto &ctx = MetalContext::instance();
  auto scan = spatial_library().pipeline("ivf_search");
  if (Dispatcher::execution_width(scan) != 32)
    throw std::runtime_error("expected 32 SIMD lanes");
  uint32_t zero = 0;
  auto bad = ctx.from_host(&zero, {1}, DType::I32);
  struct {
    Spatial shape;
    int lists, probes;
  } args{p, lists, probes};
  Tiles tiles(p, probes);
  Dispatcher d(ctx);
  d.batch([&] {
    auto scores = tiles.scores ? tiles.scores.get() : &out;
    auto indices = tiles.ids ? tiles.ids.get() : &ids;
    d.dispatch_threadgroups(
        scan,
        {&q, &db, &offsets, &order, &selected, scores, indices, bad.get()},
        tiles.count, p.rows, 1, 32, 1, 1, &args, sizeof(args));
    if (tiles.merge)
      tiles.finish(d, p, out, ids);
  });
  if (*static_cast<uint32_t *>(bad->contents()))
    throw std::domain_error("invalid IVF candidate");
}

struct Selection {
  Tiles tiles;
  std::shared_ptr<MetalBuffer> bad, dots, query;
  void *select;
  void *norm_kernel = nullptr;
  int groups;

  static int blocks(Spatial p) { return 1 + (p.count - 1) / 256; }

  Selection(Spatial p, bool norms) : tiles(p, blocks(p)), groups(p.rows) {
    auto &lib = spatial_library();
    bool full = tiles.count == blocks(p);
    int64_t pairs = int64_t(p.rows) * p.count;
    const char *kernel = "select_rows_k";
    if (full && p.metric < 2 && p.rows == 1)
      kernel = "l2_single";
    if (full && p.metric < 2 && p.width % 4 == 0 && p.rows >= 4 &&
        p.count >= 128) {
      if (norms && p.rows >= 32 && p.k <= 16 && p.width <= 2048 &&
          pairs <= (1 << 23)) {
        kernel = "l2_screen";
        dots = workspace().acquire(pairs);
        query = workspace().acquire(p.rows);
        norm_kernel = lib.pipeline("query_norms");
      } else {
        kernel = "l2_tile";
        groups = 1 + (p.rows - 1) / 4;
      }
    }
    select = lib.pipeline(kernel);
    if (Dispatcher::execution_width(select) != 32)
      throw std::runtime_error("expected 32 SIMD lanes");
    bad = workspace().acquire(1, DType::I32);
  }

  void run(Spatial p, MetalBuffer &q, MetalBuffer *db, MetalBuffer *norms,
           MetalBuffer &out, MetalBuffer &ids, SearchTiming *timing = nullptr,
           bool split = false) {
    auto status = static_cast<uint32_t *>(bad->contents());
    *status = 0;
    auto scores = tiles.scores ? tiles.scores.get() : &out;
    auto indices = tiles.ids ? tiles.ids.get() : &ids;
    Dispatcher d(MetalContext::instance());
    SearchTiming t{};
    auto stage = [&](double &seconds, auto encode) {
      if (!split)
        return encode();
      d.batch(encode);
      seconds = d.gpu_seconds();
      t.gpu += seconds;
    };
    if (!split)
      d.begin_batch();
    if (dots) {
      stage(t.norms, [&] {
        d.dispatch_threadgroups(norm_kernel, {&q, query.get()}, p.rows, 1, 1,
                                32, 1, 1, &p, sizeof(p));
      });
      stage(t.product, [&] {
        encode_product(d, q, *db, *dots, p.rows, p.width, p.count, false, true);
      });
    }
    stage(t.selection, [&] {
      if (dots) {
        d.dispatch_threadgroups(select,
                                {&q, db, norms, query.get(), dots.get(), scores,
                                 indices, bad.get()},
                                tiles.count, groups, 1, 32, 1, 1, &p,
                                sizeof(p));
      } else {
        d.dispatch_threadgroups(
            select, {&q, db ? db : &q, scores, indices, bad.get()}, tiles.count,
            groups, 1, 32, 1, 1, &p, sizeof(p));
      }
    });
    if (tiles.merge)
      stage(t.merge, [&] { tiles.finish(d, p, out, ids); });
    if (!split) {
      d.wait();
      if (timing)
        t.gpu = d.gpu_seconds();
    }
    if (*status)
      throw std::domain_error("nonfinite spatial score");
    if (timing)
      *timing = t;
  }
};

class SearchPlan {
public:
  Spatial shape;
  std::shared_ptr<MetalBuffer> db, norms;
  Selection selection;
  std::mutex lock;

  SearchPlan(Spatial p, std::shared_ptr<MetalBuffer> data,
             std::shared_ptr<MetalBuffer> n)
      : shape(p), db(std::move(data)), norms(std::move(n)),
        selection(p, bool(norms)) {}
};

std::shared_ptr<SearchPlan> prepare_search(Spatial p,
                                           std::shared_ptr<MetalBuffer> db,
                                           std::shared_ptr<MetalBuffer> norms) {
  if (p.metric < 0 || p.metric > 3 || p.rows < 1 || p.width < 1 || p.k < 1 ||
      p.k > std::min(32, p.count) || int64_t(p.rows) * p.width > UINT32_MAX ||
      int64_t(p.rows) * p.k > UINT32_MAX || !db ||
      !fits(*db, int64_t(p.count) * p.width, DType::F32) ||
      (norms && (p.metric > 1 || !fits(*norms, p.count, DType::F32))))
    throw std::invalid_argument("invalid search dimensions");
  return std::make_shared<SearchPlan>(p, std::move(db), std::move(norms));
}

void run_search(SearchPlan &plan, MetalBuffer &q, MetalBuffer &out,
                MetalBuffer &ids, SearchTiming *timing, bool split) {
  auto p = plan.shape;
  int64_t size = int64_t(p.rows) * p.k;
  if (&out == &q || &out == plan.db.get() || &out == plan.norms.get() ||
      !fits(q, int64_t(p.rows) * p.width, DType::F32) ||
      !fits(out, size, DType::F32) || !fits(ids, size, DType::I32))
    throw std::invalid_argument("invalid search buffers");
  std::lock_guard<std::mutex> guard(plan.lock);
  plan.selection.run(p, q, plan.db.get(), plan.norms.get(), out, ids, timing,
                     split);
}

void spatial(Spatial p, MetalBuffer &q, MetalBuffer *db, MetalBuffer &out,
             MetalBuffer *ids, MetalBuffer *norms) {
  int64_t size = int64_t(p.rows) * (p.k ? p.k : p.count);
  if (p.rows < 1 || p.count < 1 || p.width < 1 || p.metric < 0 ||
      p.metric > 5 || p.k < 0 || p.k > std::min(32, p.count) ||
      bool(ids) != (p.k != 0) || bool(db) != (p.metric < 4) ||
      (!db && (!ids || p.width != 1)) || &out == &q || &out == db ||
      !fits(out, size, DType::F32) ||
      !fits(q, int64_t(p.rows) * (db ? p.width : p.count), DType::F32) ||
      (db && !fits(*db, int64_t(p.count) * p.width, DType::F32)) ||
      (norms && (!ids || p.metric > 1 || norms == &out ||
                 !fits(*norms, p.count, DType::F32))) ||
      (ids && !fits(*ids, size, DType::I32)))
    throw std::invalid_argument("invalid spatial buffers");

  if (ids) {
    Selection(p, bool(norms)).run(p, q, db, norms, out, *ids);
    return;
  }
  Dispatcher d(MetalContext::instance());
  if (d.status_1d(spatial_library().pipeline("pair_scores"), {&q, db, &out},
                  size, &p, sizeof(p)))
    throw std::domain_error("nonfinite spatial score");
}
} // namespace metalsci

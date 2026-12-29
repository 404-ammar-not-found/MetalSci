#include "../last_error.h"
#include "kernels_learning.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/mps_matmul.h"
#include "metalsci/runtime/dispatcher.h"
#include "plan_adapter.h"
#include <cmath>
#include <cstring>

using namespace metalsci;
namespace {
void *pipeline(const char *name, bool simd = false) {
  static KernelLibrary lib(MetalContext::instance(), "learning",
                           kernels::learning_msl);
  auto fn = lib.pipeline(name);
  if (simd && Dispatcher::execution_width(fn) != 32)
    throw std::runtime_error("expected 32 SIMD lanes");
  return fn;
}

bool fits(const BufferHandle &b, int64_t count, DType type = DType::F32) {
  return b && b->dtype() == type && count >= 1 && count <= UINT32_MAX &&
         b->num_elements() == count;
}
} // namespace

int metal_draw(void *out, uint32_t seed, uint32_t stream, int normal) {
  metalsci::capi::clear_last_error();
  try {
    auto x = storage(out);
    if (!x || !fits(x, x->num_elements()) || (normal != 0 && normal != 1))
      return 2;
    uint32_t params[] = {seed, stream, uint32_t(normal)};
    Dispatcher d(MetalContext::instance());
    d.dispatch_1d(pipeline("draw_samples"), {x.get()}, x->num_elements(),
                  params, sizeof(params));
    d.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_ridge_fit(int batch, int rows, int features, int outputs, int bias,
                    float alpha, void *x, void *y, void *weights) {
  metalsci::capi::clear_last_error();
  try {
    auto a = storage(x), b = storage(y), result = storage(weights);
    if (batch < 1 || rows < 1 || features < 1 || features > 256 ||
        outputs < 1 || outputs > 256 || (bias != 0 && bias != 1) ||
        features + bias > 256 || !std::isfinite(alpha) || alpha < 0 ||
        int64_t(batch) * rows > UINT32_MAX || result == a || result == b)
      return 2;
    int d = features + bias, chunks = 1 + (rows - 1) / 256;
    int64_t samples = int64_t(batch) * rows, systems = int64_t(batch) * d;
    int64_t partials = systems * (d + outputs);
    if (!fits(a, samples * features) || !fits(b, samples * outputs) ||
        !fits(result, systems * outputs) || partials > UINT32_MAX)
      return 2;
    bool dense = !bias && rows >= 4096;
    // Bound partial sums to 32 MiB, or one slice for very large batches.
    chunks =
        std::min<int64_t>(chunks, std::max<int64_t>(1, (1 << 23) / partials));
    auto partial = dense ? nullptr : workspace().acquire(partials * chunks);
    auto gram = workspace().acquire(systems * d),
         rhs = workspace().acquire(systems * outputs);
    auto &ctx = MetalContext::instance();
    uint32_t zero = 0;
    auto bad = ctx.from_host(&zero, {1}, DType::I32);
    struct {
      int rows, features, outputs, bias, chunks;
      float alpha;
    } args{rows, features, outputs, bias, chunks, alpha};
    Dispatcher dispatch(ctx);
    dispatch.batch([&] {
      if (dense) {
        encode_product(dispatch, *a, *a, *gram, d, rows, d, true, false, batch);
        encode_product(dispatch, *a, *b, *rhs, d, rows, outputs, true, false,
                       batch);
      } else {
        dispatch.dispatch_threadgroups(
            pipeline("normal_tiles", true), {a.get(), b.get(), partial.get()},
            (d + outputs + 15) / 16, (d + 15) / 16, int64_t(batch) * chunks, 32,
            1, 1, &args, sizeof(args));
        dispatch.dispatch_1d(pipeline("normal_reduce"),
                             {partial.get(), gram.get(), rhs.get()}, partials,
                             &args, sizeof(args));
      }
      dispatch.dispatch_threadgroups(
          pipeline("ridge_cholesky", true),
          {gram.get(), rhs.get(), result.get(), bad.get()}, batch, 1, 1, 256, 1,
          1, &args, sizeof(args));
    });
    return *static_cast<uint32_t *>(bad->contents()) ? 3 : 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_ridge_cg(int width, int outputs, int steps, void *gram, void *rhs,
                   void *penalty, void *result) {
  metalsci::capi::clear_last_error();
  try {
    auto a = storage(gram), b = storage(rhs), l2 = storage(penalty),
         x = storage(result);
    int64_t size = int64_t(width) * outputs;
    if (width > 256 || steps < 1 || !fits(l2, width) ||
        !fits(a, int64_t(width) * width) || !fits(b, size) || !fits(x, size) ||
        x == a || x == b || x == l2)
      return 2;
    Dispatcher d(MetalContext::instance());
    int args[] = {width, outputs, steps};
    d.dispatch_threadgroups(pipeline("ridge_cg"),
                            {a.get(), b.get(), l2.get(), x.get()}, outputs, 1,
                            1, 256, 1, 1, args, sizeof(args));
    d.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_resample(int n, int width, void *log_weights, void *proposed,
                   void *particles, void *means, void *covariance,
                   uint32_t seed, uint32_t stream) {
  metalsci::capi::clear_last_error();
  try {
    auto logw = storage(log_weights), x = storage(proposed),
         out = storage(particles);
    auto mean = storage(means), cov = storage(covariance);
    if (n > (1 << 24) || !fits(logw, n) || !fits(x, int64_t(n) * width) ||
        !fits(out, int64_t(n) * width) || !fits(mean, width) ||
        !fits(cov, int64_t(width) * width) || x == out || x == mean ||
        x == cov || mean == cov || out == mean || out == cov || logw == out ||
        logw == mean || logw == cov)
      return 2;
    auto &ctx = MetalContext::instance();
    auto cdf = ctx.alloc({n}, DType::F32), w = ctx.alloc({n}, DType::F32);
    uint32_t zero = 0,
             params[] = {uint32_t(n), uint32_t(width), seed, stream, 0};
    auto bad = ctx.from_host(&zero, {1}, DType::I32);
    Dispatcher d(ctx);
    d.batch([&] {
      d.dispatch_threadgroups(pipeline("weight_scan", true),
                              {logw.get(), w.get(), cdf.get(), bad.get()}, 1, 1,
                              1, 256, 1, 1, params, sizeof(params));
      d.dispatch_1d(pipeline("systematic"), {cdf.get(), x.get(), out.get()}, n,
                    params, sizeof(params));
      for (int64_t groups : {mean->num_elements(), cov->num_elements()}) {
        d.dispatch_threadgroups(pipeline("particle_moments", true),
                                {x.get(), w.get(), mean.get(), cov.get()},
                                groups, 1, 1, 256, 1, 1, params,
                                sizeof(params));
        params[4] = 1;
      }
    });
    return *static_cast<uint32_t *>(bad->contents()) ? 3 : 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_density(int n, int width, float eps, int minimum, void *data,
                  void *roots, void *labels) {
  metalsci::capi::clear_last_error();
  try {
    auto x = storage(data), r = storage(roots), out = storage(labels);
    if (!(eps > 0 && std::isfinite(eps)) || minimum < 1 ||
        !fits(x, int64_t(n) * width) || !fits(r, n, DType::I32) ||
        !fits(out, n, DType::I32) || out == r)
      return 2;
    auto &ctx = MetalContext::instance();
    int capacity = std::min(64, (1 << 24) / n);
    auto degree = ctx.alloc({n}, DType::I32),
         edges = ctx.alloc({std::max(1, n * capacity)}, DType::I32);
    uint32_t zero = 0;
    auto bad = ctx.from_host(&zero, {1}, DType::I32);
    struct {
      int n, width, minimum, capacity, border;
      float eps;
    } p{n, width, minimum, capacity, 0, eps};
    Dispatcher d(ctx);
    d.batch([&] {
      d.dispatch_threadgroups(
          pipeline("density_core", true),
          {x.get(), r.get(), degree.get(), edges.get(), bad.get()}, n, 1, 1, 32,
          1, 1, &p, sizeof(p));
      for (p.border = 0; p.border <= 1; ++p.border)
        d.dispatch_threadgroups(
            pipeline("density_connect", true),
            {x.get(), r.get(), degree.get(), edges.get(), out.get()}, n, 1, 1,
            32, 1, 1, &p, sizeof(p));
    });
    return *static_cast<uint32_t *>(bad->contents()) ? 4 : 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_mst(int n, int width, int k, void *data, void *nearest, void *edges,
              void *weights) {
  metalsci::capi::clear_last_error();
  try {
    auto x = storage(data), knn = storage(nearest), tree = storage(edges),
         cost = storage(weights);
    if (n < 2 || k < 1 || k > n || !fits(x, int64_t(n) * width) ||
        !fits(knn, int64_t(n) * k) || !fits(tree, 2LL * (n - 1), DType::I32) ||
        !fits(cost, n - 1) || cost == knn || cost == x)
      return 2;
    auto &ctx = MetalContext::instance();
    auto roots = ctx.alloc({n}, DType::I32),
         groups = ctx.alloc({n}, DType::I32);
    auto targets = ctx.alloc({n}, DType::I32),
         sources = ctx.alloc({n}, DType::I32);
    auto costs = ctx.alloc({n}, DType::F32), best = ctx.alloc({n}, DType::F32);
    int total = 0, p[] = {n, width, k};
    auto count = ctx.from_host(&total, {1}, DType::I32);
    Dispatcher d(ctx);
    while (total < n - 1) {
      int start = total == 0;
      d.batch([&] {
        d.dispatch_1d(pipeline("tree_round"),
                      {roots.get(), groups.get(), sources.get(), best.get()}, n,
                      &start, sizeof(start));
        d.dispatch_threadgroups(pipeline("closest_outside", true),
                                {x.get(), knn.get(), groups.get(),
                                 targets.get(), costs.get(), best.get()},
                                n, 1, 1, 32, 1, 1, p, sizeof(p));
        d.dispatch_1d(pipeline("choose_source"),
                      {groups.get(), costs.get(), best.get(), sources.get()},
                      n);
        d.dispatch_1d(pipeline("merge_tree"),
                      {roots.get(), sources.get(), targets.get(), costs.get(),
                       tree.get(), cost.get(), count.get()},
                      n);
      });
      int merged = *static_cast<int *>(count->contents());
      if (merged <= total)
        return 1;
      total = merged;
    }
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_layout_umap(int n, int edges, int epochs, int negatives, float a,
                      float b, float rate, uint32_t seed, const int *offsets,
                      const int *ids, const float *weights, float *xy) {
  metalsci::capi::clear_last_error();
  if (n < 2 || edges < 1 || epochs < 1 || negatives < 1 || !offsets || !ids ||
      !weights || !xy || offsets[0] != 0 || offsets[n] != edges ||
      !(a > 0 && b > 0 && rate > 0) || !std::isfinite(a) || !std::isfinite(b) ||
      !std::isfinite(rate))
    return 2;
  for (int i = 0; i < n; ++i)
    if (offsets[i] > offsets[i + 1])
      return 2;
  for (int e = 0; e < edges; ++e)
    if (ids[e] < 0 || ids[e] >= n || !(weights[e] >= 0 && weights[e] <= 1))
      return 2;
  try {
    auto &ctx = MetalContext::instance();
    auto x = ctx.from_host(xy, {n, 2}, DType::F32),
         next = ctx.alloc({n, 2}, DType::F32);
    auto ptr = ctx.from_host(offsets, {int64_t(n) + 1}, DType::I32);
    auto col = ctx.from_host(ids, {edges}, DType::I32);
    auto prob = ctx.from_host(weights, {edges}, DType::F32);
    auto fn = pipeline("umap_step");
    run_chunks(
        ctx, epochs, 64,
        [&](Dispatcher &d, int64_t begin, int64_t end) {
          for (int epoch = begin; epoch < end; ++epoch) {
            struct {
              int n, epoch, epochs, negatives;
              uint32_t seed;
              float a, b, rate;
            } p{n, epoch, epochs, negatives, seed, a, b, rate};
            d.dispatch_1d(
                fn, {x.get(), next.get(), ptr.get(), col.get(), prob.get()}, n,
                &p, sizeof(p));
            std::swap(x, next);
          }
        },
        [] { return true; });
    std::memcpy(xy, x->contents(), x->size_bytes());
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

#include "kernels_ema.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/buckets.h"
#include "metalsci/ops/emeans.h"
#include "metalsci/runtime/dispatcher.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace metalsci {
namespace {
struct Module {
  KernelLibrary lib{MetalContext::instance()};
  Module() { lib.add_source("ema", kernels::ema_msl); }
};
struct Batch {
  uint32_t n, d, k, start, count, mode, seed;
  float alpha, threshold;
  uint32_t tiles = 0;
};
} // namespace

void resident_emeans(const float *data, float *centers, uint32_t *labels,
                     uint32_t *revivals, uint32_t n, uint32_t d, uint32_t k,
                     uint32_t batch, uint32_t epochs, double peak,
                     double threshold, uint32_t seed, Shuffle shuffle,
                     bool parallel_shuffle) {
  if (parallel_shuffle && shuffle)
    throw std::invalid_argument("conflicting shuffle modes");
  if (!data || !centers || !labels || !revivals || !n || !d || !k || !epochs ||
      !batch || batch > n || k > n || n > (1u << 24) || d > UINT32_MAX / n ||
      !(peak > 0 && peak <= 1) || !(threshold >= 0 && threshold < 1))
    throw std::invalid_argument("invalid training dimensions or schedule");
  const uint64_t steps = uint64_t(epochs) * (1 + (n - 1) / batch);
  if (steps > UINT32_MAX / k)
    throw std::invalid_argument("invalid training dimensions or schedule");
  static Module module;
  auto assign = module.lib.pipeline("assign_rows");
  auto update = module.lib.pipeline("ema_rows");
  auto revive = module.lib.pipeline("revive_rows");
  auto &pool = workspace();
  auto x = pool.acquire(int64_t(n) * d), c = pool.acquire(int64_t(k) * d),
       sums = pool.acquire(int64_t(k) * d);
  auto counts = pool.acquire(k), next = pool.acquire(k),
       flags = pool.acquire(k);
  auto order = pool.acquire(n), groups = pool.acquire(n),
       revived = pool.acquire(1);
  std::memcpy(x->contents(), data, size_t(n) * d * 4);
  std::memcpy(c->contents(), centers, size_t(k) * d * 4);
  std::memset(revived->contents(), 0, 4);
  std::fill_n(static_cast<float *>(counts->contents()), k, 1.e-10f);
  for (uint32_t i = 0; i < k * d; ++i)
    static_cast<float *>(sums->contents())[i] = centers[i] * 1.e-10f;
  auto tiled = module.lib.pipeline("assign_tile");
  auto permute =
      module.lib.pipeline(parallel_shuffle ? "parallel_rows" : "shuffle_rows");
  Buckets buckets(n, k);
  std::vector<unsigned char> seen(shuffle ? n : 0);
  auto assign_batch = [&](Dispatcher &dispatch, const Batch &p) {
    bool tile = p.count >= 4096;
    dispatch.dispatch_1d(tile ? tiled : assign,
                         {x.get(), c.get(), order.get(), groups.get()},
                         tile ? (p.count + 3) / 4 : p.count, &p, sizeof(p));
  };
  auto accumulate = [&](Dispatcher &dispatch, Batch p) {
    p.tiles = buckets.encode(dispatch, *groups, p.mode ? nullptr : order.get(),
                             p.start, p.count, true);
    dispatch.dispatch_1d(update,
                         {x.get(), c.get(), buckets.rows.get(),
                          buckets.offsets.get(), sums.get(), counts.get(),
                          next.get()},
                         int64_t(k) * d, &p, sizeof(p));
  };
  uint32_t t = 0;
  for (uint32_t epoch = 0; epoch < epochs; ++epoch) {
    if (shuffle) {
      auto *perm = static_cast<uint32_t *>(order->contents());
      if (shuffle(perm))
        throw std::runtime_error("permutation failed");
      std::fill(seen.begin(), seen.end(), 0);
      for (uint32_t i = 0; i < n; ++i)
        if (perm[i] >= n || seen[perm[i]]++)
          throw std::invalid_argument("invalid permutation");
    }
    uint32_t start = 0;
    const int64_t batches = 1 + (n - 1) / batch;
    run_chunks(
        MetalContext::instance(), batches, 256,
        [&](Dispatcher &dispatch, int64_t begin, int64_t end) {
          if (!shuffle && !start) {
            uint32_t args[] = {n, seed + epoch * 0x85ebca6bu};
            dispatch.dispatch_1d(permute, {order.get()},
                                 parallel_shuffle ? n : 1, args, sizeof(args));
          }
          for (auto part = begin; part < end; ++part, ++t) {
            const float alpha =
                peak * (.1 + .45 * (1 + std::cos(std::acos(-1.) * t / steps)));
            Batch p{n,
                    d,
                    k,
                    start,
                    std::min(n - start, batch),
                    0,
                    seed + t * 2654435769u,
                    alpha,
                    float(threshold)};
            assign_batch(dispatch, p);
            accumulate(dispatch, p);
            counts.swap(next);
            if (threshold && (t + 1) % 5 == 0)
              dispatch.dispatch_1d(revive,
                                   {c.get(), sums.get(), counts.get(),
                                    flags.get(), revived.get()},
                                   1, &p, sizeof(p));
            start += p.count;
          }
          if (epoch + 1 == epochs && start == n) {
            Batch final{n, d, k, 0, n, 1, 0, 1, 0};
            accumulate(dispatch, final);
            assign_batch(dispatch, final);
          }
        },
        [] { return true; });
  }
  std::memcpy(centers, c->contents(), size_t(k) * d * 4);
  std::memcpy(labels, groups->contents(), size_t(n) * 4);
  std::memcpy(revivals, revived->contents(), 4);
}
} // namespace metalsci

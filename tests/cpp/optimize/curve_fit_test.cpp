#include "../../src/metal/scratch_pool.h"
#include "metalsci/ops/curve_fit.h"
#include "test_framework.h"
#include <cmath>
#include <future>
#include <stdexcept>

TEST(FitScratchExactReuseAndBounds) {
  using metalsci::DType;
  using metalsci::detail::ScratchPool;
  ScratchPool pool(32);
  {
    ScratchPool::Lease lease(pool);
    CHECK_THROWS(lease.alloc({0}));
    CHECK_THROWS(lease.alloc({-1}));
    CHECK_THROWS(lease.alloc({INT64_MAX, 2}));
    lease.alloc({2, 2});
  }
  {
    ScratchPool::Lease lease(pool);
    CHECK(lease.alloc({4})->shape().size() == 1);
    CHECK(lease.alloc({2, 2}, DType::I32)->dtype() == DType::I32);
    CHECK(pool.stats().hits == 0);
    float x[] = {1, 2, 3, 4};
    auto *uploaded = lease.upload(x, {2, 2});
    CHECK(std::memcmp(uploaded->contents(), x, sizeof(x)) == 0);
    CHECK(pool.stats().hits == 1 && pool.stats().allocations == 3);
    lease.alloc({9}); // oversize, never retained
  }
  CHECK(pool.stats().entries == 2 && pool.stats().bytes == 32);
  {
    ScratchPool::Lease lease(pool);
    lease.alloc({8}); // evict both smaller entries to fit the byte limit
  }
  CHECK(pool.stats().entries == 1 && pool.stats().bytes == 32);
  ScratchPool tiny(4096);
  {
    ScratchPool::Lease lease(tiny);
    for (int i = 0; i < 80; ++i)
      lease.alloc({1});
  }
  CHECK(tiny.stats().entries == 64 && tiny.stats().bytes == 256);
}

TEST(FitScratchExclusiveUntilWaitAndReadback) {
  using metalsci::detail::ScratchPool;
  ScratchPool pool(1024);
  {
    ScratchPool::Lease first(pool);
    auto *a = first.alloc({16});
    first.run([&] {
      auto other = std::async(std::launch::async, [&] {
        ScratchPool::Lease second(pool);
        return second.alloc({16})->mtl_handle() != a->mtl_handle();
      });
      CHECK(other.get());
    });
    CHECK(pool.stats().entries == 1); // first still owns its output
  }
  CHECK(pool.stats().entries == 2);
  {
    ScratchPool::Lease failed(pool);
    failed.alloc({16});
    CHECK_THROWS(failed.run([] { throw std::runtime_error("wait failed"); }));
    CHECK_THROWS(failed.run([] {}));
  }
  CHECK(pool.stats().entries == 1); // uncertain completion: discarded
}

TEST(CurveFitGaussianIsolation) {
  constexpr int m = 65;
  float x[m], y[2 * m], start[] = {1, 0, 1, 0, 1, 0, -1, 0};
  for (int i = 0; i < m; ++i) {
    x[i] = (i - 32) / 8.f;
    double z = (x[i] - 0.4) / 0.7;
    y[i] = y[m + i] = 1.2 * std::exp(-0.5 * z * z) + 0.15;
  }
  float params[8], rss[2];
  int32_t status[2], iterations[2];
  metalsci::curve_fit_f32(x, y, start, params, rss, status, iterations, 2, m, 4,
                          40);
  CHECK(status[0] == 0 && status[1] == 2);
  CHECK(iterations[0] > 0 && iterations[1] == 0);
  CHECK(rss[0] < 1e-7f);
  CHECK(std::abs(params[1] - 0.4f) < 1e-4f);
  CHECK(std::abs(params[2] - 0.7f) < 1e-4f);
}

TEST(CurveFitRejectsInvalidShape) {
  float f = 0;
  int32_t i = 0;
  bool rejected = false;
  try {
    metalsci::curve_fit_f32(&f, &f, &f, &f, &f, &i, &i, 1, 2, 3, 40);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
}

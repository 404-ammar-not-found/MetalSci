#include "gpu_test_util.h"
#include "metalsci/core/allocator.h"
#include "metalsci/core/contracts.h"
#include "metalsci/core/tensor.h"
#include "metalsci/core/workspace.h"
#include "metalsci/graph/expression.h"
#include "metalsci/graph/plan.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/ops/emeans.h"
#include "metalsci/ops/tensor_ops.h"
#include "test_framework.h"

using namespace metalsci;

TEST(NativeTypedStages) {
  auto &ctx = testutil::ctx();
  const uint32_t code[] = {0, 1, 9}, bits[] = {0, 0, 0};
  graph::Expression add(2, 3, code, bits);
  graph::Stages plan(2, {{add, {-1, -2}}, {add, {0, 0}}, {add, {0, 1}}});
  CHECK_THROWS(graph::Stages(2, {{add, {-1, 0}}}));
  int64_t data[] = {1LL << 40, 2, 3};
  auto a = ctx.from_host(data, {3}, DType::I64);
  auto b = ctx.from_host(data + 1, {1}, DType::I64);
  auto out = ctx.alloc({3}, DType::I64);
  int64_t dims[] = {3, 3, 1};
  plan.run({a.get(), b.get()}, *out, 1, dims);
  CHECK(static_cast<int64_t *>(out->contents())[0] == 3 * (data[0] + 2));
  auto hits = workspace().hits();
  plan.run({a.get(), b.get()}, *out, 1, dims);
  CHECK(workspace().hits() >= hits + 2);
  CHECK_THROWS(plan.run({a.get(), b.get()}, *a, 1, dims));
  CHECK_THROWS(plan.run({a.get(), b.get()}, *out, 0, nullptr));
  auto other = workspace().acquire(3, DType::I32);
  CHECK(other->dtype() == DType::I32);
  CHECK_THROWS(plan.run({a.get(), other.get()}, *out, 1, dims));
}

TEST(NativeParallelAssignment) {
  auto &ctx = testutil::ctx();
  std::vector<int32_t> indices(4096, 0), data(4096, 7);
  indices.back() = 4096;
  auto ids = ctx.from_host(indices.data(), {4096}, DType::I32);
  auto dst = ctx.from_host(data.data(), {4096}, DType::I32);
  auto val = ctx.from_host(indices.data(), {4096}, DType::I32);
  CHECK_THROWS(assign_indices(*dst, *ids, *val));
  CHECK(static_cast<int32_t *>(dst->contents())[0] == 7);
}

TEST(NativeTensorSPD) {
  auto &ctx = MetalContext::instance();
  float values[] = {4, 0, 0, 9};
  Tensor a(ctx.from_host(values, {4}, DType::F32), Shape({2, 2}));
  Tensor b(ctx.from_host(values, {2}, DType::F32), Shape({2}));
  auto lower = linalg::cholesky(a);
  CHECK(static_cast<float *>(lower.buffer().contents())[3] == 3);
  auto x = linalg::solve_spd(a, b);
  CHECK(static_cast<float *>(x.buffer().contents())[0] == 1);
  CHECK(static_cast<float *>(a.buffer().contents())[0] == 4);
  CHECK_THROWS(linalg::solve_spd(a, b, -1));
  CHECK_THROWS(linalg::cholesky(b));
}

TEST(NativeTensorArithmetic) {
  auto &ctx = testutil::ctx();
  float values[] = {1, 2, 3, 4};
  Tensor a(ctx.from_host(values, {4}, DType::F32), Shape({2, 2}));
  Tensor b(ctx.from_host(values, {2}, DType::F32), Shape({2}));
  auto total = sum(add(matmul(a, a), b), -1);
  auto *p = static_cast<float *>(total.buffer().contents());
  CHECK(p[0] == 20 && p[1] == 40);
  CHECK_THROWS(matmul(a, b));
  CHECK_THROWS(sum(a, 2));
  CHECK_THROWS(ctx.alloc({INT64_MAX, 2}, DType::F32));
}

TEST(NativeBatchedMoments) {
  auto &ctx = testutil::ctx();
  float values[] = {1, 2, 3, 4, 2, 0, 0, 2};
  Tensor a(ctx.from_host(values, {8}, DType::F32), Shape({2, 2, 2}));
  auto product = bmm(a, a);
  const auto *p = static_cast<const float *>(product.buffer().contents());
  CHECK(p[0] == 7 && p[3] == 22 && p[4] == 4 && p[5] == 0 && p[7] == 4);
  // Metal sqrt need not be correctly rounded. Compare the fused result
  // bit for bit with the ordinary sqrt kernel on exact reference variances.
  float variances[] = {2.25f, 12.25f, 4.f, 4.f};
  auto var = ctx.from_host(variances, {4}, DType::F32);
  auto expected = ctx.alloc({4}, DType::F32);
  graph::Plan({graph::Node{{var, nullptr, expected, ops::sqrt.code}}}).run();
  for (bool parallel : {false, true}) {
    auto sigma = stddev(product, -1, 0, parallel);
    const auto *s = static_cast<const float *>(sigma.buffer().contents());
    CHECK(
        std::equal(s, s + 4, static_cast<const float *>(expected->contents())));
  }
  CHECK_THROWS(bmm(a, a.reshape(Shape({1, 2, 4}))));
  CHECK_THROWS(stddev(a, -1, 2));
  CHECK_THROWS(stddev(a, 3));
}

TEST(NativeStandaloneGraph) {
  auto allocate = [] { return testutil::ctx().alloc({4}, DType::F32); };
  auto a = allocate(), b = allocate(), c = allocate(), tmp = allocate();
  std::fill_n(static_cast<float *>(a->contents()), 4, 3.f);
  graph::Node dead{{a, nullptr, b, ops::neg.code}};
  graph::Node neg{{a, nullptr, tmp, ops::neg.code}};
  graph::Node pos{{tmp, nullptr, c, ops::abs.code}};
  auto plan = graph::Plan::expression({dead, neg, pos});
  CHECK(plan.size() == 1);
  auto event = plan.submit();
  auto second = graph::Plan({dead}).bind({{a, c}}).submit(event);
  second->wait();
  CHECK(static_cast<float *>(b->contents())[3] == -3.f);
  CHECK_THROWS(plan.bind({{a, c}}));
  CHECK_THROWS(graph::assign_slots({{4, 0, -1}}));
}

TEST(NativeTransposeFolding) {
  auto &ctx = testutil::ctx();
  float data[] = {0, 1, 2, 3, 4, 5, 6};
  for (bool left : {true, false})
    for (int offset : {0, 1}) {
      // Transpose a 3x2 matrix, optionally sliced from a larger allocation.
      auto original = ctx.from_host(data, {6 + offset}, DType::F32);
      auto replacement =
          ctx.from_host(data + 1 - offset, {6 + offset}, DType::F32);
      auto tmp = ctx.alloc({6}, DType::F32);
      auto vector = ctx.from_host(data + 1, {left ? 3 : 2}, DType::F32);
      auto out = ctx.alloc({left ? 2 : 3}, DType::F32);
      graph::Node view{{original, nullptr, tmp, 13}};
      view.rank = 2;
      view.left[0] = 2;
      view.left[1] = 3;
      view.right[0] = 1;
      view.right[1] = 2;
      view.offset = offset;
      view.parameter_a = 1;
      graph::Node mm{{left ? tmp : vector, left ? vector : tmp, out,
                      ops::linalg_matmul.code}};
      mm.left[0] = left ? 2 : 1;
      mm.left[1] = left ? 3 : 2;
      mm.left[2] = left ? 1 : 3;
      if (left)
        mm.parameter_b = 0;
      else
        mm.parameter_a = 0;
      auto plan = graph::Plan::expression({view, mm});
      CHECK(plan.size() == (offset ? 2 : 1));
      plan.bind_parameters({vector, replacement}).run();
      const auto *p = static_cast<const float *>(out->contents());
      if (left) {
        CHECK(p[0] == 22 && p[1] == 28);
      } else {
        CHECK(p[0] == 5 && p[1] == 11 && p[2] == 17);
      }
    }
}

TEST(NativeSharedTranspose) {
  auto &ctx = testutil::ctx();
  float values[] = {1, 2, 3, 4};
  auto a = ctx.from_host(values, {4}, DType::F32);
  auto tmp = ctx.alloc({4}, DType::F32);
  auto out = ctx.alloc({4}, DType::F32);
  graph::Node view{{a, nullptr, tmp, 13}};
  view.rank = 2;
  view.left[0] = view.left[1] = 2;
  view.right[0] = 1;
  view.right[1] = 2;
  graph::Node mm{{tmp, tmp, out, ops::linalg_matmul.code}};
  mm.left[0] = mm.left[1] = mm.left[2] = 2;
  auto folded = graph::Plan::expression({view, mm});
  CHECK(folded.size() == 1);
  folded.run();
  const auto *p = static_cast<const float *>(out->contents());
  CHECK(p[0] == 7 && p[1] == 15 && p[2] == 10 && p[3] == 22);
  // An existing right transpose must prevent even a partial left rewrite.
  mm.flags = 2;
  auto kept = graph::Plan::expression({view, mm});
  CHECK(kept.size() == 2);
  kept.run();
  CHECK(p[0] == 10 && p[1] == 14 && p[2] == 14 && p[3] == 20);
}

TEST(NativeShapeOverflow) {
  CHECK_THROWS(Shape({INT64_MAX, 2}));
  CHECK_THROWS(Shape({2, 0}));
  CHECK_THROWS(Shape({}));
  CHECK_THROWS(Shape::infer({-1, -1}, 60));
  CHECK_THROWS(Shape::infer({7, -1}, 60));
  CHECK(Shape::infer({3, -1}, 60).sizes()[1] == 20);
  Shape shape({3, 4, 5});
  CHECK(shape.numel() == 60);
  CHECK(shape.strides() == std::vector<int64_t>({20, 5, 1}));
}

TEST(NativeSignedView) {
  auto buf = testutil::ctx().alloc({12}, DType::F32);
  Tensor reversed(buf, Shape({3, 2}), {-4, 2}, 8);
  CHECK(reversed.offset() == 8);
  CHECK(reversed.strides()[0] == -4);
  CHECK(reversed.dtype() == DType::F32);
  CHECK_THROWS(reversed.reshape(Shape({6})));
  CHECK_THROWS(Tensor(buf, Shape({3, 2}), {-4, 2}, 7));
  CHECK_THROWS(Tensor(buf, Shape({3, 2}), {-4, 2}, 10));
  CHECK_THROWS(Tensor(buf, Shape({3}), {INT64_MAX}, 1));
}

TEST(NativeStorageLifetime) {
  auto storage = testutil::ctx().alloc({6}, DType::F32);
  std::weak_ptr<MetalBuffer> weak = storage;
  {
    Tensor view = Tensor(storage, Shape({2, 3})).reshape(Shape({3, 2}));
    storage.reset();
    CHECK(!weak.expired());
    CHECK(view.buffer().num_elements() == 6);
    CHECK_THROWS(view.reshape(Shape({7})));
  }
  CHECK(weak.expired());
}

TEST(NativeStoragePool) {
  auto pool = std::make_shared<StoragePool>(24);
  auto owner = pool->acquire(6);
  {
    Tensor view(owner, Shape({2, 3}));
    owner.reset();
    CHECK(pool->cached_bytes() == 0);
  }
  CHECK(pool->cached_bytes() == 24);
  auto live = pool->acquire(6);
  CHECK(pool->hits() == 1);
  pool->close();
  CHECK_THROWS(pool->acquire(6));
  CHECK(live->num_elements() == 6);
  live.reset();
  CHECK(pool->cached_bytes() == 0);
}

TEST(NativeEMeansEpoch) {
  double x[] = {0, 1, 9, 10}, centers[] = {0, 10}, counts[] = {1, 1},
         sums[] = {0, 10};
  int64_t order[] = {2, 1, 0, 3}, labels[4];
  auto run = [&] {
    emeans_epoch(x, order, 4, 1, 2, 4, 0, 1, 1., centers, sums, counts, labels);
  };
  run();
  CHECK(centers[0] == .5 && centers[1] == 9.5);
  CHECK(labels[0] == 0 && labels[1] == 0 && labels[2] == 1 && labels[3] == 1);
  order[0] = 4;
  CHECK_THROWS(run());
}

#include "test_framework.h"
#include "metalsci/graph/plan.h"
#include "metalsci/core/contracts.h"
#include "gpu_test_util.h"
#include "metalsci/core/tensor.h"
#include "metalsci/core/allocator.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/emeans.h"
#include "metalsci/ops/tensor_ops.h"

using namespace metalsci;

TEST(NativeTensorSPD) {
  auto& ctx = MetalContext::instance();
  float values[] = {4, 0, 0, 9};
  Tensor a(ctx.from_host(values, {4}, DType::F32), Shape({2, 2}));
  Tensor b(ctx.from_host(values, {2}, DType::F32), Shape({2}));
  auto lower = linalg::cholesky(a);
  CHECK(static_cast<float*>(lower.buffer().contents())[3] == 3);
  auto x = linalg::solve_spd(a, b);
  CHECK(static_cast<float*>(x.buffer().contents())[0] == 1);
  CHECK(static_cast<float*>(a.buffer().contents())[0] == 4);
  CHECK_THROWS(linalg::solve_spd(a, b, -1));
  CHECK_THROWS(linalg::cholesky(b));
}

TEST(NativeTensorArithmetic) {
  auto& ctx = testutil::ctx();
  float values[] = {1,2,3,4};
  Tensor a(ctx.from_host(values,{4},DType::F32), Shape({2,2}));
  Tensor b(ctx.from_host(values,{2},DType::F32), Shape({2}));
  auto total = sum(add(matmul(a,a),b), -1);
  auto* p = static_cast<float*>(total.buffer().contents());
  CHECK(p[0] == 20 && p[1] == 40);
  CHECK_THROWS(matmul(a,b));
  CHECK_THROWS(sum(a,2));
  CHECK_THROWS(ctx.alloc({INT64_MAX,2},DType::F32));
}

TEST(NativeStandaloneGraph) {
  auto allocate=[] { return testutil::ctx().alloc({4}, DType::F32); };
  auto a=allocate(), b=allocate(), c=allocate(), tmp=allocate();
  std::fill_n(static_cast<float*>(a->contents()),4,3.f);
  graph::Node dead{{a,nullptr,b,ops::neg.code}};
  graph::Node neg{{a,nullptr,tmp,ops::neg.code}};
  graph::Node pos{{tmp,nullptr,c,ops::abs.code}};
  auto plan=graph::Plan::expression({dead,neg,pos});
  CHECK(plan.size()==1);
  auto event=plan.submit();
  auto second=graph::Plan({dead}).bind({{a,c}}).submit(event);
  second->wait();
  CHECK(static_cast<float*>(b->contents())[3]==-3.f);
  CHECK_THROWS(plan.bind({{a,c}}));
  CHECK_THROWS(graph::assign_slots({{4,0,-1}}));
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
  Tensor reversed(buf, Shape({3,2}), {-4,2}, 8);
  CHECK(reversed.offset() == 8);
  CHECK(reversed.strides()[0] == -4);
  CHECK(reversed.dtype() == DType::F32);
  CHECK_THROWS(reversed.reshape(Shape({6})));
  CHECK_THROWS(Tensor(buf, Shape({3,2}), {-4,2}, 7));
  CHECK_THROWS(Tensor(buf, Shape({3,2}), {-4,2}, 10));
  CHECK_THROWS(Tensor(buf, Shape({3}), {INT64_MAX}, 1));
}

TEST(NativeStorageLifetime) {
  auto storage = testutil::ctx().alloc({6}, DType::F32);
  std::weak_ptr<MetalBuffer> weak = storage;
  {
    Tensor view = Tensor(storage, Shape({2,3})).reshape(Shape({3,2}));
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
    Tensor view(owner, Shape({2,3}));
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
  double x[] = {0, 1, 9, 10}, centers[] = {0, 10}, counts[] = {1, 1}, sums[] = {0, 10};
  int64_t order[] = {2, 1, 0, 3}, labels[4];
  auto run = [&] { emeans_epoch(x, order, 4, 1, 2, 4, 0, 1, 1., centers, sums, counts, labels); };
  run();
  CHECK(centers[0] == .5 && centers[1] == 9.5);
  CHECK(labels[0] == 0 && labels[1] == 0 && labels[2] == 1 && labels[3] == 1);
  order[0] = 4;
  CHECK_THROWS(run());
}

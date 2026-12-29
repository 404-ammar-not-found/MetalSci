#include "metalsci/ops/sparse.h"
#include "kernels_sparse.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace metalsci {
namespace {
void *kernel(const char *name) {
  static KernelLibrary lib(MetalContext::instance(), "sparse",
                           kernels::sparse_msl);
  return lib.pipeline(name);
}
void check(bool condition) {
  if (!condition)
    throw std::invalid_argument("invalid CSR operands");
}
} // namespace
CSR::CSR(int m, int n, int nz, const int32_t *ptr, const int32_t *index,
         const float *data)
    : rows_(m), cols_(n) {
  check(m > 0 && n > 0 && nz >= 0 && ptr && (!nz || (data && index)) &&
        !ptr[0] && ptr[m] == nz);
  std::vector<float> diag(m);
  for (int i = 0; i < m; ++i) {
    check(ptr[i] <= ptr[i + 1] && ptr[i + 1] <= nz);
    for (int j = ptr[i]; j < ptr[i + 1]; ++j) {
      check(index[j] >= 0 && index[j] < n);
      if (j > ptr[i] && index[j] <= index[j - 1])
        canonical_ = false;
      if (index[j] == i)
        diag[i] += data[j];
    }
    positive_ &= diag[i] > 0 && std::isfinite(diag[i]);
  }
  auto &ctx = MetalContext::instance();
  // Bucket by log2(length) in O(rows); no reordering of CSR data or indices.
  int offsets[33] = {};
  auto bucket = [&](int i) {
    unsigned len = ptr[i + 1] - ptr[i];
    return len ? 32 - __builtin_clz(len) : 0;
  };
  int longest = 0;
  for (int i = 0; i < m; ++i) {
    ++offsets[bucket(i) + 1];
    longest = std::max(longest, ptr[i + 1] - ptr[i]);
  }
  skewed_ = int64_t(longest) * m > 8LL * nz;
  if (skewed_) {
    for (int i = 1; i <= 32; ++i)
      offsets[i] += offsets[i - 1];
    std::vector<int> order(m);
    for (int i = 0; i < m; ++i)
      order[offsets[bucket(i)]++] = i;
    order_ = ctx.from_host(order.data(), {m}, DType::I32);
  }
  ptr_ = ctx.from_host(ptr, {int64_t(m) + 1}, DType::I32);
  index_ =
      nz ? ctx.from_host(index, {nz}, DType::I32) : ctx.alloc({1}, DType::I32);
  data_ =
      nz ? ctx.from_host(data, {nz}, DType::F32) : ctx.alloc({1}, DType::F32);
  diagonal_ = ctx.from_host(diag.data(), {m}, DType::F32);
}
void CSR::ilu0(MetalBuffer &out) const {
  check(canonical_ && rows_ == cols_ && out.dtype() == DType::F32 &&
        out.num_elements() == data_->num_elements() && &out != data_.get());
  Dispatcher d(MetalContext::instance());
  if (d.status_1d(kernel("csr_ilu0"),
                  {ptr_.get(), index_.get(), data_.get(), &out}, 1, &rows_,
                  sizeof(rows_)))
    throw std::domain_error("missing, nonfinite or zero ILU pivot");
}
void CSR::encode(Dispatcher &d, MetalBuffer &x, MetalBuffer &out, int width,
                 Schedule schedule) const {
  // A single RHS loses occupancy when all long rows cluster in a few groups.
  // Keep unmeasured widths on stored row order in auto mode.
  if (order_ && (schedule == Schedule::Length ||
                 (schedule == Schedule::Auto && (width == 4 || width == 16)))) {
    auto pipeline = kernel("csr_ordered");
    const int lanes = Dispatcher::execution_width(pipeline);
    if (schedule == Schedule::Length ||
        (width < lanes && rows_ >= lanes * lanes)) {
      d.dispatch_1d(
          pipeline,
          {ptr_.get(), index_.get(), data_.get(), &x, &out, order_.get()},
          out.num_elements(), &width, sizeof(width));
      return;
    }
  }
  const bool packed = width % 4 == 0;
  d.dispatch_1d(kernel(packed ? "csr_spmm4" : "csr_product"),
                {ptr_.get(), index_.get(), data_.get(), &x, &out},
                out.num_elements() / (packed ? 4 : 1), &width, sizeof(width));
}
void CSR::multiply(MetalBuffer &x, MetalBuffer &out) const {
  multiply(x, out, Schedule::Stored);
}
void CSR::multiply(MetalBuffer &x, MetalBuffer &out, Schedule schedule) const {
  auto width = x.num_elements() / cols_;
  check(x.dtype() == DType::F32 && out.dtype() == DType::F32 && &x != &out &&
        width > 0 && width <= INT32_MAX && x.num_elements() <= UINT32_MAX &&
        out.num_elements() <= UINT32_MAX && x.num_elements() == cols_ * width &&
        out.num_elements() == rows_ * width);
  Dispatcher d(MetalContext::instance());
  encode(d, x, out, width, schedule);
  d.wait();
}
int CSR::cg(MetalBuffer &b, MetalBuffer &x, int steps, float rtol,
            bool jacobi) const {
  double residual;
  return cg_metrics(b, x, steps, rtol, jacobi, residual);
}
int CSR::cg_metrics(MetalBuffer &b, MetalBuffer &x, int steps, float rtol,
                    bool jacobi, double &residual) const {
  check(rows_ == cols_ && steps > 0 && steps <= 65536 && rtol > 0 && rtol < 1 &&
        (!jacobi || positive_) && &b != &x && b.num_elements() == rows_ &&
        x.num_elements() == rows_ && b.dtype() == DType::F32 &&
        x.dtype() == DType::F32);
  auto &pool = workspace();
  auto r = pool.acquire(rows_), z = pool.acquire(rows_),
       p = pool.acquire(rows_), ap = pool.acquire(rows_);
  auto state = pool.acquire(8);
  struct {
    uint32_t n, jacobi, op;
    float tol;
  } a{uint32_t(rows_), uint32_t(jacobi), 0, rtol};
  int iterations = -1;
  run_chunks(
      MetalContext::instance(), steps, 32,
      [&](Dispatcher &d, int64_t start, int64_t end) {
        auto update = [&](uint32_t op) {
          a.op = op;
          d.dispatch_1d(kernel("cg_update"),
                        {&b, &x, r.get(), z.get(), p.get(), ap.get(),
                         diagonal_.get(), state.get()},
                        rows_, &a, sizeof(a));
        };
        auto reduce = [&](uint32_t op, MetalBuffer *u, MetalBuffer *v) {
          a.op = op;
          d.dispatch_threadgroups(kernel("cg_metrics"),
                                  {u, v, r.get(), state.get()}, 1, 1, 1, 256, 1,
                                  1, &a, sizeof(a));
        };
        if (!start) {
          d.dispatch_threadgroups(kernel("cg_scale"), {&b, state.get()}, 1, 1,
                                  1, 256, 1, 1, &a, sizeof(a));
          update(0);
          reduce(0, r.get(), z.get());
        }
        for (auto i = start; i < end; ++i) {
          encode(d, *p, *ap, 1);
          reduce(1, p.get(), ap.get());
          update(1);
          reduce(2, r.get(), z.get());
          update(2);
        }
        update(end == steps
                   ? 4
                   : 3); // restore original units on the final chunk only
      },
      [&] {
        auto *status = static_cast<float *>(state->contents());
        if (status[4] < 0)
          throw std::runtime_error("CG breakdown");
        residual = std::sqrt(double(status[7])) * status[6];
        if (status[4] > 0)
          iterations = int(status[5]);
        return iterations < 0;
      });
  return iterations;
}
} // namespace metalsci

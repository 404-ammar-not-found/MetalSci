#include "kernels_selection.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/runtime/dispatcher.h"
#include <stdexcept>

namespace metalsci {
static KernelLibrary &selection_lib() {
  auto &ctx = MetalContext::instance();
  static KernelLibrary lib(ctx, "selection", kernels::selection_msl);
  return lib;
}
void index_range(MetalBuffer &out) {
  if (out.dtype() != DType::I32 || out.num_elements() < 1 ||
      out.num_elements() > INT32_MAX)
    throw std::invalid_argument("index range");
  Dispatcher d(MetalContext::instance());
  d.dispatch_1d(selection_lib().pipeline("selection_iota"), {&out},
                out.num_elements());
  d.wait();
}
void assign_indices(MetalBuffer &x, MetalBuffer &ids, MetalBuffer &values) {
  const bool wide = x.dtype() == DType::I64;
  auto size = x.num_elements(), count = ids.num_elements(),
       n = values.num_elements();
  if (size < 1 || size > INT32_MAX || count < 1 || count > UINT32_MAX ||
      (n != 1 && n != count) ||
      (!wide && x.dtype() != DType::F32 && x.dtype() != DType::I32) ||
      ids.dtype() != DType::I32 || values.dtype() != x.dtype() ||
      &x == &values || &x == &ids)
    throw std::invalid_argument("assignment");
  auto &ctx = MetalContext::instance();
  Dispatcher d(ctx);
  uint32_t args[] = {uint32_t(size), uint32_t(count), uint32_t(n), 0};
  if (count >= 1024 && size <= 16 * count) {
    auto winners = workspace().acquire(size, DType::I32);
    uint32_t zero = 0;
    auto bad = ctx.from_host(&zero, {1}, DType::I32);
    auto &lib = selection_lib();
    d.batch([&] {
      d.dispatch_1d(lib.pipeline("clear_winners"), {winners.get()}, size);
      d.dispatch_1d(lib.pipeline("elect_winners"),
                    {&ids, winners.get(), bad.get()}, count, args,
                    sizeof(args));
      d.dispatch_1d(lib.pipeline(wide ? "store_winners64" : "store_winners"),
                    {&x, &ids, &values, winners.get(), bad.get()}, count, args,
                    sizeof(args));
    });
    if (*static_cast<uint32_t *>(bad->contents()))
      throw std::out_of_range("index out of bounds");
    return;
  }
  if (d.status_1d(selection_lib().pipeline(wide ? "selection_assign64"
                                                : "selection_assign"),
                  {&x, &ids, &values}, 1, args, sizeof(args)))
    throw std::out_of_range("index out of bounds");
}
void normalise_indices(MetalBuffer &ids, MetalBuffer &out, int64_t width) {
  auto n = ids.num_elements();
  if (width < 1 || width > INT32_MAX || n < 1 || n > UINT32_MAX ||
      out.num_elements() != n || ids.dtype() != DType::I32 ||
      out.dtype() != DType::I32 || &ids == &out)
    throw std::invalid_argument("invalid index layout");
  auto &ctx = MetalContext::instance();
  Dispatcher d(ctx);
  uint32_t w = width;
  if (d.status_1d(selection_lib().pipeline("selection_normalise"), {&ids, &out},
                  n, &w, sizeof(w)))
    throw std::out_of_range("index out of bounds");
}
std::shared_ptr<MetalBuffer> select_rows(MetalBuffer &x, MetalBuffer &ids,
                                         int64_t width, int64_t inner) {
  auto &ctx = MetalContext::instance();
  auto &lib = selection_lib();
  const auto n = x.num_elements(), k = ids.num_elements();
  const bool wide = x.dtype() == DType::I64;
  if ((!wide && x.dtype() != DType::F32 && x.dtype() != DType::I32) || n < 1 ||
      n > UINT32_MAX || k < 1 || k > UINT32_MAX)
    throw std::invalid_argument("selection capacity");
  Dispatcher d(ctx);
  if (ids.dtype() == DType::Bool) {
    if (k != n)
      throw std::invalid_argument("mask size");
    uint32_t size = n, blocks = 1 + (n - 1) / 256;
    auto counts = ctx.alloc({blocks}, DType::I32),
         offsets = ctx.alloc({blocks + 1}, DType::I32);
    d.batch([&] {
      d.dispatch_1d(lib.pipeline("selection_counts"), {&ids, counts.get()},
                    blocks, &size, sizeof(size));
      d.dispatch_1d(lib.pipeline("selection_scan"),
                    {counts.get(), offsets.get()}, 1, &blocks, sizeof(blocks));
    });
    auto count = static_cast<uint32_t *>(offsets->contents())[blocks];
    if (!count)
      throw std::out_of_range("empty selection");
    auto out = ctx.alloc({count}, x.dtype());
    d.dispatch_1d(lib.pipeline(wide ? "selection_write64" : "selection_write"),
                  {&x, &ids, offsets.get(), out.get()}, blocks, &size,
                  sizeof(size));
    d.wait();
    return out;
  }
  if (ids.dtype() != DType::I32 || width < 1 || inner < 1 || n % width ||
      (n / width) % inner || n / width > UINT32_MAX / k)
    throw std::invalid_argument("invalid index layout");
  auto out = ctx.alloc({n / width * k}, x.dtype());
  uint32_t args[] = {uint32_t(width), uint32_t(inner), uint32_t(k), 0};
  if (d.status_1d(lib.pipeline(wide ? "selection_axis64" : "selection_axis"),
                  {&x, &ids, out.get()}, out->num_elements(), args,
                  sizeof(args)))
    throw std::out_of_range("index out of bounds");
  return out;
}
} // namespace metalsci

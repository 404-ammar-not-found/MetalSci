#include "metalsci/ops/buckets.h"
#include "kernels_buckets.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/runtime/dispatcher.h"
#include <algorithm>
#include <stdexcept>

namespace metalsci {
Buckets::Buckets(uint32_t n, uint32_t k)
    : capacity(n), groups(k), tile(std::max(256u, k)) {
  if (!n || !k || k > (1u << 24))
    throw std::invalid_argument("invalid groups");
  uint64_t entries = uint64_t(1 + (n - 1) / tile) * (k + 1);
  if (entries > UINT32_MAX)
    throw std::overflow_error("group table");
  rows = workspace().acquire(n);
  offsets = workspace().acquire(entries);
}
uint32_t Buckets::encode(Dispatcher &d, MetalBuffer &labels, MetalBuffer *order,
                         uint32_t start, uint32_t count, bool integer_ids) {
  if (!count || count > capacity ||
      uint64_t(start) + count > uint64_t(labels.num_elements()) ||
      (order && order->num_elements() != labels.num_elements()))
    throw std::invalid_argument("group extent");
  static KernelLibrary lib(MetalContext::instance(), "buckets",
                           kernels::buckets_msl);
  uint32_t tiles = 1 + (count - 1) / tile;
  uint32_t args[] = {count, groups, start,
                     order         ? 1u
                     : integer_ids ? 2u
                                   : 0u,
                     tile};
  d.dispatch_1d(lib.pipeline("bucket_rows"),
                {&labels, order ? order : &labels, rows.get(), offsets.get()},
                tiles, args, sizeof(args));
  return tiles;
}
void grouped_sum(MetalBuffer &labels, MetalBuffer *values,
                 MetalBuffer &output) {
  auto n = labels.num_elements(), size = output.num_elements();
  if (n <= 0 || labels.dtype() != DType::F32 || output.dtype() != DType::F32 ||
      (values && values->dtype() != DType::F32))
    throw std::invalid_argument("invalid group storage");
  auto width = values ? values->num_elements() / n : 1;
  if (n > UINT32_MAX || size < 1 || size > UINT32_MAX || width < 1 ||
      width > UINT32_MAX || size % width ||
      (values &&
       (values->num_elements() > UINT32_MAX || values->num_elements() % n)) ||
      (!values && n > (1 << 24)) || &labels == &output || values == &output)
    throw std::invalid_argument("invalid grouped reduction");
  Buckets buckets(n, size / width);
  Dispatcher d(MetalContext::instance());
  d.batch([&] {
    uint32_t tiles = buckets.encode(d, labels, nullptr, 0, n, false);
    uint32_t args[] = {tiles, buckets.groups, uint32_t(width),
                       uint32_t(values != nullptr)};
    d.dispatch_1d(arithmetic().pipeline("ew_bucket_sum"),
                  {buckets.rows.get(), buckets.offsets.get(),
                   values ? values : &labels, &output},
                  size, args, sizeof(args));
  });
}
} // namespace metalsci

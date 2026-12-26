#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <cstdint>
#include <stdexcept>

namespace metalsci {
// A workspace may be larger than the logical extent. Check before narrowing or
// multiplying: kernel indices and offsets in these operations are uint32.
inline uint32_t checked_extent(int64_t count, int64_t width = 1) {
  if (count < 0 || width < 1 || count > UINT32_MAX / width)
    throw std::invalid_argument("invalid GPU extent");
  return static_cast<uint32_t>(count * width);
}
inline void require_f32(const MetalBuffer& b, uint32_t count) {
  if (b.dtype() != DType::F32 || b.num_elements() < count)
    throw std::invalid_argument("expected sufficient float32 storage");
}
inline bool valid_product(int64_t m, int64_t k, int64_t n) {
  return m>0 && k>0 && n>0 && m<=UINT32_MAX/k && k<=UINT32_MAX/n && m<=UINT32_MAX/n;
}
inline void require_product(const MetalBuffer& a, const MetalBuffer& b, const MetalBuffer& out,
                            int64_t m, int64_t k, int64_t n) {
  if (!valid_product(m,k,n) || &a==&out || &b==&out)
    throw std::invalid_argument("invalid matrix dimensions or output alias");
  require_f32(a, checked_extent(m,k));
  require_f32(b, checked_extent(k,n));
  require_f32(out, checked_extent(m,n));
}
}  // namespace metalsci

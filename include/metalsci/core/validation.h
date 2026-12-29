#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace metalsci {
// A workspace may be larger than the logical extent. Check before narrowing or
// multiplying: kernel indices and offsets in these operations are uint32.
inline bool broadcast_extents(int na, const int64_t *a, int nb,
                              const int64_t *b, int64_t *out) {
  const int rank = std::max(na, nb);
  if (!a || !b || !out || na < 1 || nb < 1 || rank > 16)
    return false;
  int64_t count = 1;
  for (int i = rank - 1; i >= 0; --i) {
    const auto x = i < rank - na ? 1 : a[i + na - rank];
    const auto y = i < rank - nb ? 1 : b[i + nb - rank];
    if (x < 1 || y < 1 || (x != y && x != 1 && y != 1))
      return false;
    out[i] = std::max(x, y);
    if (out[i] > UINT32_MAX / count)
      return false;
    count *= out[i];
  }
  return true;
}

inline uint32_t checked_extent(int64_t count, int64_t width = 1) {
  if (count < 0 || width < 1 || count > UINT32_MAX / width)
    throw std::invalid_argument("invalid GPU extent");
  return static_cast<uint32_t>(count * width);
}
inline void require_f32(const MetalBuffer &b, uint32_t count) {
  if (b.dtype() != DType::F32 || b.num_elements() < count)
    throw std::invalid_argument("expected sufficient float32 storage");
}
inline bool valid_product(int64_t m, int64_t k, int64_t n) {
  return m > 0 && k > 0 && n > 0 && m <= UINT32_MAX / k &&
         k <= UINT32_MAX / n && m <= UINT32_MAX / n;
}
inline void require_product(const MetalBuffer &a, const MetalBuffer &b,
                            const MetalBuffer &out, int64_t m, int64_t k,
                            int64_t n) {
  if (!valid_product(m, k, n) || &a == &out || &b == &out)
    throw std::invalid_argument("invalid matrix dimensions or output alias");
  require_f32(a, checked_extent(m, k));
  require_f32(b, checked_extent(k, n));
  require_f32(out, checked_extent(m, n));
}
} // namespace metalsci

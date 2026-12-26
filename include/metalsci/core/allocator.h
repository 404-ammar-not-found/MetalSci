#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <mutex>
#include <unordered_map>

namespace metalsci {
// Leases keep the buffer alive but not the cache. The last owner returns it
// only to the same open generation. Raw buffers and async jobs never enter.
class StoragePool : public std::enable_shared_from_this<StoragePool> {
 public:
  explicit StoragePool(size_t limit) : limit_(limit) {}
  std::shared_ptr<MetalBuffer> acquire(int64_t elements);
  void clear();
  void close();
  size_t cached_bytes() const;
  size_t hits() const;

 private:
  struct Lease;
  void recycle(std::shared_ptr<MetalBuffer> buffer) noexcept;
  mutable std::mutex lock_;
  std::unordered_map<int64_t, std::vector<std::shared_ptr<MetalBuffer>>> idle_;
  const size_t limit_;
  size_t bytes_ = 0, hits_ = 0;
  bool active_ = true;
};
}  // namespace metalsci

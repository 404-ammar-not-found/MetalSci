#include "metalsci/core/workspace.h"
#include "metalsci/metal/metal_context.h"
#include <stdexcept>

namespace metalsci {
StoragePool &workspace() {
  static auto pool = std::make_shared<StoragePool>(64u << 20);
  return *pool;
}

struct StoragePool::Lease {
  std::shared_ptr<MetalBuffer> buffer;
  std::weak_ptr<StoragePool> pool;
  ~Lease() {
    if (auto owner = pool.lock(); owner && buffer)
      owner->recycle(std::move(buffer));
  }
};

std::shared_ptr<MetalBuffer> StoragePool::acquire(int64_t elements) {
  return acquire(elements, DType::F32);
}

std::shared_ptr<MetalBuffer> StoragePool::acquire(int64_t elements,
                                                  DType type) {
  const auto unit = dtype_size(type);
  if (!unit || elements <= 0 || size_t(elements) > INT64_MAX / unit)
    throw std::invalid_argument("invalid storage size");
  auto lease = std::make_shared<Lease>();
  lease->pool = shared_from_this();
  {
    std::lock_guard guard(lock_);
    if (!active_)
      throw std::logic_error("closed pool");
    auto it = idle_.find({elements, type});
    if (it != idle_.end()) {
      lease->buffer = std::move(it->second.back());
      it->second.pop_back();
      if (it->second.empty())
        idle_.erase(it);
      bytes_ -= elements * unit;
      ++hits_;
    }
  }
  if (!lease->buffer)
    lease->buffer = MetalContext::instance().alloc({elements}, type);
  return std::shared_ptr<MetalBuffer>(lease, lease->buffer.get());
}

void StoragePool::recycle(std::shared_ptr<MetalBuffer> buf) noexcept {
  try {
    std::lock_guard guard(lock_);
    auto n = buf->num_elements();
    auto bytes = size_t(n) * dtype_size(buf->dtype());
    if (!active_ || bytes > limit_ - bytes_)
      return;
    auto it = idle_.try_emplace(std::make_pair(n, buf->dtype())).first;
    try {
      it->second.push_back(std::move(buf));
    } catch (...) {
      if (it->second.empty())
        idle_.erase(it);
      throw;
    }
    bytes_ += bytes;
  } catch (
      ...) { /* Never throw from the last lease; release on cache pressure. */
  }
}

void StoragePool::clear() {
  decltype(idle_) release;
  std::lock_guard guard(lock_);
  release.swap(idle_);
  bytes_ = 0;
}
void StoragePool::close() {
  decltype(idle_) release;
  std::lock_guard guard(lock_);
  active_ = false;
  release.swap(idle_);
  bytes_ = 0;
}
size_t StoragePool::cached_bytes() const {
  std::lock_guard guard(lock_);
  return bytes_;
}
size_t StoragePool::hits() const {
  std::lock_guard guard(lock_);
  return hits_;
}
} // namespace metalsci

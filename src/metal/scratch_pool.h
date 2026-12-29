#pragma once

#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include <utility>

namespace metalsci::detail {

// Private shared-storage scratch for the singleton MetalContext. Only idle
// buffers count against the budget; callers never wait for another lease.
class ScratchPool {
  using Buffer = std::shared_ptr<MetalBuffer>;
  static constexpr size_t max_entries = 64;

public:
  explicit ScratchPool(size_t byte_limit) : limit_(byte_limit) {
    idle_.reserve(max_entries); // returning buffers must not allocate
  }

  struct Stats {
    uint64_t allocations, hits, entries, bytes;
  };
  Stats stats() {
    std::lock_guard lock(mutex_);
    return {allocations_, hits_, idle_.size(), bytes_};
  }

  // One noncopyable lease per synchronous operation. No owning handles escape.
  // Inputs are refreshed in full. Scratch is uninitialized: kernels must write
  // every element that will be read, including on invalid-row paths.
  class Lease {
  public:
    explicit Lease(ScratchPool &pool, size_t expected = 0) : pool_(pool) {
      buffers_.reserve(expected);
    }
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease() {
      if (!pending_)
        pool_.release(buffers_);
    }

    MetalBuffer *alloc(std::vector<int64_t> shape, DType type = DType::F32) {
      buffers_.push_back(pool_.take(std::move(shape), type));
      return buffers_.back().get();
    }
    MetalBuffer *upload(const float *data, std::vector<int64_t> shape) {
      auto *b = alloc(std::move(shape));
      std::memcpy(b->contents(), data, b->size_bytes());
      return b;
    }

    // A throwing submission/wait may leave GPU work outstanding. Discard
    // instead of recycling in that case (Metal retains submitted resources).
    template <class SubmitAndWait> void run(SubmitAndWait submit_and_wait) {
      if (pending_)
        throw std::logic_error("scratch lease already pending");
      pending_ = true;
      submit_and_wait();
      pending_ = false;
    }

  private:
    ScratchPool &pool_;
    std::vector<Buffer> buffers_;
    bool pending_ = false;
  };

private:
  Buffer take(std::vector<int64_t> shape, DType type) {
    size_t bytes = dtype_size(type);
    if (!bytes)
      throw std::invalid_argument("invalid scratch dtype");
    for (auto d : shape) {
      if (d <= 0 || bytes > INT64_MAX / static_cast<size_t>(d))
        throw std::invalid_argument("invalid scratch shape");
      bytes *= d;
    }
    {
      std::lock_guard lock(mutex_);
      auto it = std::find_if(idle_.begin(), idle_.end(), [&](const Buffer &b) {
        return b->dtype() == type && b->shape() == shape;
      });
      if (it != idle_.end()) {
        Buffer b = std::move(*it);
        idle_.erase(it);
        bytes_ -= bytes;
        ++hits_;
        return b;
      }
      ++allocations_;
    }
    return MetalContext::instance().alloc(std::move(shape), type);
  }

  void release(std::vector<Buffer> &buffers) {
    std::lock_guard lock(mutex_);
    for (auto &b : buffers) {
      const size_t size = b->size_bytes();
      if (size > limit_)
        continue;
      while (idle_.size() == max_entries || bytes_ > limit_ - size) {
        bytes_ -= idle_.front()->size_bytes();
        idle_.erase(idle_.begin());
      }
      bytes_ += size;
      idle_.push_back(std::move(b));
    }
  }

  const size_t limit_;
  std::mutex mutex_;
  std::vector<Buffer> idle_;
  size_t bytes_ = 0;
  uint64_t allocations_ = 0, hits_ = 0;
};

} // namespace metalsci::detail

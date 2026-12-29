#pragma once
#include "metalsci/metal/metal_buffer.h"
#include <limits>
#include <stdexcept>
#include <utility>

namespace metalsci {
// Dense native view. Metadata belongs to the view, not the allocation.
class Shape {
public:
  explicit Shape(std::vector<int64_t> dims)
      : sizes_(std::move(dims)), strides_(sizes_.size()) {
    if (sizes_.empty())
      throw std::invalid_argument("empty shape");
    for (size_t i = sizes_.size(); i-- > 0;) {
      const auto d = sizes_[i];
      if (d <= 0 || d > std::numeric_limits<int64_t>::max() / count_)
        throw std::invalid_argument("invalid or overflowing shape");
      strides_[i] = count_;
      count_ *= d;
    }
  }
  static Shape infer(std::vector<int64_t> dims, int64_t elements) {
    size_t missing = dims.size();
    int64_t remaining = elements;
    for (size_t i = 0; i < dims.size(); ++i) {
      if (dims[i] == -1 && missing == dims.size())
        missing = i;
      else if (dims[i] < 1 || remaining % dims[i] != 0)
        throw std::invalid_argument("incompatible reshape");
      else
        remaining /= dims[i];
    }
    if (missing != dims.size())
      dims[missing] = remaining;
    else if (remaining != 1)
      throw std::invalid_argument("reshape size mismatch");
    return Shape(std::move(dims));
  }
  int64_t numel() const noexcept { return count_; }
  const auto &sizes() const noexcept { return sizes_; }
  const auto &strides() const noexcept { return strides_; }

private:
  std::vector<int64_t> sizes_, strides_;
  int64_t count_ = 1;
};

class Tensor {
public:
  Tensor(std::shared_ptr<MetalBuffer> storage, Shape shape)
      : storage_(std::move(storage)), shape_(std::move(shape)) {
    if (!storage_ || storage_->dtype() != DType::F32 ||
        shape_.numel() != storage_->num_elements())
      throw std::invalid_argument("incompatible tensor storage");
  }
  Tensor(std::shared_ptr<MetalBuffer> storage, Shape shape,
         std::vector<int64_t> strides, int64_t offset)
      : storage_(std::move(storage)), shape_(std::move(shape)),
        strides_(std::move(strides)), offset_(offset) {
    if (!storage_ || dtype() != DType::F32 ||
        strides_.size() != shape_.sizes().size())
      throw std::invalid_argument("invalid layout");
    __int128 lo = offset, hi = offset;
    for (size_t i = 0; i < strides_.size(); ++i) {
      auto span = __int128(shape_.sizes()[i] - 1) * strides_[i];
      if (span < 0)
        lo += span;
      else
        hi += span;
      if (lo < 0 || hi >= storage_->num_elements())
        throw std::out_of_range("view extent");
    }
  }
  auto storage() const { return storage_; }
  DType dtype() const { return storage_->dtype(); }
  int64_t offset() const { return offset_; }
  const auto &strides() const {
    return strides_.empty() ? shape_.strides() : strides_;
  }
  const Shape &shape() const noexcept { return shape_; }
  MetalBuffer &buffer() const noexcept { return *storage_; }
  Tensor reshape(Shape shape) const {
    if (shape.numel() != shape_.numel() || strides() != shape_.strides())
      throw std::invalid_argument("not a contiguous reshape");
    auto steps = shape.strides();
    return Tensor(storage_, std::move(shape), std::move(steps), offset_);
  }

private:
  std::shared_ptr<MetalBuffer> storage_;
  Shape shape_;
  std::vector<int64_t> strides_;
  int64_t offset_ = 0;
};
} // namespace metalsci

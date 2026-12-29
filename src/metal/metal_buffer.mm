#import <Metal/Metal.h>

#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace metalsci {

struct MetalBuffer::Impl {
  id<MTLBuffer> buffer;
  std::vector<int64_t> shape;
  DType dtype{};
  int64_t num_elements = 0;
  size_t size_bytes = 0;
};

namespace {
std::mutex accounting;
MemoryStats totals{};
} // namespace
MemoryStats buffer_stats(bool reset_peak) {
  std::lock_guard guard(accounting);
  if (reset_peak)
    totals.peak_bytes = totals.bytes;
  return totals;
}
MetalBuffer::MetalBuffer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {
  std::lock_guard guard(accounting);
  totals.bytes += size_bytes();
  totals.peak_bytes = std::max(totals.peak_bytes, totals.bytes);
  ++totals.buffers;
}
MetalBuffer::~MetalBuffer() {
  std::lock_guard guard(accounting);
  totals.bytes -= size_bytes();
  --totals.buffers;
}

void *MetalBuffer::contents() { return impl_->buffer.contents; }
const void *MetalBuffer::contents() const { return impl_->buffer.contents; }
size_t MetalBuffer::size_bytes() const { return impl_->size_bytes; }
int64_t MetalBuffer::num_elements() const { return impl_->num_elements; }
DType MetalBuffer::dtype() const { return impl_->dtype; }
const std::vector<int64_t> &MetalBuffer::shape() const { return impl_->shape; }
void *MetalBuffer::mtl_handle() const { return (__bridge void *)impl_->buffer; }

static int64_t elem_count(const std::vector<int64_t> &shape) {
  int64_t n = 1;
  for (int64_t d : shape) {
    if (d < 0 || (d && n > INT64_MAX / d))
      throw std::invalid_argument("invalid buffer dimensions");
    n *= d;
  }
  return n; // empty shape -> scalar (n == 1)
}

// --- MetalContext buffer factories (defined here for access to Impl) ---

std::shared_ptr<MetalBuffer> MetalContext::alloc(std::vector<int64_t> shape,
                                                 DType dt) {
  auto impl = std::make_unique<MetalBuffer::Impl>();
  impl->shape = std::move(shape);
  impl->dtype = dt;
  impl->num_elements = elem_count(impl->shape);
  if (!dtype_size(dt) ||
      uint64_t(impl->num_elements) > SIZE_MAX / dtype_size(dt))
    throw std::invalid_argument("invalid buffer byte count");
  impl->size_bytes = static_cast<size_t>(impl->num_elements) * dtype_size(dt);

  id<MTLDevice> dev = (__bridge id<MTLDevice>)device_handle();
  impl->buffer = [dev newBufferWithLength:std::max<size_t>(impl->size_bytes, 1)
                                  options:MTLResourceStorageModeShared];
  if (!impl->buffer)
    throw std::runtime_error("Failed to allocate MTLBuffer");

  return std::shared_ptr<MetalBuffer>(new MetalBuffer(std::move(impl)));
}

std::shared_ptr<MetalBuffer> MetalContext::from_host(const void *data,
                                                     std::vector<int64_t> shape,
                                                     DType dt) {
  auto buf = alloc(std::move(shape), dt);
  if (buf->size_bytes()) {
    if (!data)
      throw std::invalid_argument("missing host data");
    std::memcpy(buf->contents(), data, buf->size_bytes());
  }
  return buf;
}

} // namespace metalsci

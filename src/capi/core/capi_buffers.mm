#include "metalsci/capi/metal_capi.h"
#include "../buffer_handle.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/core/workspace.h"
#include <cstring>
#include <string>

using namespace metalsci;

int metal_memory_stats(uint64_t* out, int reset_peak) {
  if (!out) return 2;
  try {
    auto stats = buffer_stats(reset_peak != 0);
    out[0] = stats.bytes;
    out[1] = stats.peak_bytes;
    out[2] = stats.buffers;
    out[3] = workspace().cached_bytes();
    out[4] = workspace().hits();
    return 0;
  } catch (...) { return 1; }
}
int metal_workspace_clear(void) {
  try { workspace().clear(); return 0; } catch (...) { return 1; }
}

const char* metal_device_name(void) {
  try {
    static const std::string name = MetalContext::instance().device_name();
    return name.c_str();
  } catch (...) { return "unknown"; }
}

// --- GPU-resident buffers -----------------------------------------------------

using PoolHandle = std::shared_ptr<StoragePool>;
metal_pool_t metal_pool_create(uint64_t limit) {
  try { return new PoolHandle(std::make_shared<StoragePool>(limit)); }
  catch (...) { return nullptr; }
}
metal_buffer_t metal_pool_allocate(metal_pool_t pool, int64_t elements) {
  if (!pool) return nullptr;
  try { return new BufferHandle((*static_cast<PoolHandle*>(pool))->acquire(elements)); }
  catch (...) { return nullptr; }
}
uint64_t metal_pool_stats(metal_pool_t pool, int hits) {
  if (!pool) return 0;
  try {
    auto& owner = *static_cast<PoolHandle*>(pool);
    return hits ? owner->hits() : owner->cached_bytes();
  } catch (...) { return 0; }
}
void metal_pool_close(metal_pool_t pool) {
  if (!pool) return;
  std::unique_ptr<PoolHandle> owner(static_cast<PoolHandle*>(pool));
  try { (*owner)->close(); } catch (...) {}
}

metal_buffer_t metal_buffer_alloc(int64_t nelem_f32) {
  try {
    auto buf = MetalContext::instance().alloc({nelem_f32}, DType::F32);
    return new BufferHandle(std::move(buf));
  } catch (...) {
    return nullptr;
  }
}

void metal_buffer_upload(metal_buffer_t h, const float* src, int64_t nelem_f32) {
  if (!h || !src || nelem_f32 <= 0) return;
  auto& buf = *static_cast<BufferHandle*>(h);
  if (!buf || buf->dtype()!=DType::F32 || nelem_f32>buf->num_elements()) return;
  std::memcpy(buf->contents(), src, sizeof(float) * static_cast<size_t>(nelem_f32));
}

void metal_buffer_download(metal_buffer_t h, float* dst, int64_t nelem_f32) {
  if (!h || !dst || nelem_f32 <= 0) return;
  auto& buf = *static_cast<BufferHandle*>(h);
  if (!buf || buf->dtype()!=DType::F32 || nelem_f32>buf->num_elements()) return;
  std::memcpy(dst, buf->contents(), sizeof(float) * static_cast<size_t>(nelem_f32));
}

void metal_buffer_free(metal_buffer_t h) {
  delete static_cast<BufferHandle*>(h);
}

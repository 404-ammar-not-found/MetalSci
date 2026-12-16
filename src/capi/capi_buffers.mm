#include "metalsci/capi/metal_capi.h"
#include "buffer_handle.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/metal_context.h"
#include <cstring>
#include <string>

using namespace metalsci;

const char* metal_device_name(void) {
  static std::string name;
  try {
    name = MetalContext::instance().device_name();
  } catch (...) {
    name = "unknown";
  }
  return name.c_str();
}

// --- GPU-resident buffers -----------------------------------------------------

metal_buffer_t metal_buffer_alloc(int64_t nelem_f32) {
  try {
    auto buf = MetalContext::instance().alloc({nelem_f32}, DType::F32);
    return new BufferHandle(std::move(buf));
  } catch (...) {
    return nullptr;
  }
}

void metal_buffer_upload(metal_buffer_t h, const float* src, int64_t nelem_f32) {
  if (!h) return;
  auto& buf = *static_cast<BufferHandle*>(h);
  std::memcpy(buf->contents(), src, sizeof(float) * static_cast<size_t>(nelem_f32));
}

void metal_buffer_download(metal_buffer_t h, float* dst, int64_t nelem_f32) {
  if (!h) return;
  auto& buf = *static_cast<BufferHandle*>(h);
  std::memcpy(dst, buf->contents(), sizeof(float) * static_cast<size_t>(nelem_f32));
}

void metal_buffer_free(metal_buffer_t h) {
  delete static_cast<BufferHandle*>(h);
}

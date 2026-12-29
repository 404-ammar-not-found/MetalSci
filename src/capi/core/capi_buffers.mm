#include "../buffer_handle.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/dtype.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/runtime/dispatcher.h"
#include <cstring>
#include <stdexcept>
#include <string>

using namespace metalsci;

int metal_memory_stats(uint64_t *out, int reset_peak) {
  metalsci::capi::clear_last_error();
  if (!out)
    return 2;
  try {
    auto stats = buffer_stats(reset_peak != 0);
    out[0] = stats.bytes;
    out[1] = stats.peak_bytes;
    out[2] = stats.buffers;
    out[3] = workspace().cached_bytes();
    out[4] = workspace().hits();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_workspace_clear(void) {
  metalsci::capi::clear_last_error();
  try {
    workspace().clear();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

const char *metal_last_error(void) {
  return metalsci::capi::last_error().c_str();
}

const char *metal_device_name(void) {
  metalsci::capi::clear_last_error();
  try {
    static const std::string name = MetalContext::instance().device_name();
    return name.c_str();
  } catch (const std::exception &e) {
    return metalsci::capi::fail("unknown", e.what());
  } catch (...) {
    return metalsci::capi::fail("unknown", "unknown error");
  }
}

// --- GPU-resident buffers
// -----------------------------------------------------

using PoolHandle = std::shared_ptr<StoragePool>;
metal_pool_t metal_pool_create(uint64_t limit) {
  metalsci::capi::clear_last_error();
  try {
    return new PoolHandle(std::make_shared<StoragePool>(limit));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
metal_buffer_t metal_pool_allocate(metal_pool_t pool, int64_t elements) {
  metalsci::capi::clear_last_error();
  if (!pool)
    return nullptr;
  try {
    return new BufferHandle(
        (*static_cast<PoolHandle *>(pool))->acquire(elements));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
uint64_t metal_pool_stats(metal_pool_t pool, int hits) {
  metalsci::capi::clear_last_error();
  if (!pool)
    return 0;
  try {
    auto &owner = *static_cast<PoolHandle *>(pool);
    return hits ? owner->hits() : owner->cached_bytes();
  } catch (const std::exception &e) {
    return metalsci::capi::fail(0, e.what());
  } catch (...) {
    return metalsci::capi::fail(0, "unknown error");
  }
}
void metal_pool_close(metal_pool_t pool) {
  if (!pool)
    return;
  std::unique_ptr<PoolHandle> owner(static_cast<PoolHandle *>(pool));
  try {
    (*owner)->close();
  } catch (...) { // releasing must not disturb metal_last_error()
  }
}

metal_buffer_t metal_i32_alloc(int64_t n) {
  metalsci::capi::clear_last_error();
  if (n < 1 || n > UINT32_MAX)
    return nullptr;
  try {
    return new BufferHandle(MetalContext::instance().alloc({n}, DType::I32));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void *metal_i64_alloc(int64_t n) {
  metalsci::capi::clear_last_error();
  if (n < 1 || n > UINT32_MAX)
    return nullptr;
  try {
    return new BufferHandle(MetalContext::instance().alloc({n}, DType::I64));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
static int integer_transfer(void *h, void *data, int64_t n, int upload,
                            DType type) {
  if (!h || !data || n < 1 || n > UINT32_MAX || (upload != 0 && upload != 1))
    return 2;
  try {
    auto &buf = **static_cast<BufferHandle *>(h);
    if (buf.dtype() != type || n != buf.num_elements())
      return 2;
    if (upload)
      std::memcpy(buf.contents(), data, n * dtype_size(type));
    else
      std::memcpy(data, buf.contents(), n * dtype_size(type));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_i32_transfer(void *h, int32_t *data, int64_t n, int upload) {
  metalsci::capi::clear_last_error();
  return integer_transfer(h, data, n, upload, DType::I32);
}
int metal_i64_transfer(void *h, int64_t *data, int64_t n, int upload) {
  metalsci::capi::clear_last_error();
  return integer_transfer(h, data, n, upload, DType::I64);
}
int metal_i32_broadcast(int op, void *a, int na, const int64_t *da, void *b,
                        int nb, const int64_t *db, void *out) {
  metalsci::capi::clear_last_error();
  if (!a || !b || !out || !da || !db || na < 1 || nb < 1 || na > 16 || nb > 16)
    return 2;
  try {
    auto &x = **static_cast<BufferHandle *>(a);
    if (x.dtype() != DType::I32)
      return 2;
    int rank = na > nb ? na : nb;
    int64_t left[16], right[16];
    for (int i = 0; i < rank; ++i) {
      left[i] = i < rank - na ? 1 : da[i + na - rank];
      right[i] = i < rank - nb ? 1 : db[i + nb - rank];
    }
    Dispatcher d(MetalContext::instance());
    broadcast_into(arithmetic(), d, op, x, **static_cast<BufferHandle *>(b),
                   **static_cast<BufferHandle *>(out), rank, left, right);
    d.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_index_range(void *out) {
  metalsci::capi::clear_last_error();
  if (!out)
    return 2;
  try {
    index_range(**static_cast<BufferHandle *>(out));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_assign_indices(void *x, void *ids, void *values) {
  metalsci::capi::clear_last_error();
  if (!x || !ids || !values)
    return 2;
  try {
    assign_indices(**static_cast<BufferHandle *>(x),
                   **static_cast<BufferHandle *>(ids),
                   **static_cast<BufferHandle *>(values));
    return 0;
  } catch (const std::out_of_range &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_normalise_indices(void *ids, void *out, int64_t width) {
  metalsci::capi::clear_last_error();
  if (!ids || !out)
    return 2;
  try {
    normalise_indices(**static_cast<BufferHandle *>(ids),
                      **static_cast<BufferHandle *>(out), width);
    return 0;
  } catch (const std::out_of_range &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void *metal_select_rows(void *x, void *ids, int64_t width, int64_t inner,
                        int64_t *count) {
  metalsci::capi::clear_last_error();
  if (!count)
    return nullptr;
  *count = 0;
  if (!x || !ids)
    return nullptr;
  try {
    auto out = select_rows(**static_cast<BufferHandle *>(x),
                           **static_cast<BufferHandle *>(ids), width, inner);
    auto handle = new BufferHandle(out);
    *count = out->num_elements();
    return handle;
  } catch (const std::out_of_range &e) {
    *count = -1;
    return metalsci::capi::fail(nullptr, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}

void *metal_packed_alloc(int64_t n, int kind) {
  metalsci::capi::clear_last_error();
  if (n < 1 || n > UINT32_MAX || (kind != 0 && kind != 1))
    return nullptr;
  try {
    return new BufferHandle(
        MetalContext::instance().alloc({n}, kind ? DType::BF16 : DType::F16));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}

void *metal_mask_alloc(int64_t n) {
  metalsci::capi::clear_last_error();
  if (n < 1 || n > UINT32_MAX)
    return nullptr;
  try {
    return new BufferHandle(MetalContext::instance().alloc({n}, DType::Bool));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}

int metal_mask_download(void *mask, uint8_t *out, int64_t n) {
  metalsci::capi::clear_last_error();
  if (!mask || !out || n < 1 || n > UINT32_MAX)
    return 2;
  try {
    auto &buf = **static_cast<BufferHandle *>(mask);
    if (buf.dtype() != DType::Bool || n != buf.num_elements())
      return 2;
    std::memcpy(out, buf.contents(), n);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

static MetalBuffer *operand(void *h) {
  return h ? static_cast<BufferHandle *>(h)->get() : nullptr;
}

int metal_compare_f32(int op, void *a, void *b, float scalar, void *out) {
  metalsci::capi::clear_last_error();
  if (!a || !out)
    return 2;
  try {
    Dispatcher d(MetalContext::instance());
    compare_into(d, op, *operand(a), operand(b), scalar, *operand(out));
    d.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_where_f32(void *mask, void *a, void *b, float yes, float no,
                    void *out) {
  metalsci::capi::clear_last_error();
  if (!mask || !out)
    return 2;
  try {
    Dispatcher d(MetalContext::instance());
    where_into(d, *operand(mask), operand(a), operand(b), yes, no,
               *operand(out));
    d.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_i32_apply(int op, void *a, void *b, void *out, int32_t scalar,
                    int first) {
  metalsci::capi::clear_last_error();
  if (!a || !out || (first != 0 && first != 1))
    return 2;
  try {
    Dispatcher d(MetalContext::instance());
    integer_into(d, op, **static_cast<BufferHandle *>(a), operand(b),
                 **static_cast<BufferHandle *>(out), scalar, first);
    d.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

metal_buffer_t metal_buffer_alloc(int64_t nelem_f32) {
  metalsci::capi::clear_last_error();
  try {
    auto buf = MetalContext::instance().alloc({nelem_f32}, DType::F32);
    return new BufferHandle(std::move(buf));
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}

void metal_buffer_upload(metal_buffer_t h, const float *src,
                         int64_t nelem_f32) {
  metalsci::capi::clear_last_error();
  if (!h || !src || nelem_f32 <= 0)
    return;
  auto &buf = *static_cast<BufferHandle *>(h);
  if (!buf || buf->dtype() != DType::F32 || nelem_f32 > buf->num_elements())
    return;
  std::memcpy(buf->contents(), src,
              sizeof(float) * static_cast<size_t>(nelem_f32));
}

void metal_buffer_download(metal_buffer_t h, float *dst, int64_t nelem_f32) {
  metalsci::capi::clear_last_error();
  if (!h || !dst || nelem_f32 <= 0)
    return;
  auto &buf = *static_cast<BufferHandle *>(h);
  if (!buf || buf->dtype() != DType::F32 || nelem_f32 > buf->num_elements())
    return;
  std::memcpy(dst, buf->contents(),
              sizeof(float) * static_cast<size_t>(nelem_f32));
}

void metal_buffer_free(metal_buffer_t h) {
  delete static_cast<BufferHandle *>(h);
}

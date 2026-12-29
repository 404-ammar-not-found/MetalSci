#include "../../ops/linalg/mps_submit.h"
#include "../buffer_handle.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi_async.h"
#include "metalsci/metal/metal_context.h"

#include <cstdio>
#include <exception>

using namespace metalsci;

namespace {
int fail(char *error, int capacity, const char *message) {
  if (error && capacity > 0)
    std::snprintf(error, capacity, "%s", message);
  return -1;
}

// Check against actual capacity without overflowing rows * cols *
// sizeof(float).
bool fits(const MetalBuffer &buf, int64_t rows, int64_t cols) {
  return rows > 0 && cols > 0 &&
         static_cast<size_t>(rows) <= buf.size_bytes() / sizeof(float) / cols;
}

int status(metal_job_t job, bool wait, char *error, int capacity) {
  @autoreleasepool {
    try {
      if (!job)
        return fail(error, capacity, "null Metal job");
      id<MTLCommandBuffer> cmd = (__bridge id<MTLCommandBuffer>)job;
      if (wait)
        [cmd waitUntilCompleted];
      switch (cmd.status) {
      case MTLCommandBufferStatusCompleted:
        return 1;
      case MTLCommandBufferStatusError: {
        NSString *detail =
            cmd.error.localizedDescription ?: @"Metal command failed";
        return fail(error, capacity, detail.UTF8String);
      }
      default:
        return wait ? fail(error, capacity, "Metal wait did not complete") : 0;
      }
    } catch (const std::exception &e) {
      return metalsci::capi::fail(
          fail(error, capacity, "Metal completion check failed"), e.what());
    } catch (...) {
      return metalsci::capi::fail(
          fail(error, capacity, "Metal completion check failed"),
          "unknown error");
    }
  }
}
} // namespace

metal_job_t metal_mps_matmul_submit(metal_buffer_t A, metal_buffer_t B,
                                    metal_buffer_t C, int64_t M, int64_t K,
                                    int64_t N, char *error, int capacity) {
  metalsci::capi::clear_last_error();
  @autoreleasepool {
    try {
      if (!A || !B || !C || C == A || C == B) {
        fail(error, capacity, "null buffer or aliased MPS output");
        return nullptr;
      }
      auto &a = **static_cast<BufferHandle *>(A);
      auto &b = **static_cast<BufferHandle *>(B);
      auto &c = **static_cast<BufferHandle *>(C);
      if (!fits(a, M, K) || !fits(b, K, N) || !fits(c, M, N)) {
        fail(error, capacity,
             "invalid dimensions or insufficient buffer capacity");
        return nullptr;
      }
      auto cmd = submit_mps_matmul(MetalContext::instance(), a, b, c, M, K, N);
      // The queue independently owns the command until completion. No callback
      // points at the job handle or Python objects, including during teardown.
      return (__bridge_retained void *)cmd;
    } catch (const std::exception &e) {
      fail(error, capacity, e.what());
    } catch (...) {
      fail(error, capacity, "MPS submission failed");
    }
    return nullptr;
  }
}

int metal_job_poll(metal_job_t job, char *error, int capacity) {
  metalsci::capi::clear_last_error();
  return status(job, false, error, capacity);
}

int metal_job_wait(metal_job_t job, char *error, int capacity) {
  metalsci::capi::clear_last_error();
  return status(job, true, error, capacity);
}

void metal_job_free(metal_job_t job) {
  @autoreleasepool {
    (void)(__bridge_transfer id<MTLCommandBuffer>)job;
  }
}

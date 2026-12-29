#pragma once
#include "metalsci/capi/metal_capi.h"

#ifdef __cplusplus
extern "C" {
#endif

// Owned reference to a committed Metal command. Free exactly once.
typedef void *metal_job_t;

// Resident f32, row-major, positive dimensions, no output alias. Handles must
// stay live during submission but may be freed immediately after it returns.
// Do not access shared bytes from the CPU until all relevant jobs finish.
// Returns NULL on failure. Optional error buffers receive a terminated message
// on failure if capacity is positive (capacity in bytes, including NUL).
metal_job_t metal_mps_matmul_submit(metal_buffer_t A, metal_buffer_t B,
                                    metal_buffer_t C, int64_t M, int64_t K,
                                    int64_t N, char *error, int capacity);

// Repeatable: 0 pending (poll only), 1 completed successfully, -1 error.
int metal_job_poll(metal_job_t job, char *error, int capacity);
int metal_job_wait(metal_job_t job, char *error, int capacity);
// Does not wait or cancel. Do not race release with poll or wait.
void metal_job_free(metal_job_t job);

#ifdef __cplusplus
}
#endif

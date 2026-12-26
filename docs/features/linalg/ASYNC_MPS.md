# Asynchronous resident MPS matmul

Waiting after every small resident product leaves the GPU idle between Python
calls. Submit several products first and wait before reading their results:

```python
import numpy as np
import metalsci as ms

n = 256
a = ms.DeviceBuffer.from_numpy(np.eye(n, dtype=np.float32))
b = ms.DeviceBuffer.from_numpy(np.ones((n, n), dtype=np.float32))
outputs = [ms.DeviceBuffer(n * n) for _ in range(8)]
jobs = [ms.matmul_resident_mps_async(a, b, c, n, n, n) for c in outputs]
a.free()  # safe after all submissions using this handle have returned
b.free()
for job, c in zip(jobs, outputs):
    job.wait()
    job.close()
    np.testing.assert_array_equal(c.download((n, n)), 1.0)
```

`matmul_resident_mps_async(A, B, C, M, K, N)` uses contiguous row-major
f32 buffers of at least M×K, K×N and M×N elements. Dimensions must be positive;
C must not alias A or B. There is no CPU fallback. The existing synchronous
API still waits. Both paths encode the same MPS multiplication (alpha=1,
beta=0); only submission and synchronization differ. This does not introduce a
new reproducibility guarantee for MPS across hardware or OS releases.

- Each job is a committed, retaining `MTLCommandBuffer` on the existing queue,
  not a worker thread. Metal owns the encoded resources through completion.
  Commands can consume earlier outputs on that queue without a host wait.
- `done()` polls; `wait()` blocks and can be called repeatedly. Both raise
  `RuntimeError` on command failure. Check **each** job: waiting on a later
  consumer does not report a producer's error. `close()` or garbage collection
  releases only the observation handle, without cancelling or waiting.
- Shared memory has **no implicit host synchronization**. Wait for all uses
  before overwriting buffers and all writers before downloading. Don't race
  handle release against submission. Freeing a buffer after submission is safe
  but removes the ability to download it through that handle.
- Encoding, first-use initialization and Metal queue backpressure can take
  host time. Bound the number of outstanding jobs; there is no promise that a
  command will still be pending on return. This is not an asyncio awaitable.

## Measurements

Apple M4 Pro, sequential benchmarks, medians of seven warmed batches in
µs/product, excluding transfers and buffer allocation. Speedup uses **all
waits and job releases**, not just submission. The benchmark checks each
asynchronous output bit-for-bit against blocking MPS before timing.

| Square N | Depth | Blocking | Submit only | Async incl. waits | Speedup |
|---:|---:|---:|---:|---:|---:|
| 256 | 32 | 184.59 | 44.80 | 48.24 | 3.83× |
| 1024 | 8 | 573.60 | 48.51 | 413.82 | 1.39× |

```sh
python benchmarks/linalg/bench_async_mps.py
python benchmarks/linalg/bench_async_mps.py --n 1024 --depth 8
METALSCI_PERF=1 python -m pytest tests/python/linalg/test_async_mps.py
```

The pending-command observation is a scheduling-dependent perf test. Ordinary
correctness tests exercise explicit early frees, discarded jobs, chained work,
128 outstanding handles, reverse waits, status errors and invalid arguments.

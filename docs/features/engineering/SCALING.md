# Standalone plans, grouped reductions and scientific workloads

The question for this phase was whether moving scheduling below the language
boundary helps a **completed** calculation. On the M4 Pro, avoiding redundant
scans was the largest win. GPU execution did not generally beat CPU libraries.

## Native graph ownership

[Plan](../../../include/metalsci/graph/plan.h), [FFTPlan](../../../include/metalsci/ops/fft.h),
[CSR](../../../include/metalsci/ops/sparse.h) and [resident e-means](../../../include/metalsci/ops/emeans.h)
are part of the C++17 `metal_rt` target. Consumers link `metal_rt`, not the
Python dylib. The direct [test](../../../tests/cpp/core/native_test.cpp) runs
without Python or C handles. For example, with `Storage` arguments `x` and `y`
(shared pointers to distinct, equal-sized float32 `MetalBuffer`s):

```cpp
#include "metalsci/graph/plan.h"
#include "metalsci/core/contracts.h"

void negate(metalsci::graph::Storage x, metalsci::graph::Storage y) {
  metalsci::graph::Node n{{x, nullptr, y, metalsci::ops::neg.code}};
  metalsci::graph::Plan plan({n});
  plan.submit()->wait();
}
```

The C bridge decodes handles into typed shared ownership and translates errors.
[Slot assignment, broadcast dimensions, frozen replay and recurrence](../../../src/graph/plan.cpp)
are independent of that adapter. Native library layers are checked for direct
includes of the C or Python bindings. This is not a complete transitive include
audit. The radix-2 FFT, array and SPD correction schedules now live in the
standalone native library. Some older operation-specific adapters still own dispatch.

`Plan::expression` treats only the last result as observable. Its backwards
walk kills definitions on writes, including recycled physical slots. It can
fold `abs(-u)` and turn an adjacent single-use full transpose into an MPS flag.
Python also performs these two rewrites on logical values before slot
assignment; the native pass alone does not reclaim physical allocations. `optimize=False` keeps the control path;
`fusion='off'` retains Python CSE only. Explicit `Graph` writes are never removed.

## Replacement inputs and completion

```python
import metalsci as ms

x = ms.ones((32, 8))
with ms.compile_graph(lambda a: a.T @ a, x) as gram:
    product = gram.execute()
    with ms.compile_graph(lambda p: p.mean(1), product) as reduce:
        first = gram.submit(x * 2)
        second = reduce.submit(after=first)
        assert second.wait().sum() == 1024
        first.wait()  # acknowledge completion before reusing gram's output
        assert gram.execute().sum() == 2048  # original bindings restored
```

- `execute(*inputs)` and `submit(*inputs)` substitute all positional inputs of
  a compiled expression for **one call**. The original wrappers must be live.
  Repeated example storage can receive independent positional bindings. No shape changes, retracing,
  alias with a destination, automatic transfer or replacement of explicit writes.
  A substituted call copies native descriptors, not the device data.
- `submit` commits before returning. The single ordered Metal queue supplies
  ordering; `after` also retains the dependency and propagates its failure.
  There is no promise of simultaneous GPU execution or cross-queue scheduling.
  Independent graphs can be queued without an intermediate host wait.
- Each event owns the submitted storage until completion. `wait()` is repeatable
  and returns the same destination, not a snapshot. The last native event owner
  waits on destruction. Wait explicitly for error reporting. Do not read, close,
  overwrite or recycle a result while GPU users are outstanding. On execution
  failure discard the affected outputs. Each graph permits one outstanding job.

## Stable tiled groups and clustering

`segment_sum`, `scatter_add` and `histogram` accept `tiled=True`. The default
scan is unchanged. [Parallel tiles](../../../kernels/core/buckets.metal) count
labels, prefix their private tables and reverse-scatter row numbers in stable
order. Each output lane then visits only its rows, tile by tile, preserving
compensated summation order. For n rows, k groups and t = ceil(n/max(256,k))
tiles, scratch is n + t(k+1) 32-bit words. This is not an unordered atomic sum.
Very skewed distributions or large k can still have limited parallelism.

[Resident e-means](../cluster/EMEANS.md) uses the same grouping by original
row ID with a permutation-aware batch traversal. Four-query centroid tiles for
large batches retain the original feature order. `gpu_shuffle=True` uses a
seeded, single-lane Fisher-Yates kernel with rejection sampling. It changes the
random stream; it is not a speed recommendation. Input preparation, initial
sampling and final objective evaluation remain on the host. CPU is the default.

## Scientific storage and algorithms

```python
import numpy as np
import metalsci as ms

samples = ms.ones((3, 15, 16))
plan = ms.fft.FFTPlan(samples.shape, axes=(-2, -1))
spectrum = plan.execute(samples)
restored = ms.fft.ifftn(spectrum, axes=(-2, -1))
np.testing.assert_allclose(restored.numpy(), 1, atol=2e-5)

A = ms.sparse.coo([4, 1, 1, 3], [0, 0, 1, 1], [0, 1, 0, 1], (2, 2))
b = ms.ones(2)
x = ms.sparse.cg(A, b, jacobi=True)
ms.testing.assert_close(A @ x, b, rtol=1e-5, atol=1e-6)
```

- `ms.fft.ComplexTensor` wraps resident float32 pairs. `from_numpy` explicitly
  uploads; `.numpy()` downloads complex64. `fftn` treats a plain Tensor as real,
  including a last dimension of length two. Wrap existing pair data explicitly.
  `FFTPlan.execute(x, out=...)` reuses the plan and a caller-owned destination.
  Mixed-radix stages batch all other dimensions and alternate between the output
  and one pair scratch buffer when needed. Forward is unnormalised, inverse scales
  by each radix. Rank 1–16, at most INT32_MAX logical values. Axes with a prime
  factor above 31 now use [Bluestein convolution](RELIABILITY.md) with additional padding.
  Existing `fft`/`ifft` retain their specialised radix-2 pair ABI and numerics.
- `ms.sparse.CSR(data, indices, indptr, shape)` validates and uploads signed
  int32 indices and float32 data. `coo` groups rows stably on the host first.
  Duplicate entries are retained. Products use ordered f32 FMA, one writer per
  row/column pair. General Tensor storage remains float32. The domain precision
  records in `ms.dtypes` are not automatic casting or generic complex arithmetic.
- `cg` assumes a finite, well-scaled SPD matrix, one RHS, and a zero start. The
  optional Jacobi preconditioner requires a finite positive diagonal. Four work
  vectors plus scalar state are retained across 32-iteration chunks. The stopping
  criterion is the recursive f32 residual norm relative to the initial residual;
  it can drift or under/overflow despite extreme-RHS scaling. Breakdown or exhaustion
  raises `ExecutionError` by default. `return_info=True` reports iteration exhaustion.
  Check the true residual separately for consequential results. Not a substitute
  for the dense accurate residual/refinement APIs.

## Measurements

Apple M4 Pro, warmed calls, 11 alternating repetitions, median ± MAD in µs.
Resident comparisons exclude transfers, include completion and check independent
references. Grouped destinations are preallocated. Clustering is host-to-host.

| Workload | Control | Alternative |
|---|---:|---:|
| 4096×16, 16 groups | scan 1989.67 ± 30.46 | tiled 925.50 ± 170.04 |
| 65536×16, 256 groups | scan 7238.58 ± 9.04 | tiled 564.92 ± 17.58 |
| 512×256 Gram product | materialise 206.33 ± 4.67 | MPS flag 191.62 ± 8.25 |
| Same Gram plan with explicit input binding | original 191.62 ± 8.25 | rebind 199.25 ± 4.08 |
| Independent Gram and increment | blocking 282.50 ± 6.54 | queued 182.08 ± 8.25 |
| Batched 16×48×64 FFT | SciPy 73.75 ± 9.58 | MetalSci 725.67 ± 178.63 |
| 32768-row tridiagonal × 16 columns | SciPy 131.42 ± 4.00 | MetalSci 199.88 ± 2.83 |

SciPy won both new scientific comparisons. Rebinding avoids retracing, but was
not faster than keeping the same bindings. The 1.55× improvement from queueing
two jobs measures fewer host stalls, not proof of concurrent kernel execution.

| Square float32 GEMM | 512 | 2048 |
|---|---:|---:|
| NumPy | 112.04 ± 6.42 | 5340.67 ± 127.62 |
| Accelerate | 119.54 ± 5.88 | 5281.00 ± 97.12 |
| SciPy BLAS | 111.25 ± 4.58 | 5322.46 ± 63.46 |
| JAX CPU | 206.46 ± 11.33 | 5928.75 ± 60.54 |
| PyTorch MPS | 238.17 ± 25.71 | 4197.71 ± 148.50 |
| MLX GPU | 246.38 ± 26.04 | 3930.83 ± 152.21 |
| MetalSci MPS | 311.29 ± 36.46 | 4165.67 ± 84.25 |

Clustering on 4096×32 standard normal training rows and 1024 held-out rows,
32 centroids, shared seed and initial row sample. Three epochs or an iteration
cap of three, batch 512 where applicable. Squared Euclidean distance per sample
was recomputed from centers outside timing. These algorithms differ in precision,
update rules and effective work. One seed is not a time-to-quality study.

| Implementation | µs | Train | Held-out |
|---|---:|---:|---:|
| Native CPU EMA | 4631 ± 16 | 26.744 | 27.856 |
| Hybrid EMA | 8208 ± 195 | 26.744 | 27.856 |
| Resident EMA | 7294 ± 29 | 26.733 | 27.735 |
| Resident EMA with device permutation | 9588 ± 253 | 26.736 | 27.730 |
| scikit-learn Lloyd | 2026 ± 100 | 27.187 | 27.808 |
| scikit-learn MiniBatchKMeans | 7719 ± 1110 | 27.353 | 27.919 |

```bash
cmake --build build
ctest --test-dir build -R NativeStandaloneGraph --output-on-failure
.venv/bin/python -m pytest tests/python/core/test_execution.py tests/python/cluster/test_device_order.py tests/python/signal/test_fftn.py tests/python/linalg/test_sparse.py
uv run --no-project --python .venv/bin/python --with scikit-learn --with scipy python benchmarks/core/bench_scaling.py --reps 11
for n in 512 2048; do
  uv run --no-project --python .venv/bin/python --with torch python benchmarks/core/bench_compare.py --size "$n" --reps 11
done
```

Optional competitors require their own framework installations. No backend
routing threshold, release compiler flag or numerical tolerance was changed.

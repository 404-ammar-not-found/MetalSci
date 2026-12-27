# Mixed resident graphs and scientific operations

A small MPS product followed by a broadcast and a mean normally waits three
separate times. Record the same operations with explicit destinations to wait
once. Recording does not compute results.

```python
import metalsci as ms

with ms.MemoryPool(8 << 20), ms.Graph() as g:
    x = ms.ones((128, 64))
    weight = ms.eye(64)
    bias = ms.ones(64)
    product = g.matmul(x, weight, out=ms.empty(x.shape))
    y = g.pointwise('add', product, bias, out=ms.empty(x.shape))
    result = g.reduce(y, -1, mean=True, out=ms.empty(128))
    assert g.execute() is result
    assert result.sum() == 256
```

[Native planning](../engineering/PLANS.md) covers frozen storage ownership,
slot assignment, the shared scratch cache, and recording variance, uniform
trapezoids or fractional-index interpolation in a graph.

## Execution and storage contracts

- `Graph` is an ordered list of 1–1024 writes, not a tracer. Multiple consumers
  can read the same intermediate. A node cannot overwrite its own inputs. Write
  before reading; later nodes see earlier writes. The first replay freezes the
  graph. Modify input contents, not handles, between replays. Replaying returns
  the last output; earlier outputs are also accessible. Callers must not mutate
  shared storage concurrently. A graph serializes its own replays.
- Each execution pins the live storage leases, then issues one native call. The
  dispatcher ends compute encoding before MPS and resumes on the same command
  buffer afterwards. Metal tracks hazards. Encoding failures discard the entire
  unsubmitted batch; on GPU failure discard outputs. No implicit CPU fallback,
  command-buffer caching or automatic fusion of explicit writes. Use
  [submit and wait](../engineering/SCALING.md) for asynchronous execution.
- `MemoryPool(max_bytes)` is an optional context-local cache of exact-size
  idle float32 Tensor buffers. The limit is not a cap on live allocations or
  native scratch. `cached_bytes` and `hits` expose idle capacity and reuse.
  Exit drops idle allocations; live tensors remain usable. Freed bytes are not
  zeroed: `empty` must be overwritten before reading. Direct `DeviceBuffer`
  allocations and async jobs do not use the cache.
- `x[::-1, 1::2]`, `x.permute(1, 0)` and `x.view().T` create read-only layouts
  without copying. Strides are in elements. Basic slices and integer indices
  support negative values; no empty axes or rank above 16. Dense tensors also
  support [integer gathers and mask selection](COMPILATION.md#strides-and-manipulation)
  as separate operations that allocate results.
  A fully indexed element keeps shape `(1,)`. `v.contiguous(out=...)` gathers
  on GPU for dense consumers; `v.numpy()` explicitly gathers and downloads.
  `Tensor.T` still produces an independent contiguous copy. Closing an owner
  does not invalidate sibling views or recycle storage they retain.

## Reduction order and fusion

`x.sum(axis, parallel=True)` and `x.mean(axis, parallel=True)` assign a 256-thread
workgroup to each output. Each lane accumulates a compensated pair. A fixed tree
merges both limbs. This changes addition order, not the default serial path.
Neither mode is the permutation-invariant whole-buffer reproducible sum.

`ms.squared_sum(x, axis, average=False, parallel=True)` squares in the reduction
kernel, avoiding a full-sized intermediate write and read. In `Graph.reduce`
use `square=True` and optionally `mean=True`. This does not extend float32 range.
The split and fused versions are compared bitwise at the same reduction order.

## M4 Pro measurements

31 alternating samples per compute path, median ± MAD in µs. Allocations are
separately warmed allocation/close loops, not end-to-end expression times.

| Work | Control | Alternative |
|---|---:|---:|
| 128×64 @ 64×64, bias, row mean | eager 497.08 ± 32.08 | graph 215.58 ± 12.42 |
| 8×131072 fused row squared sum | serial 11228.92 ± 282.00 | parallel 266.50 ± 20.08 |
| 8×131072 parallel row squared sum | split 249.17 ± 8.12 | fused 266.50 ± 20.08 |
| 1024×8192 parallel row squared sum | split 529.62 ± 8.50 | fused 268.92 ± 4.50 |
| 4 MiB empty allocation and release | fresh 7.46 ± 1.00 | cached 1.25 ± 0.04 |

Fusion did **not** consistently improve the few-row workload. It removes 64 MiB
of logical intermediate traffic in the larger case. These results do not justify
an automatic threshold across devices. Small reductions may not amortize barriers.

## Resident science

- `ms.linalg.solve_triangular(A, b, upper=False, transpose=False)` expects a
  nonsingular triangular matrix and a vector or column-stacked RHS. Only the
  specified triangle is read. There is no singularity check. One thread solves
  each RHS; this targets modest systems, not large dense throughput.
- `ms.linalg.solve_spd(A, b, steps=2)` factors the lower triangle once, solves
  twice per correction and returns a float32 vector. Supply a symmetric positive
  definite matrix; `residual(A, x, b)` reads the full matrix, accumulating products
  and `b-Ax` with the existing four-limb transforms before rounding to float32.
  These are fixed corrections (0–32), not a convergence test or range extension.
  In the seeded 24×24 test the initial relative forward error exceeds 1e-6 and
  the corrected error is below 1e-7. Difficult systems may stagnate or diverge.
  For checked float64 refinement use [the host driver](../linalg/REFINED_SOLVE.md).
- `ms.linalg.norm(x)` returns a one-element flattened Euclidean norm. A scaled
  two-pass sum avoids directly squaring numbers such as 1e25. The serial kernel
  prioritizes range over throughput. `ms.variance(x, axis, ddof=0)` uses centered
  squares; `ms.covariance(x, ddof=1)` treats rows as observations and uses MPS.
- `ms.trapezoid(y, dx=1., axis=-1)` integrates uniform samples with at least
  two points. `ms.interp(q, values)` linearly interpolates a vector of at most
  2²⁴ samples at fractional indices, clamping to endpoints and propagating NaN
  queries. For nonuniform grids, parallel dense kernels and automatic graph
  storage see [compiled workflows](COMPILATION.md). These routines return tensors.

```sh
cmake --build build
.venv/bin/python benchmarks/core/bench_graph.py
.venv/bin/python -m pytest tests/python/core/test_graph.py tests/python/linalg/test_resident_dense.py
```

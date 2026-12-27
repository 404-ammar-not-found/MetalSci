# Resident tensors and fixed-shape products

A host call to multiply two matrices may transfer two inputs and one output each time.
For 100 products with unchanged inputs, explicit residency needs two uploads and one
final download instead of 300 full-array transfers. This is a transfer count, not a
claim of a 100× speedup. If the input changes every call, measure the uploads too.

```python
import numpy as np
import metalsci as ms

rng = np.random.default_rng(42)
a = rng.standard_normal((64, 128), dtype=np.float32)
b = rng.standard_normal((128, 32), dtype=np.float32)
plan = ms.linalg.matmul_plan((64, 128, 32))  # M, K, N
with ms.tensor(a) as x, ms.tensor(b) as y, ms.empty((64, 32)) as out:
    print(ms.linalg.explain_matmul(x, y))
    for _ in range(100):
        plan.execute(x, y, out=out)
    result = out.numpy()
np.testing.assert_allclose(result, a.astype(float) @ b.astype(float), atol=1e-4, rtol=1e-5)
```

## Contracts

- For exact integer uploads use `ms.tensor(data, dtype=ms.int32)`. This returns
  [IntTensor](../engineering/EXECUTION.md), with broadcasting for integer arithmetic,
  signed-stride indexing and modular sums, not float32 graph execution.
  `ms.int64` selects dense `LongTensor` storage, with broadcast addition,
  subtraction, multiplication and sums modulo 2⁶⁴. Mixing the two integer
  types widens to int64. Within `with ms.dtypes.promotion():` mixed integer
  and floating arithmetic widens to float32 and may round above 2²⁴.
  Both integer types support signed-stride views, int32 index arrays,
  full masks and indexed writes. Integer division is unsupported.
- `ms.fft.ComplexTensor.from_numpy(z)` creates complex64 pairs. Use `+ - * /`
  with broadcast-compatible complex or float32 tensors or scalars. Use
  `.conj()` for conjugation and `.sum(axis)` for component-wise reduction.
  Matrix multiplication (including equal batches) splits pairs into real
  MPS products and recombines them on Metal. `ms.matmul(a, b, out=z)` accepts
  a disjoint complex destination. The products still allocate intermediates.
- `ms.float16` and `ms.bfloat16` select [packed storage](../engineering/EXECUTION.md#packed-storage)
  with float32 computation. `ms.random.Generator(seed)` samples normal, uniform
  and int32 integer arrays with NumPy PCG64 and one upload per call.
- `ms.tensor(data)` copies real host data into contiguous float32 GPU storage.
  Upload rounds to float32. `ms.empty(shape)` skips the upload; write before
  reading. Shapes are positive by default. `.numpy()` downloads a copy.
- `ms.empty((2, 0, 4), allow_zero=True)` returns a zero-byte `EmptyTensor`.
  It supports basic slices, zero-size reshapes, explicit NumPy conversion and
  additive reductions, transpose, broadcast arithmetic and float32 matrix
  products (rank two or equal-batch rank three). Reducing the only empty
  axis by summation or contracting over zero elements produces resident zeros.
  Means and centred moments of zero samples return NaN. The same opt-in flag
  works for zeros, ones and full. Float32 layouts support stacking, joining,
  padding, comparisons, selection and compiled pointwise arithmetic without a
  zero-sized Metal allocation. Specialised solvers require positive extents.
  No implicit conversion, pickling of native handles or CPU tensors. Basic slicing and
  permutation produce explicit [strided views](GRAPHS.md), not dense tensors.
- `x @ y`, `ms.matmul(x, y)` and `ms.linalg.matmul(x, y)` return a new Tensor.
  `out=` reuses an existing, distinct output. Dense products support matrices and equal-sized batches
  of matrices (rank three, MPS only). For broadcast batches use the [JAX bridge](../linalg/LINALG.md).
- `ms.devices(resident=True)` lists concrete matrix implementations. `auto` and
  `gpu` use MPS for resident products. `metal` selects the tiled kernel. Explicit
  requests never retry on another backend. Host routing remains in the native ABI.
- `explain_matmul` uses shape and device metadata only. A plan retains the selected
  callable and dimensions, not arrays. It validates live operands on every call.
  It does not cache command buffers, fuse kernels or guarantee that native libraries
  allocate no internal scratch space. Eager tensor calls block; for async work see [Graph.submit](../engineering/SCALING.md) or
  [the lower-level job API](../linalg/ASYNC_MPS.md).
- `Tensor.sum()` returns a Python scalar, not a resident tensor. The default is
  [compensated](COMPENSATED_REDUCTIONS.md); `mode="tree"` disables compensation.
  Only `mode="reproducible"` selects the [exact accumulator](../numerics/REPRODUCIBLE_REDUCTIONS.md).
  This guarantee applies to the stored float32 values, not earlier matrix products.
- `close()` is idempotent. A context manager releases the owner's storage reference
  on exit. Don't concurrently write the same output. Public contract errors are
  in `ms.errors`; native and optional integration APIs retain their own exceptions.

## Tensor building blocks

~~~python
import metalsci as ms

x = ms.eye(3, 4)
y = (2 * x - 1).reshape(2, -1)   # shape (2, 6); reshape shares storage
z = ms.empty((6, 2))
ms.transpose(y, out=z)            # materialized GPU transpose, like y.T
print(ms.abs(z).sum())            # 12.0
~~~

| Operation | Contract |
|---|---|
| `zeros(shape)`, `ones(shape)`, `full(shape, value)`, `eye(n, m=None)` | GPU fill except int64 (host upload); `empty` skips the fill. |
| `x.reshape(2, -1)`, `x.ravel()` | Metadata only. Infer one dimension. All views see writes, and closing one does not invalidate the others. |
| `x.T`, `transpose(x)` | 2-D only; contiguous copy, not a view. |
| `add`, `sub`, `mul`, `div` and operators | NumPy-style trailing-axis broadcasting up to rank 16 for differing shapes, or a real scalar on either side. Scalars round to float32. |
| `fmin`, `fmax` | Ignore a lone NaN; not NumPy minimum/maximum. |
| `neg`, `abs`, `exp`, `sqrt` | Elementwise GPU math; negative square roots yield NaN. |

Named pointwise operations and transpose accept `out=`. Storage must match the
shape and must not overlap any input, including through a view. These kernels use
32-bit element indices. A scalar constant does not need a temporary array. Eager
arithmetic submits and waits separately. [Pointwise plans](SCHEDULING.md) group
explicit chains into one submission without fusing kernels. Axis sums and means
stay on the GPU; only the no-axis sum returns a host scalar.
Rebuild with `cmake --build build` after upgrading an editable checkout.

[Residual scoring](../../../examples/intro/resident_residual.py) reuses two output buffers
for four candidate matrices. Its reference uses float64; the resident residual and
squares are float32. Only the sum of those squares is reproducible. A regression
test rejects any extra buffer allocation, upload or download through the buffer ABI
in the preallocated loop. Run `.venv/bin/python examples/intro/resident_residual.py`.

### Cost of output reuse

Run `.venv/bin/python benchmarks/core/bench_tensor_ops.py`. On M4 Pro, 1024² float32
inputs, 31 alternating samples per path, median ± MAD in µs:

| Operation | Allocate each call | Reuse `out=` |
|---|---:|---:|
| Add | 333.83 ± 12.00 | 212.62 ± 5.58 |
| Scale by 2 | 284.04 ± 11.88 | 172.21 ± 7.79 |
| Transpose | 322.96 ± 14.00 | 210.58 ± 5.87 |

Inputs were already resident. Timings include submission and completion, not uploads.
Reshape alone took 0.95 µs at 64² and 0.96 µs at 1024² (median of seven batches
of 1,000 views). These are local measurements, not portable thresholds.

## Verification

```bash
.venv/bin/python -m pytest tests/python/core/test_tensor.py tests/python/core/test_tensor_ops.py tests/python/core/test_package_api.py
.venv/bin/python benchmarks/core/bench_framework.py --output /tmp/metalsci-baseline.json
.venv/bin/python benchmarks/core/bench_framework.py --baseline /tmp/metalsci-baseline.json
```

M4 Pro, median of three run medians for square products (µs):

| Size | Raw resident MPS | Preallocated Tensor plan |
|---:|---:|---:|
| 32 | 188.25 | 187.88 |
| 512 | 445.00 | 444.00 |
| 2048 | 3513.75 | 3510.29 |

These compare both APIs on the same build, not different releases. Outputs matched
bitwise. Results do not establish a speedup: raw 512 timings ranged from 250 to
449 µs across runs, with both paths moving together.

The benchmark uses fixed inputs, three warmups and 31 completed products per path.
Raw and planned MPS calls alternate order. It checks output bits between those paths
and tolerance against Accelerate. The CPU row includes output allocation. Samples
are median and median absolute deviation (MAD), in microseconds. Small products
show substantial run-to-run variation, so do not interpret a
single run as a regression verdict. A comparison requires matching platform, Python,
NumPy, GPU, native binary hash and workload. Keep machine-local JSON outside Git.

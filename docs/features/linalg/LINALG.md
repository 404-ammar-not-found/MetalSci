# Linear algebra: host arrays or resident buffers?

`metalsci.linalg` groups matrix operations by how you use them. The shared
short names are direct aliases: `ms.solve is ms.linalg.solve`. There is no
additional numerical implementation or backend selection layer.

| Input and goal | Call | Result |
|---|---|---|
| Two GPU tensors | [`x @ y` or `ms.matmul(x, y, out=z)`](../core/TENSORS.md) | Resident float32 tensor, no JAX |
| Two host matrices, no JAX | `ms.linalg.matmul_cpu(a, b)` | NumPy float32 matrix, Accelerate |
| Host vectors, matrices or broadcast batches | `ms.linalg.matmul(a, b, device="auto")` | Eager JAX float32 array; requires `metalsci[jax]` |
| Matmul inside `jax.jit` | `metalsci.ffi.matmul(a, b)` | JAX array; requires the FFI-enabled build |
| Resident GPU matrices | `ms.linalg.matmul_resident_mps(a, b, out, m, k, n)` | Writes `out` and waits; use `matmul_resident` for the tiled kernel |
| Queue work without waiting | `ms.linalg.matmul_resident_mps_async(a, b, out, m, k, n)` | [Job handle](ASYNC_MPS.md); wait before accessing shared bytes |

## Upload once, reuse the buffers

```python
import numpy as np
import metalsci as ms

a = np.arange(6, dtype=np.float32).reshape(2, 3)
with (
    ms.DeviceBuffer.from_numpy(a) as x,
    ms.DeviceBuffer.from_numpy(a.T) as y,
    ms.DeviceBuffer(4) as out,
):
    ms.linalg.matmul_resident_mps(x, y, out, 2, 3, 2)
    result = out.download((2, 2))

np.testing.assert_array_equal(result, [[5, 14], [14, 50]])
```

`DeviceBuffer` counts float32 elements, not bytes. Matrices are row-major;
`x`, `y` and `out` need at least `m*k`, `k*n` and `m*n` elements. The output
must not alias either input. Exiting `with` frees the handle even if an operation
raises. It does **not** wait for asynchronous work. Explicit `free()` still works.

On the M4 Pro the [resident benchmark](../../../README.md#matrix-multiplication)
measured about 5.4 TFLOP/s for MPS versus 3.0 for Accelerate at large sizes.
Those numbers exclude host transfers. The small example above checks layout,
not throughput. To time repeated operations with the buffers already allocated:

```bash
.venv/bin/python examples/intro/resident_speed.py
.venv/bin/python -m pytest tests/python/core/test_package_api.py tests/python/core/test_frontend.py tests/python/linalg/test_async_mps.py
```

## Tensor factors and solves

`ms.cholesky(A, out=L)` copies a square tensor to a distinct destination on the
GPU before the destructive native factorization. A positive failure column raises
`LinAlgError`; discard the partial output on failure. The native routine reads the
lower triangle and returns a clean lower factor. It synchronizes for pivot status.

`ms.batched_solve(A, b, return_pivmin=True, out=x)` accepts resident float32
`A[batch,n,n]` and `b[batch,n]` for n=2..8. It returns resident solution and pivot
ratio tensors. Zero flags failure, not a condition estimate; without diagnostics
there is no per-system exception. Use `spd=True` only for positive-definite systems.
Neither path downloads arrays or retries on CPU. Both block; the dense mixed-precision
`solve` interface remains host-only and has a different accuracy contract.

For an all-resident float32 result, [solve_spd](../core/GRAPHS.md) uses a fixed
number of GPU corrections. It is not a replacement for the convergence-checked
host float64 driver. See also `solve_triangular`, `norm` and `residual`.

## Choose a solve by numerical contract

- For a single symmetric positive-definite system, use [linalg.solve](REFINED_SOLVE.md).
  `linalg.cholesky` returns the factor instead of solving for a right-hand side.
- `linalg.batched_solve` is the original float32 tiny-system solver. It is **not**
  [refine.batched_solve](REFINED_BATCH.md), which computes corrections and diagnostics.
- For derivatives inside JAX use [bsolve.solve](DIFFERENTIABLE_BATCHED_SOLVE.md).

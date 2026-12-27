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

## Rectangular and nonsymmetric resident problems

```python
import metalsci as ms

a = ms.randn(1024, 12, 5, seed=2)
b = ms.randn(1024, 12, seed=3)
q, r = ms.linalg.reduced_qr(a)
u, s, vh = ms.linalg.batched_svd(a)
x = ms.linalg.batched_lstsq(a, b)
```

For square float32 matrices of order 1–512, `ms.linalg.batched_lu(a)` returns
packed factors and final int32 row order. With a unit diagonal in L, the
strict lower triangle stores L and the upper triangle stores U, satisfying
`A[p, :] = L @ U` per matrix. Partial pivoting swaps complete rows. Each panel
is followed by parallel upper-block solves and a trailing update.
`ms.linalg.batched_inv(a)` solves for the identity columns after factorisation.
Both accept a single matrix or a batch, `panel=1..32` (default 16) and disjoint
`out=`. A zero pivot or nonfinite factor fails the batch. No condition estimate
is computed; small residuals do not guarantee accurate inverses.

`CSR.ilu0()` returns packed incomplete LU values in the original CSR order.
Rows must have strictly increasing columns and explicit diagonals. A single
Metal lane applies the serial row dependencies, dropping fill entries without
pivoting. This is a sparse approximation, not a general sparse direct solver.
See `tests/python/linalg/test_pivoted.py` for reconstruction and failure cases.

Dense real float32 matrices with 1 ≤ N ≤ 16 and N ≤ M ≤ 32 may have one optional leading
batch dimension. Reduced Householder QR forms Q (M×N) and R (N×N). One-sided
Jacobi SVD rotates pairs of columns directly, returning U (M×N), descending
singular values and Vh (N×N). It allows 40 sweeps; scaled column norms at or
below 1e-14 are treated as zero, with reorthogonalisation to complete U.
Use `ms.linalg.thin_svd(a)` for either orientation (short axis ≤16, long axis
≤32). Wide systems factor the transpose and swap and transpose the singular
bases on Metal. `batched_svd` and `reduced_qr` require M ≥ N.
`batched_lstsq` accepts either orientation and applies the same singular bases
to every RHS column. An input of shape (..., M) or (..., M, K) returns only
the solution of shape (..., N) or (..., N, K). It keeps singular values strictly above
`rcond * s[0]`, with default `rcond = max(M, N) * 2**-23`. Rank decisions near this
threshold are sensitive to float32 rounding.

`ms.linalg.general_eig(a)` computes complex64 right eigenpairs of real matrices
of order 1–16 using shifted complex QR and triangular back substitution.
Eigenvalues are not sorted. For a dedicated two-dimensional path,
`ms.linalg.batched_eig(a)` accepts real 2×2 matrices, including nonsymmetric
ones. A scaled quadratic formula returns complex64 eigenvalues and normalised
right eigenvectors as `ComplexTensor` objects. Defective matrices need not have
independent eigenvectors. Near-coincident roots and tiny components can lose
accuracy. These GPU paths check a batch status word after completion. Nonfinite
input, unrepresentable output or non-convergence fails the call. Run
`python -m pytest tests/python/linalg/test_small_factors.py` for reconstruction,
orthogonality and minimum-norm checks at scales from 1e-20 to 1e20.

`python benchmarks/linalg/bench_small_factors.py --batch 4096 --svd-rows 12 --n 5 --reps 31`
measures thin float32 SVD with all three outputs. On an Apple M4 Pro, median ±
MAD was 19.026 ± 0.190 ms for NumPy, 2.532 ± 0.078 ms resident and 2.566 ±
0.147 ms including upload and three downloads. Maximum absolute reconstruction
error evaluated in float64 was 3.94e-7 for NumPy and 3.02e-6 on Metal. The
maximum GPU orthogonality defect across both bases was 1.37e-6.

## Small resident decompositions

`ms.linalg.batched_qr(x)` returns Q and upper triangular R using Givens rotations.
`ms.linalg.batched_eigh(x)` returns ascending eigenvalues and column eigenvectors
using cyclic Jacobi sweeps on the lower-defined symmetric matrix. Both accept
dense float32 `[N,N]` or `[B,N,N]` for orders 2–8. One Metal thread owns each
matrix, scales by its largest absolute entry and applies rotations in fixed order.
The eigensolver stops when all off-diagonals within a sweep are at most one
float32 epsilon in scaled units. Non-convergence within 32 sweeps, nonfinite
input in the used triangle or output overflow fails the batch. A shared status
word is checked after completion. Scaling does not protect very small components
from underflow. Do not infer relative accuracy for tiny eigenvalues or unique
eigenvectors inside a repeated eigenspace.

`python benchmarks/linalg/bench_small_factors.py --batch 16384 --n 6 --reps 31`
measures completed symmetric eigensystems with both eigenvectors and eigenvalues.
Apple M4 Pro, median ± MAD, JIT compilation excluded:

| Boundary | Time (ms) |
|---|---:|
| NumPy host | 36.843 ± 0.307 |
| JAX CPU JIT, prepared inputs | 28.247 ± 0.254 |
| MetalSci resident | 1.686 ± 0.041 |
| MetalSci including upload and both downloads | 1.743 ± 0.156 |

The largest absolute entry of A V − V diag(w) was 1.65e-6 on Metal and
3.22e-7 for NumPy, evaluated in float64. Maximum GPU orthogonality defect
was 1.63e-6. This comparison is specific to small real symmetric systems,
not general eigendecomposition. Use host LAPACK for larger orders.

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
- `linalg.batched_solve` is the float32 tiny-system solver. It is **not**
  [refine.batched_solve](REFINED_BATCH.md), which computes corrections and diagnostics.
- For derivatives inside JAX use [bsolve.solve](DIFFERENTIABLE_BATCHED_SOLVE.md).

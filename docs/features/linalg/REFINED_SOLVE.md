# Dense SPD solves with Metal refinement

At N=256 and condition number 10⁶, relative forward error fell from **8.19e-3**
for the plain f32 solve to **3.01e-11** after eight corrections. CPU LAPACK f64
reached **1.22e-11**. The refined solution's backward error was **4.75e-17**.
This is mixed precision on an M4 Pro, not native Metal binary64 or a claim to
be the first such solver. See [prior art](../numerics/PRIOR_ART.md) and the separate
[refined tiny-system kernel](REFINED_BATCH.md).

```bash
.venv/bin/python benchmarks/linalg/bench_refine.py --plot
.venv/bin/python -m pytest tests/python/linalg/test_refine.py -ra
ctest --test-dir build -R RefineSolve --output-on-failure
METALSCI_PERF=1 .venv/bin/python -m pytest tests/python/linalg/test_refine.py -m perf
```

![Forward error vs condition number](../../images/refine_accuracy.png)

[CSV with forward and backward errors](../../images/refine_accuracy.csv). The plot uses
one seed. The test suite separately forces the GPU for three seeds at N=32, 256 and
1024 across six condition numbers (10¹ through 10⁶). It checks the error against
known solutions and SciPy's positive-definite solve, with backward error ≤ 1e-13.
The forward criterion is the larger of 10× LAPACK error and 64·κ·2⁻⁴⁸; it does
not imply that every result is within 10× LAPACK.

## API and convergence

```python
from metalsci import solve

x, info = solve(A, b, precision="f64", device="gpu", return_info=True)
if not info.converged:
    raise ArithmeticError(info)
# Same GPU factorization, exact accumulation of products of represented limbs:
x_repro = solve(A, b, reproducible=True, groups=7, tg=64)
```

- One finite real symmetric positive definite matrix and one vector. Multiple RHS
  are unsupported. Inputs are not mutated. The host independently normalizes A and b
  by powers of two for the f32 factor and undoes the relative scaling on the solution.
  Excessive dynamic range within a single input is rejected.
- GPU Cholesky factors the high limb once. Keep the factor and both matrix limbs in
  shared buffers. Each step computes the residual on Metal, rescales it by a power
  of two, solves with the same factor using Accelerate, and updates x in host f64.
  The residual uses two-limb representations of x, b and A. The optional
  [reproducible path](../numerics/REPRODUCIBLE_REDUCTIONS.md) uses integer accumulators, not
  the floating-point tree. Tests compare the final solution bits across launches;
  this does not promise bitwise agreement with a different CPU factorization.
- Stop on a small correction, lack of contraction, nonfinite arithmetic or the
  iteration cap (default 10). Return the best measured iterate. Success requires
  contraction, a settled step and an independent host backward error ≤ 2⁻⁴⁴.
  The f32 comparison mode skips refinement. The CPU arm uses POSV if SciPy is
  installed, with one correction if needed, or NumPy otherwise.
- Use `return_info=True` to inspect `device`, `iters`, `final_bwd_err`,
  `factor_ms` and `converged`. Failed Cholesky returns no solution in this mode.
  Without diagnostics, a failed solve raises `numpy.linalg.LinAlgError`. An f32
  factor may fail even for an SPD input near κ·u₃₂ ≈ 1. A tiny backward error
  does not guarantee a tiny forward error. Prefer CPU f64 for difficult systems.

## Timing and routing

Best of three warmed calls, milliseconds, host inputs, M4 Pro. The benchmark
uses well-conditioned dense matrices and includes validation, conversions and
backward-error checks for both metalsci arms. The factor column isolates the
native Cholesky call. TRSV is a separate SciPy BLAS estimate: time a pair of
triangular solves on a preallocated dense factor of the same size and multiply
by the observed number of solves. It is not instrumented time in the driver.

| N | SciPy pos | dposv | ms CPU | ms GPU | factor | TRSV estimate |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.242 | 0.856 | 1.253 | 20.155 | 15.265 | 0.116 |
| 1024 | 6.001 | 3.897 | 5.500 | 21.264 | 8.701 | 0.379 |
| 2048 | 27.895 | 34.967 | 36.987 | 77.934 | 18.556 | 1.519 |
| 4096 | 134.300 | 186.759 | 174.404 | 332.469 | 78.015 | 6.667 |
| 8192 | 744.403 | 1001.167 | 978.183 | 1391.143 | 242.672 | 26.532 |

There was **no consistent end-to-end GPU crossover** through 8192. Ordinary
`auto` uses CPU. Explicit `device="gpu"` or `reproducible=True` with auto
selects Metal. The global device override wins; an incompatible request for
reproducible refinement on CPU raises instead of silently changing algorithms.

## Residual kernel measurement

At N=64 a two-limb tree gave **8.81e-8 relative error in the residual**. Keeping four
limbs internally reduced that to **2.91e-15**. The result still occupies two f32 limbs.
These are isolated kernel measurements, not end-to-end solution errors.

```bash
cmake --build build
ctest --test-dir build -R 'RefineTrsv|RefineResidual' -V
```

| N | ‖r‖∞ / ‖b‖∞ | Relative error, plain f32 | Relative error, expanded accumulation |
|---:|---:|---:|---:|
| 64 | 6.55e-8 | 1.908 | 2.909e-15 |
| 257 | 8.72e-8 | — | 1.064e-15 |
| 1024 | 7.90e-8 | 2.357 | 1.933e-15 |

`RefineResidualAccuracy` compares `b − Ax` against a double-double reference evaluated
on the **represented limbs**, not unrounded f64 input. It checks error divided by the
reference residual norm, as well as by the input scale. `RefineResidualBeatsF32`
uses the same inputs and a plain-f32 tree. These seeded cases do not imply a uniform
relative bound for arbitrarily small residuals.

## Implementation and invariants

- `trsv_solve_f32` uses Accelerate twice on the shared lower Cholesky factor and
  overwrites the right-hand side. Wait for GPU writers first. `RefineTrsvNoCopy`
  checks the pointers passed to BLAS.
- `register_refine_kernels` compiles `df64.metal` and `refine.metal` as one module.
  Safe math preserves `two_sum` and the explicit `fma` in `two_prod`. Each of the
  four limb products contributes both its rounded value and its remainder. A tree
  of 256 threads merges four-term expansions. Only after subtracting from `b` does
  the kernel renormalize to two limbs. No native double, exponent extension or
  bitwise permutation guarantee is implied. Intermediate overflow and underflow
  can invalidate the error-free transforms.

## Refuted

**A faster Cholesky guarantees a faster solve.** The timing table shows why the
router cannot reuse the Cholesky threshold. The TRSV estimate is also small
relative to total time, so the optional blocked GPU TRSV (S7) is a no-go here.

A tree of `df_add(acc, df_mul(a, x))` followed by `df_sub(b, acc)` passed the
input-scaled check but failed `RefineResidualAccuracy` at N=64. Subtraction exposed
the bits discarded during the dot product. Tightening the **denominator**, rather
than merely comparing against f32, caught this. Keep both assertions.

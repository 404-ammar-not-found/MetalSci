# Blocked Cholesky on the GPU

`kernels/linalg/cholesky.metal` · `src/ops/linalg/cholesky.mm` ·
`tests/cpp/linalg/cholesky_test.cpp` · `benchmarks/linalg/bench_cholesky.py`

## Backend selection

The blocked path uses custom panels and MPS matrix products. For comparison,
these M4 Pro timings use the dedicated `MPSMatrixDecompositionCholesky` API:

| N | MPS Cholesky | LAPACK `spotrf` | MPS vs LAPACK |
|---:|---:|---:|---:|
| 512 | 10.0 ms | 0.07 ms | 0.01× |
| 1024 | 36.1 ms | 0.36 ms | 0.01× |
| 2048 | 141.5 ms | 2.63 ms | 0.02× |
| 4096 | 619.7 ms | 45.4 ms | **0.07×** |

## How it works

Right-looking blocked factorisation. Only the O(NB³) panel work is hand-written; the
O(N³) trailing update is an MPS GEMM, which carries essentially all the FLOPs.

```
for k = 0, NB, 2NB, ... < N:
    nb = min(NB, N-k);  m = N-k-nb
    (1) chol_panel       L11 = chol(A[k:k+nb, k:k+nb])   one threadgroup
    (2) chol_trsm_right  L21 = A21 · L11⁻ᵀ               one thread per row
    (3) MPS GEMM         A22 -= L21 · L21ᵀ               alpha=-1, beta=1
```

**The whole factorisation is ONE command buffer** — one commit, one wait, so the
~140 µs driver round trip is paid once regardless of N rather than once per block
step (64 steps at N=4096). Metal hazard-tracks within a command buffer, so the
panel → trsm → GEMM read-after-write chain needs no explicit barriers. Same lesson as
[CHUNKED_TRAINING.md](../nn/CHUNKED_TRAINING.md).

The default panel solve assigns one thread to each of the *m* independent
rows. The block width is 64 and the trailing update uses a single square GEMM.

## Load-bearing invariants

Only the GEMM panel solve needs temporary buffers. At the default block width
of 64, matrices with N ≤ 64 need no panel solve. Larger matrices need a 64 × 64
inverse and at most (N − 64) × 64 scratch elements. The alternative triangular
solvers allocate neither buffer. Pipeline lookup follows the same selection.

> **`CHOL_TG` in `kernels/linalg/cholesky.metal` must equal `kCholTG` in
> `src/ops/linalg/cholesky.mm`.** The panel kernel strides its column loop by exactly that
> width, so a mismatch silently skips rows. The host passes the active width
> in `CholDims.nb`; `kCholNB` must match `CHOL_NB` for full blocks.

> **Non-positive-definite must be reported, not silently returned.** The panel kernel
> tests `!(s > 0.0f)` rather than `s <= 0.0f` — the latter is *false* for NaN and
> would let a NaN input through as a successful factorisation. On failure it records
> the first failing column (LAPACK `info`, 1-based) and substitutes a benign pivot so
> the trailing GEMM cannot fill the matrix with NaN and destroy the evidence.
> `CholeskyReportsNonPositiveDefinite` and `CholeskyRejectsNaNInput` cover both.

- **MPS GEMM aliasing between disjoint windows of one buffer is undocumented.** Steps
  (2) and (3) read and write different windows of the same `MTLBuffer`; Apple documents
  in-place behaviour only for the *decomposition* kernels and is silent about GEMM.
  `CholeskyMatchesLapack` is what establishes empirically that this is safe. If it ever
  starts failing at large N, a scratch panel buffer is the fix.
- Test sizes deliberately straddle the block boundary (63, 64, 65, 130, 200): a
  blocking bug confined to the ragged final block survives a power-of-two-only sweep.

## Measurements

`.venv/bin/python benchmarks/linalg/bench_cholesky.py` — Apple M4 Pro, f32, `n³/3` FLOPs:

| N | metalsci | GF/s | `spotrf` | GF/s | vs spotrf | `np.linalg.cholesky` | vs numpy | residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 5.56 ms | 8 | 0.38 ms | 119 | 0.07× | 1.29 ms | 0.23× | 4.3e-07 |
| 1024 | 9.48 ms | 38 | 1.90 ms | 189 | 0.20× | 6.22 ms | 0.66× | 5.4e-07 |
| 2048 | 17.45 ms | 164 | 8.43 ms | 340 | 0.48× | 35.15 ms | 2.01× | 6.2e-07 |
| 4096 | 48.03 ms | 477 | **51.14 ms** | 448 | **1.06×** | 181.04 ms | 3.77× | 8.0e-07 |

Thermal variation reaches roughly ±15% under sustained benchmarking. Treat
small speed differences as parity.

**Read the `vs spotrf` column.** It is a bare Accelerate call on a Fortran-ordered
array with no copy — the true CPU floor. The result is *parity at N=4096 and a loss
below it*, not a win.

`np.linalg.cholesky` also pays to reorder a C-contiguous array. For N=4096,
SciPy `spotrf` with copies measures 102 ms versus 45–51 ms for direct `spotrf_`.

Residual is `max|L·Lᵀ − A| / max|A|`, at 4–8e-07 throughout, i.e. a few f32 eps.

## Where the time actually goes

Use `METALSCI_CHOL_PROFILE=1`, which puts each phase in its own command buffer and
sums the GPU's own clock (`MTLCommandBuffer.GPUStartTime`/`GPUEndTime`). At N=4096 the
three phases are **roughly balanced**:

| phase | GPU time | share |
|---|---:|---:|
| panel (`chol_panel`) | ~19–27 ms | ~40% |
| trailing MPS GEMM | ~24–26 ms | ~38% |
| TRSM (`chol_trsm_right`) | ~15–18 ms | ~22% |

Profiling must run all phases: skipping one changes the matrix values used by
the others. The panel is latency-bound despite doing only ~2.8 MMAC over the whole
factorisation (~0.2 GFLOP/s), so it is pure latency: 64 columns × 64 blocks = 4096
sequential steps, each with a serial diagonal computation and a barrier. That chain is
Cholesky's inherent data dependency, not an implementation artefact.

## Scheduling trade-offs

At N=4096 on M4 Pro, increasing the block width improves GEMM efficiency but
increases serial panel work. Splitting the trailing update saves arithmetic
but adds encodes and produces narrower, less efficient products.

| Configuration comparison | Measured time (ms) |
|---|---|
| Block width 64 / 128 / 256 / 512 | 46.1 / 64.3 / 110.8 / 227.6 |
| Update strips 1 / 2 / 4 / 8 / 16 | 46.1 / 46.1 / 48.7 / 57.6 / 71.1 |
| Substitution kernel / MPS triangular solve | 47.3 / 62.2 |
| Substitution kernel / explicit inverse and GEMM | 44.9 / 49.0 |
| Blocked / recursive factorisation | 48.8 / 59.3 |

Compare within rows only. Block width and strip count are fixed in production.
The panel solve currently defaults to the explicit inverse and GEMM, which forms
a small inverse and requires an extra copy. `METALSCI_CHOL_TRSM=kernel` selects
per-row substitution and `METALSCI_CHOL_MPS_TRSM=1` the MPS triangular solve.
A recursive panel solve incurs additional GEMM and triangular dispatches. A single SIMD group
for the panel measures 32.1 ms versus 27.1 ms for a full threadgroup; staging
the panel in threadgroup memory measures 28.9 ms. Neither offsets the serial
column dependency.

## Limits

- Direct CPU LAPACK is faster through N=2048 in this sweep.
- This routine factors positive-definite matrices. For a full solve, see
  [solver selection](LINALG.md) and [iterative refinement](REFINED_SOLVE.md).
- **f32 only.** Apple GPUs have no f64, so ill-conditioned systems (cond ≳ 1e5) want
  the CPU regardless of speed.

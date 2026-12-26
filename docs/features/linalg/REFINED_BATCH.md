# Refined batched tiny solves (S6)

The f32 GPU batched solve answers 100,002 random systems (n = 2…8, cond ≤ 1e4) with a
**median forward error of 3.3e-7**. LAPACK in f64 (`np.linalg.solve`) achieves
**5.5e-16**. `refine.batched_solve` runs the same thread-per-system factorization on the GPU
and then refines it within that dispatch. It achieves **4.8e-17 median, 1.2e-16 at the
99.9th percentile and 1.65e-16 in the worst case**. LAPACK's 99.9th percentile is 1.8e-13.
The refined errors are the size of rounding the output to f64.

```bash
METALSCI_DYLIB=$PWD/build/libmetalsci.dylib \
  .venv/bin/python -m pytest tests/python/linalg/test_refine_batch.py -s     # accuracy table
ctest --test-dir build -R RefineBatched -V                          # per-n numbers
```

| 100,002 systems, n = 2…8, log-uniform cond in [1, 1e4] | median | p99.9 |
|---|---:|---:|
| f32 GPU batched solve (`batched_solve`, B1) | 3.3e-7 | — |
| `np.linalg.solve` f64 (LAPACK) | 5.5e-16 | 1.8e-13 |
| refined, **two** limbs (`limbs=2`) | 5.0e-15 | — |
| refined, three limbs (default) | **4.8e-17** | **1.2e-16** |

Accuracy criteria checked in `test_refine_batch.py`:
- The median is within 10× of LAPACK. The measured ratio is 0.09×.
- The 99.9th percentile is within 100× of LAPACK. The measured ratio is 0.0007×.
- Plain f32 is at least 1e5× worse at the median. It is 6.8e9× worse.
- A singular system has `pivmin == 0`, and its neighbors keep bitwise-identical results.

The reference refines LAPACK's answer using a double-double residual with exact Dekker
products. It is checked against exact rational Gaussian elimination
(`fractions.Fraction`) in `test_reference_matches_exact_rationals`. That test bounds the
reference error by 1e-25 and checks our GPU answers directly against the exact solution.

## How it works

One thread solves one system. Every array lives in registers, and every index is a
compile-time constant because there is one kernel for each n. See
[BATCHED_SOLVE.md](BATCHED_SOLVE.md) for the reason.

1. **Host split.** For each system, the host scales A and b by powers of two so that
   max|·| ∈ [0.5, 1). This scaling is exact. It then splits each f64 value into **three
   f32 limbs**. Each remainder `v − (double)(float)v` is exact, so three limbs represent
   the f64 input exactly. Planes are written directly into shared-memory `MTLBuffer`s.
2. **f32 LU** with partial pivoting factors the high limb. The kernel stores each pivot
   row as a value, `piv[k]`. Later right-hand sides replay the interchanges as
   conditional swaps with static indices.
3. **Refinement** runs up to `iters` steps (default 5) without leaving the thread:
   `r = b − A x` with A, b and x each in three limbs. The kernel then computes
   `d = LU \ r` in f32 and applies `x += d` to the three-limb iterate, followed by
   renormalization.
   - The products `(1,1)`, `(1,2)` and `(2,1)` use `two_prod` and keep the rounded
     product and its remainder.
   - The products `(1,3)`, `(3,1)` and `(2,2)` are ordinary f32 products, with an error
     of about 2⁻⁷².
   - Products with smaller limbs are dropped.
   - All terms are accumulated in `refine.metal`'s four-limb expansion and rounded only
     after the subtraction from b.
   - Refinement stops when ‖d‖ ≤ 2⁻⁶⁰‖x‖. It also stops when ‖d‖ fails to halve. In
     that case, the stagnating or diverging step is **not** applied.
4. **Recombination.** The host computes x = (x₁ + x₂) + x₃ in double. The first sum is
   exact, leaving one rounding for x₃. The host then reverses the scaling.

Outputs include `pivmin` with the same contract as B1. It is exactly 0 for a singular
system or a non-finite input or output. The kernel also returns `corr = ‖d_last‖/‖x‖`,
which is never NaN. With `return_info=True`, Python reports `converged = pivmin > 0 &
finite & corr ≤ 2⁻⁵⁰`.

**Invariants:**
- `register_refine_batch_kernels` compiles `df64.metal + refine.metal + refine_batch.metal`
  as **one module**. It reuses `two_sum`, `two_prod`, `refine_add` and `refine_product`
  without copying them.
- Safe math is required. To check this, a fault injection replaced the three `two_prod`
  calls with plain products, mimicking fast math dropping the remainders. It turned
  `RefineBatchedAccuracy`, `BeatsF32`, `ConvergenceFlag` and `ReportsIllConditioned`
  red, along with five of the Python tests.
- One thread per system means the result for system *i* is bitwise independent of batch
  size and position. `RefineBatchedBatchInvariant` and `test_bitwise_independent_of_batch`
  check this.

## Speed

The table shows end-to-end time with f64 input and output. It is the best of five runs
on an M4 Pro.

```bash
METALSCI_PERF=1 METALSCI_DYLIB=$PWD/build/libmetalsci.dylib \
  .venv/bin/python -m pytest tests/python/linalg/test_refine_batch.py -m perf -s
```

| n | B | refined (ms) | `np.linalg.solve` f64 (ms) | f32 GPU solve (ms) |
|--:|--:|--:|--:|--:|
| 3 | 1,000 | 0.41 | 0.35 | 0.28 |
| 3 | 100,000 | 2.15 | 32.6 | 1.10 |
| 6 | 1,000 | 1.03 | 0.72 | 0.36 |
| 6 | 100,000 | 2.26 | 70.1 | 3.09 |
| 8 | 1,000 | 2.03 | 0.95 | 0.80 |
| 8 | 100,000 | 3.65 | 95.4 | 5.86 |

- At B = 1,000, NumPy wins. Fixed submission cost dominates there.
- At B = 100,000, the refined solve is 15–31× faster than `np.linalg.solve`, and it is
  also more accurate.
- Compared with the f32 GPU path, it is 2× slower at n = 3 and faster at n = 6 and n = 8.
  The f32 path allocates fresh buffers on every call, which is the reason for the
  difference.
- Between runs, the same timing varied by up to 2×. For example, n = 8 at B = 100,000
  measured 3.65 ms in one run and 7.16 ms in another. The perf test asserts only that the
  refined solve is at least 3× faster than `np.linalg.solve` at B = 100,000.

## Limits

- n ∈ [2, 8], with general LU only. There is no SPD variant and no gradient. Use
  `metalsci.bsolve` for differentiable f32 solves.
- **Convergence requires roughly cond·2⁻²⁴ ≪ 1.**
  - At cond ≤ 1e9, 691 of 2,048 systems report not converged.
  - At cond ≤ 1e12, 1,018 of 2,048 systems report not converged.
  - Every system flagged converged had error ≤ 64·2⁻⁵⁰. This is checked by
    `test_converged_flag_is_never_wrong` and `RefineBatchedReportsIllConditioned`.
  - `corr` is evidence of convergence, not a rigorous error bound.
- `pivmin` detects **exact** singularity, NaN and Inf only. A numerically singular
  matrix appears as non-convergence instead.
- Any finite f64 magnitude is accepted, including subnormal inputs. When max|A| is
  subnormal, the scaling uses `ldexp` because 2⁻ᵉ would overflow. Such a system is
  solved exactly as it is stored. At 2⁻¹⁰⁷³, that is often exactly singular, and
  `pivmin == 0` flags it. This is checked by `test_subnormal_f64_inputs`.
- Accuracy is normwise. Entries far below max|A| can lose low limbs to f32 underflow
  after scaling. Their contribution is below 2⁻¹²⁶‖A‖, but componentwise relative
  accuracy is not claimed.
- The f64 split and recombination run on the host, because Metal has no `double`. That
  cost is linear in the input size, uses Grand Central Dispatch across cores and accounts
  for most of the end-to-end time.

## Refuted or rejected

- **Two limbs (df64).** A two-limb copy of A is already wrong by about 2⁻⁴⁸. This puts
  the median at 5.0e-15, which is 9× LAPACK and 105× the three-limb result. In an earlier
  exploration at n = 2, it was 12×, which **failed** the 10× bound. Two limbs only
  narrowly miss or meet the criterion. Three limbs exceed it by two orders of magnitude.
  `test_two_limbs_miss_the_target` keeps this measurement live.
- **Two or three refinement steps.** Three steps
  pass the S6 metric. However, the maximum error was 9e-15 at n = 3, and only about 89%
  of systems met the `converged` threshold. Four steps reached 99.98%, and five reached
  100%. Five is the default ceiling, and the early exit makes the extra steps almost free.
- **Fresh `MTLBuffer`s per call.** At B = 100,000 and n = 8, the A limbs total 77 MB.
  Faulting in those new pages took 12.7 ms with `iters=0`, compared with 2.8 ms using
  grow-only per-thread buffers. Serial host splitting cost another 2× before it moved to
  GCD.

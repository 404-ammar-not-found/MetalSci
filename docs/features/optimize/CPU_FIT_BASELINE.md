# Native CPU baseline for batched curve fitting

**Problem, as a measurement.** [Curve fitting](CURVE_FITTING.md) compared the Metal
fitter only with a Python loop over SciPy `least_squares` (410 ms vs 2.14 ms for
1,000 Gaussians). That comparison measures interpreter overhead, not hardware.
This baseline runs **the same algorithm** in parallel, vectorised native C++ on the
same M4 Pro. **Result: for host NumPy inputs and outputs, the CPU is 2.2–2.4× faster
than the Metal fitter at every batch size tested (1k–1M).** If inputs are already
on the GPU (MLX), Metal beats the CPU by 1.3× on exponentials. For Gaussians, the
CPU is 7% faster at 1M and 8% faster at 100k.

## What is compared

| Arm | Implementation |
|---|---|
| Metal f32 (host in/out) | `metalsci.optimize._metal`, which is the `curve_fit` Metal path. It includes upload, one command buffer, wait and readback. |
| Metal f32 MLX-resident | `metalsci.mlx.curve_fit` on `mx.array` inputs that are already evaluated. Outputs are evaluated with `mx.eval`. |
| CPU f32 | `src/cpu/fit_cpu.cpp`, `clang++ -O3 -mcpu=native`, Accelerate vForce `vvexpf` |
| CPU f32 libm exp | The same code, with a `std::exp` loop instead of vForce |
| CPU f64 | The same code templated on `double` (`vvexp`). It is the quality reference. |

Inputs are identical: one set of float32 `x`, `y` and starting arrays from
`examples/fit_curves.demo` (seed 42, 64 samples, noise σ=0.01). Both arms use the
start `[1,0,1,0]` or `[1,1,0]` and `max_iter=40`. The CPU code ports
`kernels/optimize/curve_fit.metal` row by row. It uses the same Jacobian, the column-scaled
normal equations, Cholesky with the 1e-6 rank check before damping, λ schedule
(1e-3, ×0.25 on accept with floor 1e-7, ×10 on reject, cap 1e6), the undamped
2e-5 termination test and the cancellation-free improvement sum. That sum includes
the degree-5 expm1 polynomial for |Δe|<1/16. Status codes 0–4 have the same
meaning in both arms.

**Optimisations:** rows are spread over all 12 cores (8P+4E) by GCD
`dispatch_apply` in 64-row chunks with thread-local scratch. Each row is processed
as contiguous sample vectors. The 15 normal-equation sums are one fused loop. That
loop is NEON-vectorised under `#pragma clang fp reassociate(on)`, which is scoped
to the reductions only. Model arithmetic keeps strict IEEE semantics. The library
is compiled into `~/Library/Caches/metalsci-bench/` (keyed by source hash), never
into `build/`.

## Numbers

M4 Pro (8P+4E), macOS, 2026-12-17. Times are medians of 7 warmed runs (5 at 1M).
Mfits/s = batch / median.

```bash
.venv/bin/python benchmarks/optimize/bench_fit_cpu.py --mlx --threads 1,0,8           # 100k
.venv/bin/python benchmarks/optimize/bench_fit_cpu.py --mlx --batch 1000000 --reps 5 --threads 0
.venv/bin/python benchmarks/optimize/bench_fit_cpu.py --mlx --batch 1000 --reps 15
```

**100,000 fits**

| Arm | Gaussian ms | Mfits/s | Exponential ms | Mfits/s |
|---|---:|---:|---:|---:|
| Metal f32, host in/out | 38.41 | 2.60 | 24.20 | 4.13 |
| Metal f32, MLX-resident | 17.36 | 5.76 | **8.31** | **12.03** |
| CPU f32, 1 thread | 133.27 | 0.75 | 88.74 | 1.13 |
| CPU f32, 8 std::threads | 18.36 | 5.45 | 12.43 | 8.05 |
| **CPU f32, GCD all cores** | **16.01** | **6.24** | 10.78 | 9.28 |
| CPU f32, GCD, libm exp | 19.80 | 5.05 | 14.32 | 6.98 |
| CPU f64, GCD | 25.11 | 3.98 | 17.75 | 5.63 |

**1,000,000 fits:** Metal host 384.9 / 232.8 ms, MLX-resident 171.7 / **81.2** ms,
CPU f32 GCD **160.1** / 107.9 ms, CPU f64 251.5 / 178.9 ms (Gaussian / exponential).
**1,000 fits:** Metal host 0.94 / 0.60 ms, MLX-resident 0.34 / 0.31 ms, CPU f32 GCD
**0.23 / 0.18 ms**, CPU 1 thread 1.34 / 0.91 ms.

**Fit quality (100k; 1M is the same).** Each returned parameter set is rescored with a
float64 RSS on the same traces. ΔRSS is relative excess over the CPU f64 fit.

| Model | Arm | Converged | Median iters | p99 ΔRSS | max ΔRSS | max \|Δp\| vs f64 |
|---|---|---:|---:|---:|---:|---:|
| Gaussian | Metal f32 | 100,000 | 4 | 1.96e-9 | 1.90e-6 | 2.54e-5 |
| Gaussian | CPU f32 | 100,000 | 4 | 1.99e-9 | 1.90e-6 | 2.57e-5 |
| Exponential | Metal f32 | 100,000 | 3 | 6.29e-10 | 8.29e-7 | 2.62e-5 |
| Exponential | CPU f32 | 100,000 | 3 | 6.60e-10 | 1.08e-6 | 2.83e-5 |

Per-parameter RMSE against the generating truth is identical to four digits across
all three arms. For example, the Gaussian values are 0.0039, 0.0035, 0.0044 and
0.0020. The Metal and CPU f32 arms agree on status for 100% of rows and on
iteration count for 99.95% or more. Their largest parameter difference is
2.8e-5. 12–19% of rows are bit-identical. Neither arm is a bitwise reproduction of
the other, because their reduction orders differ.

## Invariants (checked on every run, exit 1 on failure)

- CPU results are **bit-identical across thread counts** (1, GCD, k threads). Each row
  is independent and its reduction order does not depend on scheduling.
- The Metal host path is bit-identical from run to run. MLX-resident parameters are
  bit-identical to the Metal host path. Both use the same embedded kernel.
- Each f32 arm converges on at least as many rows as the f64 reference, minus
  max(1, batch/10⁴). Its p99 relative RSS excess must be at most 1e-4.
- The generating truth is reconstructed from the seed and checked against `y`.

## Findings, including refuted hypotheses

- **Refuted: "Metal wins batched fitting."** It does not win against an optimised CPU
  on host data. The host path's own overhead is about 2.2× the resident kernel time
  (38.4 vs 17.4 ms at 100k Gaussian). The input is only 25.6 MB. This overhead was not
  investigated here. It is a candidate for the Metal path: it could reuse buffers or
  wrap the NumPy memory without copying.
- **The GPU's resident advantage is model-dependent.** Exponentials need 3 parameters
  and one `exp` per sample, and Metal wins there by 1.33×. Gaussians need a 4×4
  system, so the per-lane register and reduction load rises. In that case Metal is
  at parity with or slightly slower than 12 CPU cores.
- vForce `vvexpf` is 1.24–1.41× faster than a libm `exp` loop at 64 samples
  per call.
- GCD `dispatch_apply` is 13–15% faster than 8 pinned-count `std::thread`s.
  The E-cores contribute.
- Scaling from 1 thread to all cores is 8.3×.
- Float64 on the CPU costs 1.57× (Gaussian) to 1.65× (exponential) compared with
  f32. The quality is the same to the shown precision on this well-conditioned
  data.

## Limits

- Only synthetic, well-conditioned data was tested: 64 samples, starts near the
  truth and 100% convergence. Ill-conditioned or failing rows exercise different
  branches and were not timed.
- The test hardware was the M4 Pro only. The ratios depend on core count and GPU
  size.
- These historical measurements predate the [production CPU backend](CPU_FIT_ROUTING.md).
  The standalone benchmark now builds the shared solver source with benchmark-only
  controls; GCD scratch is now per chunk rather than retained in thread-local storage.

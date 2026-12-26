# Native CPU fits and opt-in host routing

For 16,384 noisy 64-sample traces on an M4 Pro, native CPU took 2.56 ms for
Gaussians and 1.75 ms for exponentials, versus 7.47 and 4.09 ms with host-backed
Metal. This comparison includes transfers. It does **not** apply to resident MLX
arrays. Timings are provisional: other builds and tests ran concurrently.

```python
import numpy as np
from metalsci.optimize import curve_fit

x = np.linspace(0, 5, 64)
y = np.arange(1, 7).reshape(2, 3, 1) * np.exp(-x / 1.2) + 0.1
r = curve_fit('exponential', x, y, backend='auto')
assert r.backend == 'cpu' and r.params.shape == (2, 3, 3)
assert r.converged.all()
double = curve_fit('exponential', x, y, backend='cpu', precision='f64')
```

## Selection contract

- Omit `backend` (now represented by `None`) for unchanged behavior: built-in
  linear-loss fits use Metal, custom models and robust losses use SciPy.
- Explicit `backend='auto'` opts into **f32** CPU selection for plain Gaussians
  through 512 samples and plain exponentials through 256 samples (512 for at
  most 32 curves). Batch is the product of all leading axes. Otherwise use the
  existing routes. The policy is static: no timing, device probing or retries.
- With either of those choices, explicit `precision='f32'`, `'f64'`, `'refined'`
  still select Metal, SciPy, hybrid respectively. Forcing Metal never runs CPU.
- Explicit `backend='cpu'` selects native f32 unless `precision='f64'` is given.
  No SciPy, JAX or MLX is required. Only Gaussian and exponential, linear loss,
  no weights, bounds, covariance or refinement. Incompatible requests raise;
  use [advanced fitting](ADVANCED_FITTING.md) for other models and options.
- `FitResult.backend` reports the actual solver. Check `converged` before using
  each row. A failure is not retried with a different solver. MLX and gradient
  APIs are unchanged.

`src/cpu/fit_cpu.cpp` is compiled into the normal dylib. It uses Accelerate
vector exponentials, fused reductions and GCD tasks of 64 independent rows,
with per-task scratch. A single chunk runs inline. Only reductions permit
reassociation. See the [matched baseline](CPU_FIT_BASELINE.md) for the scaled
LM step, rank check and statuses. Both arithmetic types retain the same 2e-5
step criterion: f64 avoids f32 input rounding but **does not** imply SciPy's
stopping tolerance. Different reductions can change iterations, status near
thresholds, and final bits. Starts may be estimated or broadcast over batches.

## Calibration

```sh
python benchmarks/optimize/bench_fit_routing.py --batches 32 128 1024 16384 --samples 64 256 512 --reps 7
python benchmarks/optimize/bench_fit_routing.py --batches 128 --samples 64 512 --estimate
python -m pytest tests/python/optimize/test_cpu_fit.py
```

Median milliseconds per public call, alternating warmed CPU/Metal runs, seed
42, common explicit starts and noisy float32 inputs from `examples.scientific.fit_curves`:

| rows × samples | Gaussian CPU / Metal | Exponential CPU / Metal |
|---|---:|---:|
| 32 × 512 | 0.226 / 0.760 | 0.146 / 0.278 |
| 128 × 512 | 0.514 / 0.948 | 0.296 / 0.310 |
| 16384 × 64 | 2.556 / 7.467 | 1.746 / 4.092 |
| 16384 × 256 | 6.011 / 9.824 | 4.523 / 6.628 |
| 16384 × 512 | 10.864 / 13.906 | 8.267 / 10.125 |

All rows converged with matching status across the 24 configurations. CPU
was not consistently faster for longer decays: 128 × 512 varied from 0.89×
to 1.05× Metal throughput across runs. The conservative cutoff leaves some
wins unclaimed for large batches. No general crossover is claimed beyond this
sweep, on other chips or for difficult starts. Use the benchmark to compare
forced arms on your machine, not as a wall-clock test gate.

A separate M4 Pro release check (`python benchmarks/optimize/bench_fit_routing.py`,
default grid, seven repeats) found matching statuses and full convergence in
all 40 configurations. Auto selected the lower median time in 37. All three
exceptions had 512 samples: Metal won for 128 Gaussians, while CPU won for
1,024 and 16,384 decays. Routing is a heuristic, not a runtime timing search.

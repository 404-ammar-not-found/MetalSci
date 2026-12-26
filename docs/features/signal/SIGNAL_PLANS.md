# Fixed-grid projection and fused spectral preprocessing

For repeated batches on the same grid, `BaselinePlan` keeps the polynomial
basis instead of rebuilding it. `SpectralPlan` also keeps the smoothing
coefficients. On Metal it performs smoothing, baseline subtraction and peak
detection in one custom kernel per batch, returning **both** corrected spectra
and a boolean mask. The grid can be irregular for the baseline; smoothing
always uses equally spaced **sample indices**, not physical distances.

```python
import mlx.core as mx
from metalsci import signal

x = mx.linspace(-1, 1, 513)
y = 3 + x + x*x + mx.exp(-((x + .5) / .04)**2)
project = signal.BaselinePlan(x, degree=2, device='metal')
plan = signal.SpectralPlan(x, 15, 3, degree=2, device='metal')
raw_corrected = project(y)                 # no smoothing
clean, mask = plan(y, height=.5)
more, peaks = plan(mx.stack([y, 2*y]), height=.7)
mx.eval(raw_corrected, clean, mask, more, peaks)
```

For one batch, `signal.spectral_preprocess(x, y, 15, 3, degree=2, height=.5)`
selects Metal if either array is MLX. Plans select the backend **once**, at
construction, from `x` or explicit `device`. Use `device='metal'` for a NumPy
grid with MLX batches. CPU plans reject MLX batches. All-host inputs return
NumPy arrays (float64 on CPU, float32 on Metal); any resident input gives
lazy MLX outputs. The NumPy path requires no MLX and uses the standalone
arithmetic. Forced Metal never substitutes NumPy or an unfused pipeline.

## Invariants and limits

* See [signal operations](SIGNAL.md) for the input, rank and peak contracts.
  Plans accept changing batch axes but a fixed last-axis length. The stored
  basis costs O(samples × degree), not a dense samples-by-samples projector.
  Construction uses the same scaled discrete orthogonal basis, including the
  32-epsilon rank cutoff. Rank failure gives NaN residuals and no peaks.
* The fused path supports 1–4096 samples, odd windows up to 63 and degree
  0–8 below sample count. Larger cases raise; use the standalone operations
  for those. A bounded window-by-window table from host float64 QR supplies
  the center and `interp` edge rows. A full-order fit bypasses smoothing.
* One threadgroup holds one spectrum in shared memory. Safe-math Metal uses
  explicit FMA, SIMD reductions on centered data and barriers before neighbor
  comparisons. No smoothed batch is written to device memory. Grid setup,
  type conversions and making strided inputs contiguous may require additional
  work outside the kernel. The first evaluation includes setup and compilation.
* Dotting uncentered samples with rounded filter rows produced false peaks on
  a flat spectrum at height zero. The kernel instead dots differences from the
  window center and adds it back, preserving constants and order-zero ties.
  Reduction order and edge factorization differ from the standalone pipeline:
  expect f32 rounding differences, **not** bitwise identity. Near ties or
  cutoffs can change masks; comparisons are strict on the returned residuals,
  with inclusive height and excluded endpoints.

## Reproduce

Run `python -m pytest tests/python/signal/test_signal.py tests/python/signal/test_signal_plan.py`
and `python benchmarks/signal/bench_signal_plan.py` with the MLX extra. Apple M4 Pro,
sequential benchmarks, median milliseconds of 10 warm
resident calls after two warmups, 1024 samples, window 15, order 3, degree 2:

| Rows | Baseline | Baseline plan | Three operations | Fused plan |
|---:|---:|---:|---:|---:|
| 1 | 0.510 | 0.249 | 0.549 | 0.168 |
| 256 | 0.577 | 0.350 | 0.847 | 0.154 |
| 4096 | 1.015 | 0.844 | 1.657 | 0.440 |

Timings include graph construction and `mx.eval`, not plan construction,
initial array creation or readback. Both pipeline arms evaluate both outputs.
Baseline plan results matched standalone exactly; the largest absolute fused
residual difference was 1.3e-6 and no mask bits differed on these Gaussian lines.

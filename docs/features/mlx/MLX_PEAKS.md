# GPU-resident multi-peak fitting with MLX

`metalsci.mlx.fit_peaks` keeps spectra, peak detection, fitting and diagnostics on
the GPU. This avoids converting a resident spectral cube to NumPy for initial
estimation and transferring the fitted arrays back. Requires the optional MLX
extra; importing `metalsci` alone does not import MLX.

```python
import mlx.core as mx
from metalsci.mlx import fit_peaks

x = mx.linspace(-5, 5, 211)
y = sum(mx.exp(-.5*((x-c)/.6)**2) for c in (-.5, .5))  # unresolved doublet
r = fit_peaks(x, y, 2)
mx.eval(r.status, r.centers)  # caller chooses when to synchronize
# Or seed manually; the number of components is inferred.
s = fit_peaks(x, y, initial=mx.array([[1., -.45, .55], [1., .45, .55]]))
```

## Contract and limits

- Shared increasing `x[samples]`, `y[..., samples]`, one to three components,
  `background='constant'` or `'linear'`, `max_iter=60` (1–256). Supply
  `n_peaks` or `initial` broadcastable to `[..., peaks, fields]`. Gaussian
  (default) fields: height, center, sigma; `model='lorentzian'`: height, center,
  HWHM; `model='voigt'`: area, center, sigma, gamma. Widths must be positive.
- Automatic starts target positive peaks. MLX operations subtract an edge
  baseline, smooth, suppress nearby maxima and split the half-height band if
  maxima are missing. Use explicit starts for dips or difficult mixtures.
  Detection is a heuristic, not a component count estimator or global optimizer.
- One SIMD group per spectrum runs the [shared projected LM solver](../optimize/MULTI_PEAK.md)
  with safe math through `mx.fast.metal_kernel`. Each trial re-solves signed
  amplitudes and background. The undamped rank check is unchanged. There is no
  CPU fallback. Wheel resources contain the same two Metal files used by CMake.
- The lazy `PeakFitResult` (`backend='mlx'`) has center-sorted `centers`,
  `amplitudes`, `widths` (Voigt adds a final sigma/gamma axis), `background`
  (intercept, optionally slope), `residuals` (data minus fit), `rss`, `iterations`
  and `status`. Interpret only `converged` rows: 0 success, 1 proposal limit,
  2 invalid data/start/arithmetic, 3 flat or ill-conditioned, 4 stalled.
- Unlike host `optimize.fit_peaks`, normalization, physical outputs and RSS are
  f32 too. Rounding can change starts or convergence. Recenter large coordinates
  before converting to f32 and rescale extreme signals to avoid RSS overflow.
  Bad grid values (including collapsed spacing) set status 2 for all rows rather
  than synchronizing to raise. Shape errors raise immediately.

## Reproduce

```sh
python -m pytest tests/python/mlx/test_mlx_peaks.py tests/python/optimize/test_fit_peaks.py
python benchmarks/mlx/bench_mlx_peaks.py --batch 2048 --repeat 5
```

Apple M4 Pro, MLX 0.32.5, sequential workloads: median warmed time
for 2,048 noisy Gaussian doublets × 201 samples with linear backgrounds.
The resident measurement excludes input creation and evaluates all outputs.
The host API includes its normal NumPy preparation and output work.

| Starts | Host-facing Metal | Resident MLX |
|---|---:|---:|
| Automatic | 9.12 ms | 4.73 ms |
| Explicit | 5.46 ms | 3.52 ms |

All four runs converged on every row, maximum absolute center error 0.00169
against the noiseless centers. These timings are not a routing threshold.

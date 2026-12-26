# Fitting images, spectra and custom models

`metalsci.optimize.curve_fit` preserves the leading batch dimensions. Each row is
an independent fit. Check `result.converged` before using fitted parameters. The
[original API](CURVE_FITTING.md) explains status codes, MLX and trace file I/O.

## Models and routing

| Model | Parameters in order | Default backend |
|---|---|---|
| `gaussian` | peak height, center, sigma, offset | Metal |
| `exponential` | amplitude at x=0, tau, offset | Metal |
| `lorentzian` | peak height, center, half-width at half maximum, offset | Metal |
| `gaussian2d` | peak height, cx, cy, sigma_x, sigma_y, offset | Metal |
| `voigt` | **area**, center, Gaussian sigma, Lorentzian half-width, offset | Metal |
| `model(x, *params)` | explicit `initial` required; return a 1D sample vector | SciPy |

The table assumes omitted `backend` and linear loss. Explicit `backend='auto'`
opts into [CPU routing](CPU_FIT_ROUTING.md) for plain Gaussian and exponential
fits without a precision override. Robust losses default to SciPy; explicit
Metal or `precision='f32'` supports Huber and soft L1 for built-ins.

The [Metal Voigt function](VOIGT.md) evaluates a Faddeeva approximation,
not a pseudo-Voigt mixture. The CPU reference uses `scipy.special.voigt_profile`. Widths and lifetimes are positive. For peaks or dips the NumPy
initializer uses an edge baseline, the largest absolute deviation and the
half-height extent (contrast moments for images). For decays it estimates the time to fall to 1/e above the
last sample. These are guesses: clipped peaks, weak signals, overlapping peaks or
very short time windows often need an explicit starting point.

```python
import numpy as np
from metalsci.optimize import curve_fit

x = np.linspace(-4, 4, 41)
y = np.linspace(-3, 3, 27)
image = 2*np.exp(-0.5*(((x-.61)/.5)**2 + ((y[:, None]+.3)/.9)**2)) + .25
r = curve_fit('gaussian2d', (x, y), np.stack([image, image*2]), backend='metal')
print(r.params[r.converged, 1:3])  # (cx, cy) for each successful image
```

Images have shape `[..., len(y), len(x)]`, not transposed. There is no rotation
parameter. All traces/images use one shared grid. The Metal kernel computes
analytic derivatives, normalized normal equations and damped Cholesky steps
within one SIMD group per fit. Normal equations can amplify conditioning issues.
A converged local fit is not proof of a physically meaningful model.

## Weights, uncertainty, bounds and robust losses

All five built-in models support inverse-variance weights, box bounds and
covariance directly on Metal with linear loss. Automatic initial guesses and
input validation run on the host. A bound-active variable with an outward
gradient is held fixed while solving in the free subspace. Proposals are
projected into the box. At convergence, lanes solve for columns of the inverse
scaled normal matrix. This float32 estimate is sensitive to ill conditioning;
compare with `backend='scipy'` for difficult data. Use the `fit` extra for
custom functions and SciPy fits. Explicit Metal also supports
[Huber and soft L1](FIT_RELIABILITY.md) without SciPy. An explicit
`backend='metal'` rejects incompatible options rather than silently falling back.

```python
x = np.linspace(0, 5, 51)
sigma = .02 + .01*x
measurements = 1.5*x + 2 + np.random.default_rng(5).normal(0, sigma)

def line(x, slope, intercept):
    return slope*x + intercept

r = curve_fit(line, x, measurements, [1, 1], weights=1/sigma**2,
              covariance=True, absolute_sigma=True)
print(r.params, r.stderr, r.covariance)
robust = curve_fit(line, x, measurements, [1, 1], bounds=([0, -np.inf], [2, np.inf]),
                   loss='huber', f_scale=.05)
```

- Weights broadcast to the observations. Use finite, nonnegative inverse
  variances. Zero weights remove residuals from the objective, not from the
  initializer or input validation. `rss` always reports the **unweighted**
  squared error on all observations. `objective` is twice SciPy cost, including
  weights and loss, and equals RSS for plain fits. `f_scale` is in weighted residual units.
- Bounds are scalar or per parameter, shared across fits. Automatic guesses
  are clipped; infeasible explicit guesses give status 2. Loss choices are
  `linear`, `soft_l1`, `huber`, `cauchy`, `arctan`.
- Covariance is a local linear approximation (SciPy uses the SVD of the weighted
  Jacobian; Metal uses normalized Cholesky). By default it is scaled by weighted RSS / (positive-weight sample
  count − parameter count). Set `absolute_sigma=True` for known variances.
  `stderr` is the square root of its diagonal. Failed fits, active constraints
  and undefined relative scaling yield NaNs. Robust losses reject covariance.
- `max_iter` limits Metal or native CPU proposals or SciPy function evaluations (`nfev`),
  not Jacobian evaluations. `iterations` uses those same conventions.

## Precision

With the default backend or explicit `auto`, `precision='f32'` forces Metal and
`precision='f64'` forces SciPy. Explicit [native CPU](CPU_FIT_ROUTING.md) supports
both arithmetic types for plain Gaussian and exponential fits.
`precision='refined'` starts from successful Metal Gaussian or exponential fits,
then forms residuals and analytic Jacobians in host float64 and solves scaled
Gauss–Newton corrections using [three-limb Metal arithmetic](../linalg/REFINED_BATCH.md).
Up to eight extra corrections count toward `iterations`; a small correction is
required even if RSS no longer changes measurably. This is **not** native Metal
float64, a guarantee of accurate parameters, or a speed claim. Use float64
measurements to retain precision. Original failed rows are not retried on CPU.
[JAX and MLX gradients](FIT_GRAD.md) are separate from this refinement path.

## Measurements and reproduction

M4 Pro, seed 42, noise standard deviation 0.003, 10,000 synthetic fits with
automatic guesses, median of seven warmed host-to-host calls. The independent
SciPy comparison covers the **first 100** fits, not the full batch.

| Model | Samples | Time | Converged | Max absolute parameter difference vs SciPy |
|---|---:|---:|---:|---:|
| Lorentzian | 65 | 4.53 ms | 10,000 | 2.17e-5 |
| Gaussian image | 21 × 21 | 36.52 ms | 10,000 | 5.95e-6 |

For 10,000 synthetic Voigt spectra (97 samples, seed 15, noise σ=0.001),
the weighted Metal fit with automatic initialization and covariance took 19.85 ms
including host transfers. All fits converged. On the first 100 versus SciPy,
maximum absolute parameter difference was 6.45e-6 and maximum relative standard
error difference was 2.02e-5. This is a single peak shape with independent noise,
not a guarantee across arbitrary width ratios. Subtracting rounded Voigt heights
stalled 12 of 40 noisy fits in an early check. Near the minimum, the solver now
uses the analytic tangent for tiny trial changes, then checks the actual undamped
step at the new parameters. A predicted decrease alone never means convergence.

Subtracting rounded predicted heights stalled 8 of 10,000 Lorentzians. Computing
the difference of the two rational profiles directly removed those stalls without
relaxing convergence. Tests also compare covariance to analytic weighted linear
regression and require refined noiseless parameter error below 2e-12 on fixed cases.

```bash
.venv/bin/python benchmarks/optimize/bench_fit_peaks.py
.venv/bin/python benchmarks/optimize/bench_voigt.py
.venv/bin/python examples/scientific/fit_curves.py --batch 1000 --auto --precision refined
.venv/bin/python -m pytest tests/python/optimize/test_advanced_fit.py tests/python/optimize/test_metal_fit_options.py -ra
```

# Robust Metal fits and noisy image patches

```python
import numpy as np
from metalsci.optimize import curve_fit

x = np.linspace(-4, 4, 101)
y = 2*np.exp(-.5*((x-.2)/.7)**2) + .1
y[12] += 10
r = curve_fit('gaussian', x, y, backend='metal', loss='huber', f_scale=.05)
print(r.status, r.params, r.rss, r.objective)
```

Explicit Metal (`backend='metal'` or `precision='f32'`) supports `huber`
and `soft_l1` on all five built-ins, including inverse-variance weights and
box bounds. No SciPy dependency or fallback on this route. Without an explicit
backend or precision, robust losses use SciPy. Explicit `backend='auto'` opts
eligible plain linear fits into [native CPU routing](CPU_FIT_ROUTING.md#selection-contract).
Custom models, Cauchy and arctan require SciPy. Robust covariance is rejected.
Check `converged` per row; batch axes are preserved. Only Huber and soft L1
automatic starts use a short host median filter **for the seed**, never the
fit. Supply `initial` for undersampled features or clustered outliers.

For `a = sqrt(weight)*abs(residual)` and positive normal float32 `c = f_scale`,
`objective` sums the following terms (twice SciPy cost):

- linear: `a²`;
- Huber: `a²` up to `c`, then `c*(2*a-c)`;
- soft L1: `2*c*(hypot(c,a)-c)`, evaluated by rationalizing the difference.

The SciPy soft L1 path also rationalizes the objective during optimization.
For `h = hypot(c,a)` its derivatives with respect to `a²` are `c/h` and
`−c/(2h³)`, so large scales approach linear least squares without subtracting
nearly equal values.

`rss` remains unweighted, including zero-weight observations. The Metal
kernel uses the derivative with respect to squared residual to weight the
scaled Gauss–Newton equations. Acceptance uses the **secant** of the loss
between the old and proposed residual, not the frozen weights or raw RSS.
The test with a spike at the peak requires accepting a step that increases RSS.
For tiny Voigt proposals the existing analytic tangent still approximates the
profile change. The reported objective is recomputed at the returned parameters,
including on iteration limits; rows rejected before evaluation report infinity.

## Measurements

`python benchmarks/optimize/bench_fit_reliability.py` fits 2,048 noisy Gaussian traces
of 129 samples with one spike each and common starting strategy. All converged.
P90 absolute center errors were 0.09864 (linear), 0.00189 (Huber), 0.00193
(soft L1). Median warmed end-to-end times on M4 Pro were 2.37, 1.20 and
1.36 ms respectively. These timings depend on the spikes and starting guesses.

`python examples/scientific/validate_measurements.py` reproduces the [ImageJ protocol](../engineering/MEASUREMENTS.md).
The old result was 42/152 Metal successes with 44 stalls. Subtracting rounded
Gaussian predictions obscured small improvements on noisy patches. Computing
exponent changes from parameter differences and using a short `expm1` series
near zero gave **103/152**, no stalls, with the old initializer. Increasing
its budget to 120 proposals reached 127 but still had 16 rank losses.
Instead of increasing the default budget, we replaced image half-height spans
(which can bridge multiple structures) with centroids and RMS radii weighted by
squared contrast above one quarter of peak contrast, floored at one grid step
for widths. Halving those radii lost six previously successful fits.

With the new seeds and unchanged 40-proposal limit **113/152** converged on
Metal (29 limits, 10 rank losses), 121 on SciPy, 105 on both. Absolute center
coordinate differences on shared successes: median 0.0000122 px, p90 0.0000778,
max 0.00288. The success sets changed: this is not a claim of improved localization
accuracy. No QR replacement or relaxed convergence test; normalized float32
normal equations remain sensitive to conditioning. Not every cell is a single
axis-aligned Gaussian. Inspect failures and residuals before using centers.

Run `python -m pytest tests/python/optimize/test_fit_reliability.py` after rebuilding.

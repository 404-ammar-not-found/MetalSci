# Overlapping peaks on a shared spectral axis

`metalsci.optimize.fit_peaks` estimates **one to three** components of the same
family per spectrum. A common use is mapping spectral shifts even where two
bands merge into one local maximum. No SciPy or JAX dependency for fitting.

```python
import numpy as np
from metalsci.optimize import fit_peaks

x = np.linspace(-5, 5, 201)
y = 2*np.exp(-.5*((x+.5)/.6)**2) + 1.5*np.exp(-.5*((x-.5)/.6)**2) + .03*x
r = fit_peaks(x, y, 2, background='linear', backend='metal')
if r.converged:
    print(r.centers, r.amplitudes, r.widths, r.background, r.rss)
```

Use finite, strictly increasing `x[samples]` and `y[..., samples]`. All batch
axes survive. Pass `n_peaks` for automatic starts, or pass `initial` with last
two axes `[peaks, fields]` (broadcastable over batch axes). For example,
`initial=[[2, -.6, .5], [1, .6, .5]]` replaces the count in the example.
Components are returned in increasing center order, not seed order.

| `model` | fields | reported `widths` |
|---|---|---|
| `gaussian` (default) | height, center, sigma | `[..., peaks]` |
| `lorentzian` | height, center, HWHM | `[..., peaks]` |
| `voigt` | area, center, sigma, gamma | `[..., peaks, 2]`, Gaussian sigma then Lorentzian HWHM |

`amplitudes` and `centers` end in the peak axis. Amplitudes are signed;
Voigt uses the area-normalized profile as in `scipy.special.voigt_profile`.
`background` defaults to `'constant'` (returns `[intercept]`); `'linear'`
returns `[intercept, slope]` in original coordinates, `intercept + slope*x`.
`residuals` are data minus model, `rss` their sum of squares over samples.
Use only `status == 0` (`converged`); other codes are 1 proposal limit
(`max_iter=60`, range 1–256), 2 invalid row/start/arithmetic, 3 flat or
ill-conditioned, 4 stalled. `iterations` counts accepted and rejected proposals.

## Method and limits

* NumPy normalizes each spectrum to unit half-range and centers/scales the grid
  **before** casting to f32. Automatic starts use smoothed positive local maxima
  above an edge baseline, splitting the half-height band for unresolved shoulders.
  Specify starts for absorption, weak shoulders or widely different widths.
  The count is supplied, not inferred from noise. Local convergence does not
  establish uniqueness, model adequacy or correct component tracking.
* Both `auto` and `metal` execute a separate safe-math kernel with one 32-lane
  SIMD group per spectrum. The fit never retries on CPU. The kernel reuses
  `voigt.metal` and its analytic derivatives. NumPy restores units, sorts and
  summarizes residuals. The existing single-peak `curve_fit` ABI is unchanged.
* **Variable projection:** solve amplitudes and background at initialization and
  every trial shape. Input amplitudes are placeholders, not constraints. Solve
  the scaled joint normal equations with linear columns first and LM damping
  only on center/width columns. Eliminating the linear block gives the projected
  Gauss–Newton step (approximate reduced Jacobian, omitting the residual-dependent
  term). Reject nonpositive widths. Undamped normalized Cholesky pivots at or
  below `1e-5`, zero columns and component RMS below `1e-6` of the data half-range
  flag rank loss. These are f32 diagnostics, not an SVD condition estimate.
* Two numerical pitfalls: correcting a huge starting amplitude by subtraction
  gave a false success (height 1024 instead of 1 from a `1e10` seed); the first
  projection now solves from zero. Direct differences of rounded trial profiles
  stalled 15 of 2304 noisy pixels below. Within a small relative neighborhood
  the gain now uses analytic tangents; success still requires a fresh undamped
  step test on the actual model. All 2304 pixels then converged.

## Reproduce

```sh
python -m pytest tests/python/optimize/test_fit_peaks.py
python examples/scientific/hyperspectral_peaks.py  # add --plot for truth and recovered maps
python benchmarks/optimize/bench_multi_peak.py --scipy 64
```

On M4 Pro, all 2,304 pixels converged. The 48×48 synthetic
map had center RMSE **0.00359 nm** and height RMSE **0.00242**. For 2048 noisy
201-sample Gaussian doublets including linear background, median of five warm
end-to-end calls was **9.92 ms** automatic or **6.39 ms** explicit; all rows
converged. Independent f64 SciPy `least_squares` jointly fit the first **64**
rows in **66.92 ms**, maximum center difference **6.06e-6** (different batch
sizes, not a speedup ratio). Tests compare all three families with independent
SciPy optimization, including parameters, residual reconstruction and RSS.

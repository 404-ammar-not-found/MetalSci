# Bootstrap intervals and model comparison

On 100 independent noisy Gaussian peaks, nominal 95% intervals contained the
true center **93/100** times with parametric draws and **92/100** with residual
draws. All 25,000 refits per method converged. These are fixed-seed checks on
one well-resolved signal, not a coverage guarantee. A local covariance alone
does not measure how frequently nonlinear refitting fails or yield asymmetric
percentile intervals.

## Worked example

Run `python examples/scientific/fit_inference.py`. A unit Gaussian centered at 0.3 with
width 0.8 is sampled on 97 points with independent Gaussian noise of known
standard deviation 0.03. The same observations and noise scale are used for
both candidate fits:

```python
import numpy as np
from metalsci.stats import bootstrap, compare_models

x = np.linspace(-4, 4, 97)
y = np.exp(-.5*((x-.3)/.8)**2) + np.random.default_rng(42).normal(0, .03, x.size)
c = compare_models(['gaussian', 'lorentzian'], x, y, sigma=.03)
assert np.isfinite(c.bic).all()  # inspect c.fits[i].status if not
model = c.models[c.bic.argmin()]
r = bootstrap(model, x, y, sigma=.03, n_resamples=2000, seed=123)
print(r.n_converged, r.lower[1], r.upper[1])
```

Gaussian won (BIC −427.11 vs −294.93; AIC −437.41 vs −305.23). The center
estimate was 0.2936; the parametric interval was [0.2766, 0.3096]. Switching
to `method='residual'` **without** `sigma` gave [0.2808, 0.3057]. Both used
2,000 successful draws. These intervals condition on the chosen model; they
do not include selection uncertainty.

## Contract and assumptions

- Shared `x[samples]`, `y[..., samples]`; more observations than parameters.
  Bootstrap accepts all five [built-ins](ADVANCED_FITTING.md), including
  `gaussian2d` with `(x_axis, y_axis)` and `y[..., height, width]`. Images
  resample pixels as independent observations. Comparison requires distinct
  1D candidates, with optional `initials={name: initial}`. No custom functions,
  weights, bounds or robust losses. Use finite data on scales suitable for f32.
- `backend='metal'` (default) and `'auto'` both force the existing Metal
  optimizer for originals and refits. Errors propagate. Sampling, prediction
  and summaries run on the host. Voigt bootstrap prediction uses the existing
  lazy SciPy `voigt_profile`; other paths require only NumPy and MetalSci.
- Parametric draws add independent normal noise to the fitted mean. `sigma`
  is a known positive standard deviation, scalar or broadcast over **batch**
  axes only. If omitted, estimate variance by RSS/(n−p). Residual draws sample
  centered residuals with replacement **within each curve**, no leverage
  correction. Neither method handles correlated or heteroscedastic errors.
- Each refit starts at the original solution. The seed drives NumPy draws in
  replicate-major order over valid flattened rows. Chunk boundaries do not
  affect the stream for a fixed batch. `chunk_size` bounds refit rows per
  dispatch; sample temporaries scale as chunk × n plus the original batch.
  Exact quantiles retain `samples[..., replicate, p]` and `status[..., replicate]`.
- Inspect `fit.status`, `n_converged` and refit codes (same as `FitResult`,
  −1 for skipped originals). Failed draws are NaN, never initial guesses.
  `lower` and `upper` have shape `[..., p]`, equal-tailed marginal quantiles
  of successful draws only. Below `min_success` (default 0.8) or two successes
  bounds are NaN. Even above that threshold, selective failures can bias them.
- Comparison returns `aic` and `bic` with final candidate axis in input order.
  With known variance v, −2 log L = n log(2πv) + RSS/v and k = p. Otherwise
  each candidate estimates v = RSS/n (MLE, **not** the bootstrap estimate),
  k = p+1. AIC adds 2k and BIC adds k log n. Lower wins. Failed fits and
  unbounded likelihoods (zero RSS with unknown variance) are NaN; check
  finiteness before ranking. Tiny RSS can be dominated by f32 rounding.

## Reproduction

`python benchmarks/stats/bench_stats.py` on Apple M4 Pro, median of three warm
end-to-end calls, 100 × 250 refits × 97 samples. All 25,000 refits converged for each
configuration. The nominal 95% intervals covered 93/100 true centers for
parametric resampling and 92/100 for residual resampling in this seeded run:

| Refits per dispatch | Parametric | Residual |
|---:|---:|---:|
| 100 | 71.6 ms | 66.6 ms |
| 1,024 | 25.6 ms | 23.6 ms |
| 25,000 | 21.4 ms | 21.1 ms |

Before buffer reuse and vectorized percentiles, the same default-chunk
benchmark measured 32.3 ms parametric and 31.6 ms residual. Bootstrap draws
now reuse their private noise array. When all refits converge,
percentiles use a single vectorized quantile reduction. Otherwise the NaN-aware
path excludes failed refits and still enforces the minimum success fraction.

One dispatch per replicate was slower than grouping replicates. The default
1,024 trades a little time for smaller temporary arrays than a single full
batch. The benchmark checks identical parameter draws across all three sizes.
Run `python -m pytest tests/python/stats/test_stats.py` for explicit draw/refit
references, coverage, likelihood penalties, forced failures and negative controls.

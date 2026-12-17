# GPU-resident bootstrap for MLX curve fits

`metalsci.mlx.bootstrap` keeps synthetic observations, refits and percentile
bounds on the GPU. Use it when the data or the downstream analysis already
live in MLX. The NumPy `metalsci.stats.bootstrap` API is unchanged.

```python
import mlx.core as mx
from metalsci import mlx

x = mx.linspace(-4, 4, 97)
y = mx.exp(-.5*((x-.3)/.8)**2) + .03*mx.random.normal((64, 97), key=mx.random.key(7))
r = mlx.bootstrap('gaussian', x, y, [1, .3, .8, 0], seed=123,
                  method='residual', n_resamples=256, chunk_size=4096)
mx.eval(r.lower, r.upper)  # [64, 4] each
```

`initial` is required and broadcasts over the batch axes of `y[..., n]`.
Use Gaussian `[amplitude, center, width, offset]` or exponential
`[amplitude, decay_time, offset]` with a shared `x[n]` and `n > p` parameters.
Refits start at the original solution and use the same safe-math Metal
`mlx.curve_fit` kernel (`max_iter=40` by default). GPU errors propagate.

- `method='parametric'` (default): independent normal errors, standard
  deviation `sqrt(RSS/(n-p))` or supplied `sigma` broadcast over batch axes.
- `method='residual'`: sample centered residuals with replacement within
  each trace, using `mx.random.randint`. No `sigma`. Both methods assume
  independent errors; neither is a block bootstrap.
- `BootstrapResult.fit` is the original fit. `samples[..., replicate, p]`
  is NaN for rejected refits. `status[..., replicate]` carries solver codes
  or -1 for a failed original, nonfinite RSS or invalid supplied scale
  (nonpositive/nonfinite in f32). This per-row mask avoids reading values on
  the host. `n_converged` counts zeros. `lower` and `upper` are equal-tailed,
  linearly interpolated f32 percentiles of successful refits only. Both are
  NaN below two successes or `min_success` fraction (default .8).
  Defaults: `confidence=.95`, `n_resamples=1000`, `chunk_size=1024`.

## Reproducibility and memory

Supply an unsigned 64-bit integer `seed`. Split `mx.random.key(seed)` into
`n_resamples * batch` keys once, in replicate-major, flattened batch order,
including failed rows. Each key generates one trace via a vectorized MLX
random call. Changing chunk size leaves the stream unchanged; changing
batch shape/order or replicate count can change it. No global RNG state is
needed. Expect repeatability for the same inputs, MLX version and GPU, not
NumPy RNG parity or bit agreement across releases. Generation, model
predictions and bounds use f32, unlike NumPy host sampling in float64.

Each chunk contains at most `chunk_size` refits **total**, not per curve.
`mx.eval` synchronizes each chunk without copying samples to Python; bounds
can still be lazy. Synthetic trace workspace scales as `chunk_size * n`,
not `batch * n_resamples * n`. Original data and predictions, all keys,
parameter samples, statuses and percentile sorting storage remain resident.
The output must fit signed 32-bit indexing; `n_resamples` and residual-mode
trace length are limited to 2²⁴ for f32 ranks and random integer resolution.

## Measurement

Run `python benchmarks/bench_mlx_bootstrap.py` (requires MLX and a local
Metal build). Median of five warm calls including original fit, generation,
16,384 refits and bounds; inputs already on each backend, MLX synchronized.
64 Gaussian traces × 97 observations, 256 replicates, chunks of 4096.
Provisional concurrent local run (MLX 0.32.5), all refits converged:

| Method | NumPy generation + Metal fits | Resident MLX |
| --- | ---: | ---: |
| Parametric | 15.07 ms | 3.96 ms |
| Residual | 15.53 ms | 4.15 ms |

These are end-to-end comparisons of different RNG and precision pipelines,
not isolated RNG speedups. Recheck with the intended batch and chunk size.
Run `python -m pytest tests/python/test_mlx_bootstrap.py` for explicit
keyed refit comparisons, chunk invariance and failure controls.

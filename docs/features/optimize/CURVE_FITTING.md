# Fit batches of peaks and decays on Apple Silicon

For 1,000 noisy Gaussian traces, a Python loop over SciPy float64 `least_squares`
took 410 ms on an M4 Pro. The MetalSci float32 batch took 2.14 ms. These numbers
compare two ways to complete the task, **not** equivalent precision, a vectorized
CPU solver or raw hardware throughput. Metal failures never fall back to CPU.
For plain Gaussian and exponential fits, `backend='auto'` opts into
[native CPU routing](CPU_FIT_ROUTING.md); omitting it keeps the Metal default.

## Fit your own measurements

Every trace uses the same one-dimensional `x` grid. The last axis of `y` is the
sample axis. All other dimensions are preserved, so an image stack `[H, W, T]`
yields `[H, W, 3]` exponential parameters. Omit `initial` for automatic NumPy estimates, or pass a single guess or
a broadcastable array of guesses. Center and scale large coordinates to avoid losing differences
when converting to float32. Choose starting values close to the expected peak or
decay; start with nonzero amplitude and strictly positive width or lifetime.

| Model | Formula | Initial and output parameter order |
|---|---|---|
| `gaussian` | A exp(−½((x−c)/σ)²) + b | A, c, σ, b |
| `exponential` | A exp(−x/τ) + b | A, τ, b |

```python
import numpy as np
import metalsci as ms

x = np.linspace(0, 5, 64)
y = np.exp(-x / np.array([[0.7], [1.2]])) + 0.05
result = ms.optimize.curve_fit('exponential', x, y, initial=[1, 1, 0])
tau = np.where(result.converged, result.params[..., 1], np.nan)
print(tau)  # approximately [0.7, 1.2]
np.savez('traces.npz', x=x, y=y, initial=[1, 1, 0])
```

```bash
.venv/bin/python examples/scientific/fit_curves.py --model exponential --input traces.npz --output fits.npz
.venv/bin/python examples/scientific/fit_curves.py --batch 100000 --plot peaks.png
```

The example saves `params`, `rss` (sum of squared residuals), `iterations`, `status`,
`converged` and `model`. It exits nonzero if any trace failed; results are still saved.
`--plot` needs Matplotlib. Status 0 means the undamped step met the convergence
criterion, 1 is the proposal limit (`max_iter=40`, allowed 1–256), 2 indicates invalid
inputs or arithmetic, 3 denotes flat data or numerical rank loss, and 4 means
stagnation (no improving step or an unrepresentable center correction). **Mask failed rows**: parameters may be the initial
guess or last iterate. Inspect residuals even for successful rows; a local minimum
need not describe the data well. See [advanced fitting](ADVANCED_FITTING.md) for additional models, uncertainty,
weights, constraints, CPU options and hybrid refinement. [Differentiable fits](FIT_GRAD.md)
use separate JAX and MLX entry points. The remainder describes the original two
Metal models with explicit initial guesses.

## Stay on the GPU with MLX

Install `uv pip install --python .venv -e '.[mlx]'` alongside the native build.
MLX is optional. The following evaluates the same example without host staging
between fitting and downstream calculations:

```python
import mlx.core as mx
from metalsci import mlx

x = mx.linspace(0, 5, 64)
y = mx.exp(-x / mx.array([[0.7], [1.2]])) + 0.05
r = mlx.curve_fit('exponential', x, y, [1, 1, 0])
tau = mx.where(r.converged, r.params[..., 1], float('nan'))
mx.eval(tau)
```

The MLX adapter reuses the solver source embedded in `libmetalsci.dylib` and
launches it with MLX's own buffers. MLX may cast or materialize contiguous arrays.
The NumPy path copies inputs and outputs once per call. Both paths keep every
iteration of each fit on Metal, without Python callbacks or per-step submissions.

## Algorithm and checks

One 32-lane SIMD group handles one fit. Lanes evaluate analytic derivatives over
disjoint samples and reduce the normal matrix, gradient and residual sum. A scaled
Cholesky solve checks rank before Levenberg–Marquardt damping. Rejected trials
increase damping; accepted trials decrease it. Termination tests the **undamped**
step against 2e-5 times the parameter magnitudes (offset uses at least |A|).
For plain Gaussian fits on Metal (including MLX) and native CPU f32/f64, the
center threshold is **2e-5 × σ**, independent of the coordinate origin. If only
the center exceeds tolerance but adding its correction rounds back to the same
value, status is 4, not success. Even an exactly represented grid may have an
unrepresentable optimum: subtract a nearby origin before conversion and fit
in local coordinates. This is not an accuracy guarantee. Normal equations can square
the condition number; use a float64 QR/SVD-based reference for difficult traces.

Comparing two separately rounded residual sums caused 298 Gaussian and 1,324
exponential stalls in an early 100k-curve sweep. Instead, accumulate the decrease
as Δmodel × (2 residual − Δmodel), using a short Taylor series for small exponent
changes. This avoids subtracting nearly equal predictions. Keep Metal safe math on.

## Choosing a baseline

The Python-loop comparison below does **not** establish a hardware advantage.
[Native C++ with Accelerate](CPU_FIT_BASELINE.md) beat host-backed Metal on both
models, and resident Metal beat this CPU baseline on exponential fits.

## Reproduce

```bash
.venv/bin/python benchmarks/optimize/bench_curve_fit.py --mlx  # omit --mlx for NumPy only
.venv/bin/python -m pytest tests/python/optimize/test_curve_fit.py -ra
ctest --test-dir build -R CurveFit --output-on-failure
```

M4 Pro, 64 samples, seed 42, synthetic independent noise σ=0.01. Medians after
warmup: seven GPU runs (including synchronization), three SciPy runs. Inputs and
plots are generated outside timing. MLX 0.32.5 inputs were already on the GPU.

| Model | NumPy → Metal → NumPy, 100k | MLX resident, 100k | Metal host, 1k | SciPy LM loop, 1k | Max absolute parameter difference, 1k |
|---|---:|---:|---:|---:|---:|
| Gaussian | 39.21 ms | 17.86 ms | 2.227 ms | 410.81 ms | 2.87e-5 |
| Exponential | 24.27 ms | 9.18 ms | 1.449 ms | 294.37 ms | 2.54e-5 |

All 100,000 traces per model reported convergence in this run. Only the first
1,000 per model were compared with SciPy in the benchmark. The tests independently
check fitted parameters and RSS at 17, 64 and 129 samples, rank loss, isolation of
invalid rows, limited iterations and MLX parity. Cold-start compilation costs extra.

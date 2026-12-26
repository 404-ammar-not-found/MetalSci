# Local host fit calibration

The [static CPU rule](CPU_FIT_ROUTING.md) sends both 1 and 128 decays of
length 1024 to Metal. On an M4 Pro the first took **0.0303 ms on CPU vs
0.3303 ms on Metal**, while the second favored Metal. Measure the shapes you
actually use rather than changing the default for everyone.

```sh
python benchmarks/optimize/calibrate_fit.py --output build/fit-profile.json
# Smaller grid with estimated rather than explicit starts:
python benchmarks/optimize/calibrate_fit.py --output build/estimated.json --estimate \
    --models exponential --batches 1 128 --samples 64 512 --reps 9
python -m pytest tests/python/optimize/test_fit_calibration.py tests/python/optimize/test_cpu_fit.py
```

```python
import numpy as np
from metalsci.optimize import curve_fit
from metalsci.optimize.calibration import use_fit_profile

x = np.linspace(0, 5, 1024, dtype='f')
y = 1.1 * np.exp(-x / .9) + .1
with use_fit_profile('build/fit-profile.json'):
    result = curve_fit('exponential', x, y, [1, 1, 0], backend='auto')
    print(result.backend, result.converged)
```

Both the scope **and** `backend='auto'` are required. No profile discovery,
startup timing, or per-fit file access. On scope entry the JSON is validated
and reduced to an immutable context-local table; the prior table is restored
on exit. Enter once around a loop. Missing files raise `OSError`; malformed,
future-dated, older than 30 days, or incompatible profiles raise `ValueError`.
Recalibrate after a device, architecture, OS release, NumPy or MetalSci version,
native dylib SHA-256 or profile schema change. Use trusted local files only.

Only plain host f32 Gaussian and exponential fits without a precision override
participate. Keys require exact model, flattened batch, samples, `max_iter`
(default 40), and start mode. No interpolation. Unknown keys and noisy or
close measurements use the original static rule. Omitted/forced backends,
explicit precision, advanced options and resident APIs are unaffected. Neither
arm retries a failed solve on the other. CPU and GPU results need not be
bit-identical; check each row's convergence, and force a backend for replay.

## Measurement and gates

The first command sweeps 18 cases from `examples.scientific.fit_curves.demo` (seed 42).
Each forced public call includes host transfers. Discard one warmup per arm,
then alternate order across nine pairs (`--reps` 5–101). Outside the timer,
check every pair including warmups: backend identity, all rows converged,
finite parameters and nonnegative finite RSS, parameter agreement (atol 6e-5,
rtol 4e-5), RSS agreement (rtol 1e-4), and independent float64 RSS (rtol 1e-4,
atol 1e-10) with RMS ≤ 0.05 for the 0.01-noise demo. Any failure aborts
without replacing the old file. A successful run replaces it atomically;
profiles do not accumulate measurements across runs.

Recompute the choice from stored samples, not a saved winner. Require the
median gap to exceed **both** 10% of the faster median and twice the sum of
the two median absolute deviations (MAD). Selected results, milliseconds
(median ± MAD), from the first command under concurrent load, **provisional**:

| Exponential rows × samples | CPU | Metal | decision |
|---|---:|---:|---|
| 1 × 1024 | 0.0303 ± 0.0032 | 0.3303 ± 0.0038 | CPU |
| 128 × 512 | 0.3059 ± 0.0078 | 0.3070 ± 0.0041 | retain static |
| 128 × 1024 | 0.5447 ± 0.0023 | 0.4016 ± 0.0281 | Metal |

All 18 cases passed quality checks. Not every median lead was reliable:
128 × 1024 Gaussians measured 0.7035 vs 0.9447 ms but Metal MAD alone was
0.4765 ms. The gate retained static routing. These are synthetic warm timings,
not a speed guarantee: concurrency, thermals, input layout/dtype, data and
start quality can change costs. Calibrate on an idle machine.

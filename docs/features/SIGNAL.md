# Spectral preprocessing on NumPy and MLX

For 4096 spectra of 1024 samples, returning to NumPy after each Metal operation
cost 2.97 ms end to end versus 1.73 ms keeping the pipeline on MLX. For one
spectrum even resident Metal lost to NumPy. Provisional Apple M4 Pro measurements
with concurrent workloads, median milliseconds over ten synchronized warm runs:

| Spectra | NumPy f64 | NumPy-facing Metal f32 | Resident MLX f32 |
|---:|---:|---:|---:|
| 1 | 0.069 | 0.833 | 0.536 |
| 256 | 1.819 | 1.242 | 0.470 |
| 4096 | 30.206 | 2.966 | 1.734 |

Run `python benchmarks/bench_signal.py` with the `mlx` extra. Each row uses a
quadratic background and shifted Gaussian lines. All three masks agreed on
these inputs; nearly tied neighbors or values near the cutoff can differ in f32.
Resident timing excludes initial input creation and final readback, includes
building the graph, uploading filter coefficients and evaluating the mask.

```python
import mlx.core as mx
from metalsci import signal

x = mx.linspace(-1, 1, 513)
centers = mx.array([-.4, .3])[:, None]
y = 3 + x + x*x + mx.exp(-((x - centers) / .05)**2)
smooth = signal.savgol_filter(y, 15, 3)
corrected = signal.baseline_correct(x, smooth, degree=2)
peaks = signal.find_peaks(corrected, height=.5)
mx.eval(corrected, peaks)  # one synchronization, both [2, 513]
```

Use NumPy arrays instead for pure NumPy execution. `device='auto'` follows
inputs, not size. Any MLX array selects lazy MLX on the GPU, with no conversion
of signal data to NumPy. `device='cpu'` rejects MLX inputs. `device='metal'`
requires MLX and a Metal GPU, even for NumPy inputs; all-host inputs give
host outputs and synchronize per operation. No native MetalSci dylib entry
points or changes to compiler math flags are needed.

## Numerical contract

Use nonempty finite real `y[..., samples]`, shared `x[samples]`, and values
and intermediates representable at backend precision. All batch axes survive.

* Smoothing assumes **uniform spacing**, odd positive window no longer than
  the spectrum and `0 <= polyorder < window_length`. A cached host float64
  QR of a Legendre basis gives the center convolution kernel and factored
  first/last window projections (SciPy `mode='interp'`). Only window geometry
  enters this setup. Intended for small windows; no derivatives or padding modes.
* Baseline subtraction fits **all samples**, including peaks. It is not robust
  background estimation: broad lines can be attenuated. Degree 0–8, less than
  the sample count. Coordinates may be irregular. Center the signal, scale x to
  [-1,1], build a discrete orthonormal basis by Gram–Schmidt and subtract its
  projection. No normal equations or per-spectrum solver. A basis norm at or
  below 32 machine epsilons produces NaNs instead of a host-side rank check.
  Avoid clustered or nearly singular grids; subtract large coordinate offsets
  before conversion to f32.
* Peak output is a **boolean mask**, not SciPy's index/property tuple. Require
  a finite scalar minimum absolute signal level (`y >= height`, not magnitude)
  and strict superiority to both neighbors. Endpoints and flat tops never qualify.
  No prominence or distance pruning. Use `np.flatnonzero` on a single host row
  if variable-length indices are needed.

Run `python -m pytest tests/python/test_signal.py` with SciPy and MLX for
edge interpolation, independent least squares, forced-device failure checks
and a noisy two-line batch compared with SciPy peak indices.

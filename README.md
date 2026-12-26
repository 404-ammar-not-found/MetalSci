# MetalSci

[Installation](#installation) · [Quickstart](#quickstart) · [Choose an API](#which-api-should-i-use) · [Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)

**Built for scientists, engineers and developers who want to use the GPU they already own.**

Metal has no native `float64`. **MetalSci** uses custom Metal kernels and iterative
refinement to solve small linear systems with near-float64 accuracy. It also provides
bitwise-reproducible reductions and differentiable GPU solvers for JAX.

![platform](https://img.shields.io/badge/platform-macOS%20·%20Apple%20Silicon-black)
![stack](https://img.shields.io/badge/C%2B%2B17%20·%20Metal%20·%20MPS%20·%20Python-blue)
![license](https://img.shields.io/badge/license-MIT-green)

On an **Apple M4 Pro**, MetalSci solved **100,000 independent 6×6 systems in 2.26 ms**
versus 70.1 ms for NumPy float64 (**31× faster**). In a separate accuracy test across
100,002 systems of size 2×2 through 8×8, median relative forward error was **4.8e-17**.
[See the benchmark, accuracy tests, and limits](docs/features/linalg/REFINED_BATCH.md).

The speedup applies to large batches of small systems. For a single dense positive-definite
system, CPU LAPACK was faster through N=8192, so the default solver uses the CPU.

[Install](#installation) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Documentation](https://404-ammar-not-found.github.io/MetalSci/) · [Runnable examples](https://404-ammar-not-found.github.io/MetalSci/examples/) · [Technical notes](docs/README.md)

## Fit 100,000 curves on a Mac

Fit Gaussian peaks or exponential decays with one GPU dispatch. On an M4 Pro,
100,000 noisy Gaussian curves with 64 samples each took **39.2 ms** from NumPy
arrays or **17.9 ms** from resident MLX arrays (warmed medians). This solver uses
float32. It returns parameters, residual sums of squares and a status for every fit.

For host arrays, an [optimized multicore C++ baseline](docs/features/optimize/CPU_FIT_BASELINE.md)
was faster than Metal for these two models. With resident MLX inputs, Metal won
on exponential traces. See [observed measurements](docs/features/engineering/MEASUREMENTS.md)
for convergence on spectroscopy, adsorption and microscopy data.

After [installation](#installation), run the demo or [fit your own data](docs/features/optimize/CURVE_FITTING.md):

```bash
.venv/bin/python examples/scientific/fit_curves.py --batch 100000 --output fits.npz --plot fits.png
```

Omit `initial` to estimate starting parameters. Metal also fits **Lorentzian spectra**
and **axis-aligned 2D Gaussian images**. The [advanced API](docs/features/optimize/ADVANCED_FITTING.md)
adds native Metal Voigt profiles, weights, bounds and covariance for built-in models.
Custom functions and robust losses default to SciPy. Explicit Metal also supports
[Huber and soft L1](docs/features/optimize/FIT_RELIABILITY.md). For plain Gaussian peaks and decays,
`backend="cpu"` selects native CPU and `backend="auto"` opts into
[host routing](docs/features/optimize/CPU_FIT_ROUTING.md). Use `precision="refined"` for
hybrid float64/Metal corrections or [differentiate a fit](docs/features/optimize/FIT_GRAD.md)
with JAX or MLX. Check `result.backend` and `result.converged`.

![Four noisy Gaussian traces and their fitted peaks](docs/images/curve_fit.png)

## Map overlapping spectral peaks

The [hyperspectral demo](examples/scientific/hyperspectral_peaks.py) fits two Gaussian bands
and a linear background to each pixel of a synthetic 48 × 48 cube. With shared
starting guesses, all **2,304** Metal fits converged on an M4 Pro. The center
RMSE across both bands was **0.00359 nm** against the known simulated centers.
This measures recovery on synthetic data, not accuracy on real instruments.

```bash
.venv/bin/python examples/scientific/hyperspectral_peaks.py                  # print errors
.venv/bin/python examples/scientific/hyperspectral_peaks.py --save maps.png  # requires Matplotlib
```

![Known and fitted center maps for two overlapping bands](docs/images/hyperspectral_peaks.png)

### Keep the spectral pipeline on the GPU

With the optional MLX extra, a fixed-grid plan can feed a resident peak fit
without a NumPy conversion between stages. From the repository root:

~~~python
import mlx.core as mx
from examples.scientific.hyperspectral_peaks import make_cube
from metalsci import mlx, signal

x, cube, _, _ = make_cube()
x, cube = mx.array(x), mx.array(cube)
plan = signal.SpectralPlan(x, 5, 2, degree=1, device="metal")
corrected, mask = plan(cube, height=0.3)
fit = mlx.fit_peaks(x, corrected, 2, background="linear",
                    initial=[[1, 518.7, 1], [1, 521.3, 1.2]])
mx.eval(fit.centers, fit.status)
print(fit.converged.sum().item(), "of", fit.status.size)
~~~

The mask is diagnostic. These shared guesses recovered all 2,304 pixels with
0.00359 nm center RMSE. Omitting `initial` enables GPU seeding: in this
example 2,297 pixels converged, but center RMSE on those pixels rose to
0.170 nm. Check peak identity as well as status for difficult overlaps. See [spectral plan limits](docs/features/signal/SIGNAL_PLANS.md)
and [resident fitting](docs/features/mlx/MLX_PEAKS.md).

## Which API should I use?

See the [generated Python reference](docs/API.md) for signatures and concrete
backend support. For example, `ms.operators.lookup("linalg.matmul").resident`
returns `("mps", "metal")` without allocating a tensor or probing the GPU.

Start with `import metalsci as ms`. Related operations live together, e.g.
`ms.linalg.solve` and `ms.linalg.cholesky`. Existing short names such as `ms.solve`
refer to the same functions. Import optional adapters separately, for example
`import metalsci.mlx as mlx`.

| Task | Entry point | What to check |
|---|---|---|
| Reuse GPU matrices | [Tensor and execution plans](docs/features/core/TENSORS.md) | Use `out=` for repeated products; `.numpy()` copies to the host. |
| Multiply matrices | [`linalg`](docs/features/linalg/LINALG.md) | Use `matmul_cpu` for NumPy matrices, `matmul` for eager JAX output, or resident buffers for repeated GPU work. |
| Resample Gaussian or exponential fits on MLX | [`mlx.bootstrap`](docs/features/mlx/MLX_BOOTSTRAP.md) | Supply initial values and a seed; check successful draws. |
| Measure host fitting routes | [`use_fit_profile`](docs/features/optimize/FIT_CALIBRATION.md) | Profiles are opt-in and local to your build. |
| Queue resident matrix products | [`matmul_resident_mps_async`](docs/features/linalg/ASYNC_MPS.md) | Wait on each job before host access. |
| Fit independent peaks or decays | [`optimize.curve_fit`, `mlx.curve_fit`](docs/features/optimize/CURVE_FITTING.md) | Check `result.converged` before using each row. |
| Smooth or baseline-correct spectra | [`signal`](docs/features/signal/SIGNAL.md) | The last axis holds samples. |
| Fit overlapping peaks | [`optimize.fit_peaks`](docs/features/optimize/MULTI_PEAK.md) | Supply the peak count or initial parameters. |
| Estimate intervals or compare models | [`stats.bootstrap`, `stats.compare_models`](docs/features/optimize/FIT_INFERENCE.md) | Check successful refit counts and finite scores. |
| The same f32 bits after reordering a sum or dot | [`repro.sum`, `repro.dot`, `repro.gemv`](docs/features/numerics/REPRODUCIBLE_REDUCTIONS.md) | Compare CPU and GPU bit patterns, not tolerances. |
| Solve one dense SPD system | [`solve`](docs/features/linalg/REFINED_SOLVE.md) | Check convergence and backward error; request `device="gpu"` to measure refinement. |
| Refine many tiny systems | [`refine.batched_solve`](docs/features/linalg/REFINED_BATCH.md) | Check the pivot diagnostics before using solutions. |
| Differentiate through many small systems | [`bsolve.solve`](docs/features/linalg/DIFFERENTIABLE_BATCHED_SOLVE.md) | Use JAX reverse mode and the FFI-enabled build. |
| Fast, accurate sums without a bitwise guarantee | [`reduce_sum`](docs/features/core/COMPENSATED_REDUCTIONS.md) | Compare error and throughput with the uncompensated tree. |

## What the tests establish

Run `bash tools/quality/verify_numerics.sh` for three correctness passes, separate timing tests
and benchmarks. Install the `mlx` extra to include MLX curve-fitting tests.
The optional MuJoCo cross-check requires a separate install.

- At 2²⁴ resident inputs, `benchmarks/numerics/bench_repro.py` measured **0.834 ms** for the
  reproducible sum versus **0.478 ms** for the tree. Nine launch shapes returned one bit pattern.
  Exact integer bins preserve cancellation that a short floating-point accumulator can lose.
- The [dense solver tests](tests/python/linalg/test_refine.py) compare against known solutions
  and LAPACK using forced Metal execution. The [accuracy plot](docs/images/refine_accuracy.png)
  separates plain f32, refinement, and CPU f64.
- The [control tests](tests/python/control/test_control.py) check gains against SciPy, recover
  simulated masses through gradients, and stabilize a cart-pole. The [Kalman tests](tests/python/control/test_kalman.py)
  check confidence intervals and show that deliberately mistuned noise fails them.

## Capabilities

- **Mixed-precision solves.** Dense SPD refinement on Metal uses a resident f32
  factor and an optional reproducible residual. Ordinary auto routing favors CPU
  LAPACK on this M4 Pro. Tiny general systems (n=2…8) instead run factorization and
  refinement together on the GPU; request `return_info=True` to inspect individual failures.

- **End-to-end GPU training.** Resident forward pass, backward pass, and SGD update, with many
  steps submitted per command buffer. Final accuracy matches the CPU reference implementation
  to within ±0.5%.
- **Backend routing.** `metalsci.Mlp(device="auto")` picks the GPU or CPU arm from a measured
  crossover model, because the GPU is not faster at every size. The CPU arm delegates to the
  NumPy golden reference, so it introduces no second implementation of the numerics.
- **Verified numerics.** A pure-NumPy golden reference agrees with `jax.grad` to approximately
  1e-8; the GPU implementation agrees with that reference to approximately 1e-7. The check runs
  as a gate before every training run.
- **Hand-written MSL kernel set.** Register-tiled GEMM, axis reductions, transpose, fused
  numerically stable softmax cross-entropy, ReLU and its gradient, and the SGD update. Each is
  unit-tested against a double-precision CPU implementation in CTest.
- **Scientific-computing kernels.** Blocked Cholesky (parity with direct LAPACK at
  N=4096, 13x faster than Apple's own MPS decomposition), batched solves for thousands
  of tiny systems (2-3x a scalar C loop, 15-24x numpy batched), and double-single
  ~48-bit arithmetic for a GPU with no `double` type. See [docs/](docs/).
- **Compensated f32 summation.** Apple GPUs have no `float64` at all, so the usual "promote to
  double" fix for large-sum error cannot run on-device. Neumaier compensated summation recovers
  it in f32 — **127× more accurate than a tree sum on adversarial input, at no measurable cost**
  (both are bandwidth-bound). See [Numerics](#numerics).
- **JAX integration.** `metalsci.ffi.matmul` lowers to an XLA FFI custom call and composes with
  native JAX operations inside `jax.jit`. The surrounding JAX program runs on CPU.

## Requirements

macOS on Apple Silicon, Xcode Command Line Tools, and Homebrew. Full Xcode is not required, as
Metal Shading Language is compiled at runtime. Python 3.10–3.12 (jaxlib publishes macOS arm64
wheels only for those).

## Installation

Upgrading from jaxmetal? Rebuild and reinstall using the commands below, then use
`import metalsci` and rename any `JAXMETAL_*` environment settings to `METALSCI_*`.

**Binary install:** with a [precompiled Apple Silicon wheel](docs/features/engineering/WHEELS.md),
install the local file without CMake or a separate native build:

```bash
python -m pip install ./metalsci-0.8.0-py3-none-macosx_14_0_arm64.whl
```

**From source:** build the native library alongside the editable Python package.
Plain `uv build` bundles the native library in an arm64 platform wheel. Use
`tools/packaging/build_wheel.py --jax-ffi` for the optional JAX FFI handlers.

```bash
brew install cmake ninja
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"

cmake -S . -B build -G Ninja \
  -DJAX_FFI_INCLUDE_DIR=$(.venv/bin/python -c "import jax.ffi; print(jax.ffi.include_dir())")
cmake --build build
```

`import metalsci` then finds the library automatically from a source checkout. If it lives
elsewhere, point at it with `METALSCI_DYLIB=/abs/path/to/libmetalsci.dylib`.

### Extras

| Extra | Pulls in | For |
|---|---|---|
| `fit` | SciPy | User functions, SciPy losses, float64 reference fits and Voigt bootstrap evaluation |
| `mlx` | `mlx` | GPU-resident fitting on MLX arrays |
| `jax` | `jax[cpu]` | `metalsci.bsolve`, `metalsci.ffi`, `matmul` and reference checks |
| `bench` | `+ scipy, matplotlib` | `benchmarks/` (LAPACK `spotrf` called directly) |
| `dev` | `+ pytest` | the test suite |

## Quickstart

### Keep matrix products on the GPU

This path needs NumPy and the native library, not JAX. Upload once, use `@`
on two GPU matrices, and download only when you need the result.

~~~python
import numpy as np
import metalsci as ms

a = np.arange(6, dtype=np.float32).reshape(2, 3)
with ms.tensor(a) as x, ms.tensor(a.T) as y, x @ y as result:
    print(result.sum(mode="reproducible"))  # 83.0
    print(result.numpy())                    # [[5, 14], [14, 50]]
~~~

For repeated products [reuse a plan and output](docs/features/core/TENSORS.md).
[Standalone plans and scientific workloads](docs/features/engineering/SCALING.md)
cover graph replay with replacement inputs, asynchronous submissions, tiled
grouping, mixed-radix FFTs and sparse matrix products and solves.

[Execution contracts](docs/features/engineering/EXECUTION.md) cover positional graph
inputs, explicit int32 arithmetic, skewed CSR scheduling, parallel e-means permutations
and comparing performance histories across machines.

Contiguous GPU float32 tensors support broadcasting, reshape views, transpose,
[scheduled arithmetic and axis reductions](docs/features/core/SCHEDULING.md),
[Cholesky and tiny batched solves](docs/features/linalg/LINALG.md). See the
[resident residual example](examples/intro/resident_residual.py) for output reuse.
[Mixed graphs, scoped memory reuse and scientific primitives](docs/features/core/GRAPHS.md)
compose these operations without implicit downloads. Existing NumPy, JAX and MLX
entry points remain separate.

For fixed resident expressions, [compile the graph](docs/features/core/COMPILATION.md)
once and let MetalSci assign temporary storage:

```python
import metalsci as ms

x, w, bias = ms.ones((128, 64)), ms.eye(64), ms.ones(64)
with ms.compile_graph(lambda a, b, c: ((a @ b) + c).mean(1), x, w, bias) as plan:
    assert plan.execute().sum() == 256
```

[Operator and precision policies](docs/features/engineering/CONFORMANCE.md)
describe automatic common-subexpression elimination and square fusion,
strided binary operands, MPS transpose views and explicit transfers through
`ms.interop`. Uniform and nonuniform interpolation live in `ms.interpolate`;
resident mean, variance and covariance are also available through `ms.stats`.

[Native plans and grouped reductions](docs/features/engineering/PLANS.md)
include `Graph.variance`, `Graph.trapezoid` and `Graph.interp`, plus GPU
`argmin`, `argmax`, `histogram`, `scatter_add` and `segment_sum`. Indices
are resident float32 values. For example, `ms.histogram(ms.argmax(scores, 1), 8)`
counts winning columns of an eight-column score matrix without downloading it.

[e-means clustering](docs/features/cluster/EMEANS.md) accepts host sample rows:
`fit = ms.cluster.emeans(data, k=8, epochs=3, seed=42)`. The default uses native
C++ CPU assignment. Set `device="metal"` for GPU assignment with float64 host
updates, or `device="resident"` for float32 GPU training. Add `gpu_shuffle=True`
to generate permutations on the device instead of in NumPy.

[Native execution](docs/features/engineering/NATIVE.md) includes batched SPD
corrections, FFT scheduling and a traceable fixed-step ODE path:
`ms.integrate.rk4_autonomous(lambda y: -y, x, 0, 1, steps=8)`.

### Reproducible sums and refined solves

```python
import numpy as np
import metalsci

values = np.array([1e8, 1, -1e8], dtype=np.float32)
print(metalsci.repro.sum(values))  # 1.0, even after permutation

A = np.array([[4., 1.], [1., 3.]])
b = np.array([1., 2.])
x, info = metalsci.solve(A, b, device="gpu", reproducible=True, return_info=True)
if not info.converged:
    raise RuntimeError(info)
print(x, info.final_bwd_err)

# Optional JAX integration: batch of one 2-by-2 system.
import jax
import jax.numpy as jnp
loss = lambda rhs: jnp.sum(metalsci.bsolve.solve(jnp.float32(A[None]), rhs) ** 2)
print(jax.jit(jax.grad(loss))(jnp.float32(b[None])))
```

For CPU/GPU selection see [device routing](docs/features/core/DEVICE_ROUTING.md).

## Build and run

```bash
# Train the MLP on MNIST: correctness gate, benchmark, then the SGD loop.
.venv/bin/python examples/scientific/train_mnist.py --batch 512 --hidden 1024 --lr 0.5 --epochs 25

# Test suites. The C++ tests are the authoritative GPU gate.
ctest --test-dir build --output-on-failure
.venv/bin/python -m pytest tests/python
METALSCI_PERF=1 .venv/bin/python -m pytest tests/python -m perf

.venv/bin/python benchmarks/numerics/bench_repro.py
.venv/bin/python benchmarks/linalg/bench_refine.py --plot
.venv/bin/python benchmarks/linalg/bench_bsolve.py

# Benchmarks, each reproducing the tables below.
.venv/bin/python benchmarks/linalg/bench_cholesky.py
.venv/bin/python benchmarks/linalg/bench_batched_solve.py
.venv/bin/python benchmarks/core/bench_reduce.py
.venv/bin/python benchmarks/numerics/bench_df64.py
```

## Benchmarks

On the M4 Pro, [2,048 noisy Gaussian doublets](docs/features/optimize/MULTI_PEAK.md)
with 201 samples each took **9.92 ms** with automatic starts and **6.39 ms**
with supplied starts. All fits converged in both runs. Reproduce with
`python benchmarks/optimize/bench_multi_peak.py --scipy 64`; the SciPy comparison
checks center agreement on a subset, not relative throughput.

### MNIST training

`examples/scientific/train_mnist.py` runs the correctness gate, a GPU-versus-CPU benchmark, and the
training loop, holding weights and activations on the GPU throughout. Architecture:
`784 → 1024 → 10` with ReLU activations, softmax cross-entropy loss, and plain SGD.

```
[gate] PASS   (GPU loss and gradients match the NumPy golden reference)
epoch  5  train_loss=0.0926  test_acc=97.10%
epoch 15  train_loss=0.0353  test_acc=98.00%
FINAL test accuracy: 98.12%  best=98.15%   (PASS >= 97%)
```

### Training step latency

Measured on an M4 Pro. Reproduce with
`examples/scientific/train_mnist.py --bench-only --batch <B> --hidden <H>`, or sweep both backends with
`examples/scientific/train_mnist.py --calibrate`.

| Batch | `hidden=128` GPU | CPU | Speedup | `hidden=1024` GPU | CPU | Speedup |
|------:|-----------------:|----:|:-------:|------------------:|----:|:-------:|
| 32    | 0.124 ms | 0.097 ms | 0.79× | 0.200 ms | 0.319 ms | 1.60× |
| 128   | 0.137 ms | 0.179 ms | 1.31× | 0.274 ms | 0.664 ms | 2.42× |
| 512   | 0.206 ms | 0.446 ms | 2.17× | 0.605 ms | 1.827 ms | 3.02× |
| 2048  | 0.496 ms | 1.382 ms | 2.79× | 2.023 ms | 6.400 ms | 3.16× |

The binding constraint was submission overhead, not arithmetic intensity. Profiling a single
step (`METALSCI_PROFILE=1`) decomposes its 0.446 ms into roughly 140 µs of driver round trip,
100 µs of CPU-side encoding, and 124 µs of GPU execution — a fixed floor that dominated the
compute and kept the GPU behind the CPU until batch 1000 or so at `hidden=128`. Batching many
SGD steps into one command buffer, caching the MPS kernel and matrix objects, using the MPS
transpose flags instead of materialising transposes, coalescing compute encoders, and
parallelising the bias-gradient reduction together cut per-step time by about 4.4× and moved
the crossover to roughly batch 60 at `hidden=128`. Full details in
[docs/features/nn/CHUNKED_TRAINING.md](docs/features/nn/CHUNKED_TRAINING.md).

Below that crossover the CPU still wins, and that is a hard limit rather than a missing
optimisation: a Metal command buffer round trip does not go below about 95 µs, while the whole
CPU step at batch 1 takes about 20 µs. `metalsci.Mlp(device="auto")` therefore routes to
whichever backend a measured cost model favours, reports the choice on `.device`, and can be
re-fitted on other hardware with `--calibrate` or overridden with `METALSCI_MLP_DEVICE`; see
[docs/features/core/DEVICE_ROUTING.md](docs/features/core/DEVICE_ROUTING.md).

### Numerics

Summing a large `float32` array loses precision as the running total outgrows the addends. The
standard fix is `float64` — which **Apple GPUs do not have** (Metal has no `double` type), so on
this hardware the choice is normally between an inaccurate GPU sum and moving the data to the CPU.

Neumaier compensated summation tracks the rounding error explicitly and keeps the result accurate
to ~1 ulp of the exact sum, in f32, on-device. Relative error against a `float64` reference at
n = 16.7M:

| Input | GPU compensated | GPU tree sum | `numpy` f32 (pairwise) |
|---|---:|---:|---:|
| `uniform [-1,1)` | 3.3e-08 | 6.8e-08 | 3.3e-08 |
| `uniform [0,1)` | 1.6e-08 | 1.6e-08 | 4.3e-08 |
| **large value + values below its ulp** | **1.0e-08** | 1.3e-06 | 7.0e-08 |
| `log-uniform 1e-5..1e5` | 3.9e-08 | 7.4e-08 | 3.9e-08 |

f32 machine epsilon is 1.19e-07, so the compensated column is at the limit of what an f32 result
can express. The comparison is against `numpy`'s *pairwise* sum, not a naive loop.

It is effectively free, because both kernels are memory-bound well below the M4 Pro's ~273 GB/s:

| Elements | Compensated | Tree sum | Overhead |
|---:|---:|---:|---:|
| 16.8 M (67 MB) | 171 GB/s | 175 GB/s | 1.02× |
| 67.1 M (268 MB) | 214 GB/s | 212 GB/s | 0.99× |

Reproduce with `benchmarks/core/bench_reduce.py`. The kernels require safe math — every compensation
term is algebraically zero and a fast-math build would fold it away, silently degrading them to a
plain tree sum; `TEST(ReduceCompensatedBeatsNaive)` guards against that. Full details in
[docs/features/core/COMPENSATED_REDUCTIONS.md](docs/features/core/COMPENSATED_REDUCTIONS.md).

### Matrix multiplication

Three backends sit behind one API. Compute-only measurements from
`benchmarks/linalg/bench_matmul.py`, with GPU-resident operands, M4 Pro, f32:

| N | MPS (GFLOP/s) | Hand-written MSL | Accelerate (CPU) | MPS / CPU |
|--:|--------------:|-----------------:|-----------------:|:---------:|
| 1024 | 2415 | 1182 | 2272 | 1.06× |
| 2048 | 3739 | 2105 | 2553 | 1.46× |
| 4096 | 5358 | 2112 | 3092 | 1.73× |

`metalsci.matmul(a, b, device="mps"|"metal"|"cpu"|"auto")` provides `jnp.matmul` semantics
(1-D, 2-D, batched, and broadcast cases) with explicit backend selection. The hand-written
kernel reaches roughly 40% of MPS throughput. Occupancy-aware 4×4 register blocking and
`float4` vectorisation produced the largest gains; `simdgroup_matrix` produced none, as Apple
GPUs have no f32 matrix unit.

## Design

```
metalsci (Python: repro, bsolve, matmul, Mlp) -> ctypes or XLA FFI -> flat C ABI
   ->  C++ ops (repro / batched_solve / mlp / matmul / nn / reduce)  ->  Metal runtime
   ->  kernels/<domain>/*.metal and MPS
```

**One command buffer per training step.** The naive implementation, allocating a command buffer
per operation and inheriting MPS's internal `waitUntilCompleted`, incurs roughly 15 commits and
5 host stalls per step and is slower than the CPU. Instead, `train_step` encodes the full
forward, backward, and SGD sequence into a single command buffer, using
`encodeToCommandBuffer:` for MPS GEMMs and compute encoders for the custom kernels. It commits
once and synchronises once. Metal's automatic hazard tracking orders the roughly 19 encoders,
and only the scalar loss is read back to the host.

The backward pass normalises every gradient to a plain `[M,K] × [K,N]` GEMM using three
explicit transpose kernels. The `1/B` averaging is folded once into `dlogits` inside the fused
softmax cross-entropy kernel rather than applied as a separate pass.

Kernels are compiled with `MTLMathModeSafe`, which makes `+`, `-`, `×`, and `÷` bit-exact
against the CPU reference. This is what makes strict numerical parity testing feasible, at some
cost in throughput. Full details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Using it from JAX

- **`metalsci.ffi.matmul`** is jittable. It lowers to an XLA FFI custom call and composes with
  native JAX operations inside `jax.jit`. Note the limitation: the surrounding computation runs
  on the CPU backend, so operands are copied to the GPU on each call. Demonstrated in
  `examples/integrations/ffi_jit.py`.
- **`metalsci.bsolve.solve`** uses a custom reverse rule. For `Ax=b` and output cotangent
  `g`, solve `Aᵀv=g`; the input cotangents are `−vxᵀ` and `v`. See [simulation examples](examples/control/).
- A native Metal PJRT device is **not pursued**. The [design notes](docs/PJRT_PLUGIN.md) are archived.

## Scope and limitations

- Metal arithmetic is f32 or emulated extended precision, not native f64. Dense GPU refinement
  needs a usable f32 Cholesky factor. Prefer CPU LAPACK for ill-conditioned matrices.
  See the [prior-art review](docs/features/numerics/PRIOR_ART.md) for alternative approaches.
- The resident MLP uses plain SGD.
- The MLP training step is hand-scheduled. Residency is a property of that specific
  implementation, not a general capability of the backend.
- The FFI path does not keep data resident across calls; use explicit resident APIs where available.
- Benchmarks are single-machine results from one M4 Pro and have not been validated across
  other Apple Silicon configurations.

## Repository layout

Follow one domain through [kernels](kernels/README.md), [native wrappers](src/ops/)
and [native tests](tests/cpp/). For example, Cholesky lives in `linalg/` in all
three trees. Run its domain with `ctest --test-dir build -L linalg`.

```
pyproject.toml      PEP 621 metadata; version single-sourced from metalsci.__version__
python/metalsci/    Public API: linalg, optimize, signal, stats, mlp, repro, refine
                    Integrations: jax, ffi, bsolve, mlx; native bindings: _capi/
                    Private: _core/ (tensors), _dispatch/ (plans), _integrations/ (adapters)
kernels/            Hand-written MSL, embedded at build time and compiled at runtime
include/metalsci/   Public C++ headers (metal/, runtime/, ops/, cpu/, capi/)
src/                Native runtime, ops, CPU algorithms, C ABI and optional XLA FFI
tools/              packaging/ (wheels), quality/ (gates), maintenance/ (audits)
tests/cpp/          native unit tests, each exposed as an individual CTest case
tests/python/       Tests grouped by domain; shared pytest configuration in conftest.py
benchmarks/         Domain benchmarks, _timing.py and validation/ reference checks
examples/           intro/, scientific/, integrations/ and control/
docs/               README.md (index), ARCHITECTURE.md, PJRT_PLUGIN.md, features/
```

The Python package sits in `python/` rather than `src/`, because `src/` is the C++ and
Objective-C++ implementation — the usual arrangement for a mixed native project. It gives the
same isolation a src-layout does: the repository root is not importable, so tests exercise the
installed package rather than a stray copy in the working directory.

## License

[MIT](LICENSE) © 2026 Ammar.

A learning and portfolio project. Not affiliated with Apple's discontinued `jax-metal`.

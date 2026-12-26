# Documentation

[Generated Python API and operator capabilities](API.md)

[Standalone plans, asynchronous replay, mixed-radix FFT and sparse solves](features/engineering/SCALING.md)

[Execution contracts, scheduling and release gates](features/engineering/EXECUTION.md)

[Audit fixes, numerical range, memory accounting and FFT plans](features/engineering/RELIABILITY.md)

## Design

| Document | Contents |
|---|---|
| [Framework design](FRAMEWORK_DESIGN.md) | Research sources, architectural decisions and migration criteria |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layer diagram, runtime primitives, execution surfaces, verification strategy |
| [PJRT_PLUGIN.md](PJRT_PLUGIN.md) | Archived design; a native JAX device is not pursued |
| [Prior art](features/numerics/PRIOR_ART.md) | Reproducibility, refinement and differentiable solver literature |

## Features

One document per feature, added when the feature lands. Each answers the same four
questions, because a feature that cannot answer them is not finished:

1. **What problem does it solve**, stated as something that was measurably wrong before.
2. **How it works**, at the level of detail needed to change it safely.
3. **What it measures**, with the command that reproduces the numbers.
4. **What it does not do** — the limits, and the things deliberately left out.

### Tensor operations and routing

[Operator contracts, optimisation, explicit transfers and scientific workloads](features/engineering/CONFORMANCE.md)

[Graph compilation, layout operations, dense parallelism and scientific routines](features/core/COMPILATION.md)

[Mixed execution graphs, strided views, scoped allocation and resident science](features/core/GRAPHS.md)

[Scheduled pointwise chains, broadcasting and reductions](features/core/SCHEDULING.md)

| Feature | Since | Summary |
|---|---|---|
| [Resident tensors and plans](features/core/TENSORS.md) | v0.8.0 | Explicit transfers, GPU matmul dispatch, output reuse and reduction modes. |
| [Compensated reductions](features/core/COMPENSATED_REDUCTIONS.md) | v0.3.0 | Neumaier f32 summation. 127× more accurate than a tree sum on adversarial input, at no measurable cost. Works around Apple GPUs having no `float64`. |
| [Device routing](features/core/DEVICE_ROUTING.md) | v0.2.0, v0.7.0 | `device="auto"` for the MLP and the scientific ops. Picks GPU or CPU from measured crossovers, and accounts for residency — which moves the df64 threshold by ~50x. |

### Linear algebra

| Feature | Since | Summary |
|---|---|---|
| [Linear algebra API](features/linalg/LINALG.md) | v0.8.0 | Host and resident matrix products, buffer ownership and solve selection. |
| [Async MPS](features/linalg/ASYNC_MPS.md) | v0.8.0 | Nonblocking resident matrix products with explicit completion. |
| [Dense SPD refinement](features/linalg/REFINED_SOLVE.md) | v0.8.0 | Mixed-precision correction, reproducible residuals and comparisons with LAPACK. |
| [Refined batches](features/linalg/REFINED_BATCH.md) | v0.8.0 | Per-system factorization and correction in a single GPU dispatch. |
| [Differentiable batched solve](features/linalg/DIFFERENTIABLE_BATCHED_SOLVE.md) | v0.8.0 | JAX FFI, reverse-mode differentiation and control simulations. |
| [Batched solve](features/linalg/BATCHED_SOLVE.md) | v0.5.0 | Thousands of independent 3x3-8x8 solves, one GPU thread per system, LU with partial pivoting. Up to 14x a scalar C loop when resident, plus an SPD Cholesky path worth a further 2.7x (2-3x through the numpy-facing copy path), 15-24x over numpy batched. |
| [GPU Cholesky](features/linalg/GPU_CHOLESKY.md) | v0.4.0 | Blocked right-looking Cholesky, one command buffer, MPS GEMM for the trailing update. Parity with direct LAPACK at N=4096, 13× faster than Apple's own MPS Cholesky. Records two refuted optimisations. |

### Numerical precision

| Feature | Since | Summary |
|---|---|---|
| [Reproducible reductions](features/numerics/REPRODUCIBLE_REDUCTIONS.md) | v0.8.0 | Order-independent f32 reductions and CPU/GPU bit checks. |
| [Two-limb arithmetic](features/numerics/DF64_PRECISION.md) | v0.6.0 | Double-single ~48-bit arithmetic on a GPU with no `double` type. 1e7x more accurate than f32 on cancelling work, and 1.65-1.88x FASTER than CPU float64 when resident above ~4M elements. |

### Clustering

- [e-means: training, revival, validation and CPU/Metal comparison](features/cluster/EMEANS.md)

### Optimisation and fitting

| Feature | Since | Summary |
|---|---|---|
| [Fit workspace](features/optimize/FIT_WORKSPACE.md) | v0.8.0 | Bounded scratch pool shared by native fitting paths. |
| [Fit calibration](features/optimize/FIT_CALIBRATION.md) | v0.8.0 | Opt-in routing from measured local profiles. |
| [CPU fitting and host routing](features/optimize/CPU_FIT_ROUTING.md) | v0.8.0 | Native f32/f64 CPU fits and opt-in NumPy backend selection. |
| [Native CPU fitting benchmark](features/optimize/CPU_FIT_BASELINE.md) | v0.8.0 | Matched C++/Accelerate and Metal performance and fit quality. |
| [Metal Voigt evaluation](features/optimize/VOIGT.md) | v0.8.0 | Faddeeva profile, derivatives and numerical limits. |
| [Fit reliability](features/optimize/FIT_RELIABILITY.md) | v0.8.0 | Metal Huber and soft L1, objective diagnostics and noisy image patches. |
| [Fit inference](features/optimize/FIT_INFERENCE.md) | v0.8.0 | Seeded batched bootstrap intervals, convergence accounting and Gaussian AIC/BIC. |
| [Advanced fitting](features/optimize/ADVANCED_FITTING.md) | v0.8.0 | Image and spectral fits, automatic seeds, precision, uncertainty and robust options. |
| [Fit gradients](features/optimize/FIT_GRAD.md) | v0.8.0 | JAX and MLX implicit reverse-mode differentiation. |
| [Batched curve fitting](features/optimize/CURVE_FITTING.md) | v0.8.0 | Gaussian peaks and exponential decays on Metal with NumPy and MLX. |
| [Overlapping spectral peaks](features/optimize/MULTI_PEAK.md) | v0.8.0 | Variable projection on Metal for Gaussian, Lorentzian and Voigt mixtures; hyperspectral map example. |

### Signal processing

| Feature | Since | Summary |
|---|---|---|
| [Spectral plans](features/signal/SIGNAL_PLANS.md) | v0.8.0 | Fixed-grid projections and fused Metal preprocessing. |
| [Batched signal processing](features/signal/SIGNAL.md) | v0.8.0 | Savitzky–Golay smoothing, polynomial baseline removal and peak masks on NumPy and resident MLX. |

### MLX integrations

| Feature | Since | Summary |
|---|---|---|
| [Resident bootstrap](features/mlx/MLX_BOOTSTRAP.md) | v0.8.0 | Keyed GPU draws, refits and percentile intervals. |
| [Resident peak fitting](features/mlx/MLX_PEAKS.md) | v0.8.0 | GPU seeding and overlapping spectral fits on MLX. |

### Neural networks

| Feature | Since | Summary |
|---|---|---|
| [Chunked training](features/nn/CHUNKED_TRAINING.md) | v0.2.0 | Many SGD steps per Metal command buffer. Cut MLP per-step cost ~4.4× and moved the GPU-beats-CPU crossover from batch >2048 to ~60. |

### Engineering and validation

- [Native layouts, plans, grouped reductions and compiler experiments](features/engineering/PLANS.md)

- [Native scheduling, storage, binding comparison and compiler flags](features/engineering/NATIVE.md)

- [Framework hardening audit and comparison protocol](features/engineering/HARDENING.md)

[Operator registration and contract tests](features/engineering/OPERATORS.md)

| Feature | Since | Summary |
|---|---|---|
| [ctypes declarations](features/engineering/CTYPES_BINDINGS.md) | v0.8.0 | Shared signatures and lazy native bindings. |
| [Observed measurements](features/engineering/MEASUREMENTS.md) | v0.8.0 | NIST spectroscopy and adsorption, ImageJ fluorescence microscopy. |
| [Binary wheels](features/engineering/WHEELS.md) | v0.8.0 | Build and verify a precompiled macOS arm64 wheel. |

## Conventions for new feature docs

- **Lead with the measurement, not the design.** State the number that was wrong and
  the number it is now. A feature doc with no numbers in it is a design doc.
- **Record refuted hypotheses.** Approaches that were tried and measured as worse are
  the most expensive knowledge in the repo and the easiest to lose. Say what was
  tried, what it measured, and why it lost.
- **Name the load-bearing invariants.** Anything that silently breaks the feature if
  changed — a compiler flag, a constant that must match between host and kernel, an
  ordering assumption — belongs in the doc *and* in a test.
- **State the limits honestly.** Every feature here has a regime where it loses. Say
  where, and whether that is a hard limit or unfinished work.

# Documentation

## Design

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layer diagram, runtime primitives, execution surfaces, verification strategy |
| [PJRT_PLUGIN.md](PJRT_PLUGIN.md) | Archived design; a native JAX device is not pursued |
| [Prior art](features/PRIOR_ART.md) | Reproducibility, refinement and differentiable solver literature |

## Features

One document per feature, added when the feature lands. Each answers the same four
questions, because a feature that cannot answer them is not finished:

1. **What problem does it solve**, stated as something that was measurably wrong before.
2. **How it works**, at the level of detail needed to change it safely.
3. **What it measures**, with the command that reproduces the numbers.
4. **What it does not do** — the limits, and the things deliberately left out.

| Feature | Since | Summary |
|---|---|---|
| [Fit workspace](features/FIT_WORKSPACE.md) | v0.8.0 | Bounded scratch pool shared by native fitting paths. |
| [Resident bootstrap](features/MLX_BOOTSTRAP.md) | v0.8.0 | Keyed GPU draws, refits and percentile intervals. |
| [Resident peak fitting](features/MLX_PEAKS.md) | v0.8.0 | GPU seeding and overlapping spectral fits on MLX. |
| [Spectral plans](features/SIGNAL_PLANS.md) | v0.8.0 | Fixed-grid projections and fused Metal preprocessing. |
| [Async MPS](features/ASYNC_MPS.md) | v0.8.0 | Nonblocking resident matrix products with explicit completion. |
| [Fit calibration](features/FIT_CALIBRATION.md) | v0.8.0 | Opt-in routing from measured local profiles. |
| [ctypes declarations](features/CTYPES_BINDINGS.md) | v0.8.0 | Shared signatures and lazy native bindings. |
| [CPU fitting and host routing](features/CPU_FIT_ROUTING.md) | v0.8.0 | Native f32/f64 CPU fits and opt-in NumPy backend selection. |
| [Batched signal processing](features/SIGNAL.md) | v0.8.0 | Savitzky–Golay smoothing, polynomial baseline removal and peak masks on NumPy and resident MLX. |
| [Native CPU fitting benchmark](features/CPU_FIT_BASELINE.md) | v0.8.0 | Matched C++/Accelerate and Metal performance and fit quality. |
| [Observed measurements](features/MEASUREMENTS.md) | v0.8.0 | NIST spectroscopy and adsorption, ImageJ fluorescence microscopy. |
| [Metal Voigt evaluation](features/VOIGT.md) | v0.8.0 | Faddeeva profile, derivatives and numerical limits. |
| [Fit reliability](features/FIT_RELIABILITY.md) | v0.8.0 | Metal Huber and soft L1, objective diagnostics and noisy image patches. |
| [Fit inference](features/FIT_INFERENCE.md) | v0.8.0 | Seeded batched bootstrap intervals, convergence accounting and Gaussian AIC/BIC. |
| [Advanced fitting](features/ADVANCED_FITTING.md) | v0.8.0 | Image and spectral fits, automatic seeds, precision, uncertainty and robust options. |
| [Fit gradients](features/FIT_GRAD.md) | v0.8.0 | JAX and MLX implicit reverse-mode differentiation. |
| [Binary wheels](features/WHEELS.md) | v0.8.0 | Build and verify a precompiled macOS arm64 wheel. |
| [Batched curve fitting](features/CURVE_FITTING.md) | v0.8.0 | Gaussian peaks and exponential decays on Metal with NumPy and MLX. |
| [Overlapping spectral peaks](features/MULTI_PEAK.md) | v0.8.0 | Variable projection on Metal for Gaussian, Lorentzian and Voigt mixtures; hyperspectral map example. |
| [Reproducible reductions](features/REPRODUCIBLE_REDUCTIONS.md) | v0.8.0 | Order-independent f32 reductions and CPU/GPU bit checks. |
| [Dense SPD refinement](features/REFINED_SOLVE.md) | v0.8.0 | Mixed-precision correction, reproducible residuals and comparisons with LAPACK. |
| [Refined batches](features/REFINED_BATCH.md) | v0.8.0 | Per-system factorization and correction in a single GPU dispatch. |
| [Differentiable batched solve](features/DIFFERENTIABLE_BATCHED_SOLVE.md) | v0.8.0 | JAX FFI, reverse-mode differentiation and control simulations. |
| [features/DF64_PRECISION.md](features/DF64_PRECISION.md) | v0.6.0 | Double-single ~48-bit arithmetic on a GPU with no `double` type. 1e7x more accurate than f32 on cancelling work, and 1.65-1.88x FASTER than CPU float64 when resident above ~4M elements. |
| [features/BATCHED_SOLVE.md](features/BATCHED_SOLVE.md) | v0.5.0 | Thousands of independent 3x3-8x8 solves, one GPU thread per system, LU with partial pivoting. Up to 14x a scalar C loop when resident, plus an SPD Cholesky path worth a further 2.7x (2-3x through the numpy-facing copy path), 15-24x over numpy batched. |
| [features/GPU_CHOLESKY.md](features/GPU_CHOLESKY.md) | v0.4.0 | Blocked right-looking Cholesky, one command buffer, MPS GEMM for the trailing update. Parity with direct LAPACK at N=4096, 13× faster than Apple's own MPS Cholesky. Records two refuted optimisations. |
| [features/COMPENSATED_REDUCTIONS.md](features/COMPENSATED_REDUCTIONS.md) | v0.3.0 | Neumaier f32 summation. 127× more accurate than a tree sum on adversarial input, at no measurable cost. Works around Apple GPUs having no `float64`. |
| [features/CHUNKED_TRAINING.md](features/CHUNKED_TRAINING.md) | v0.2.0 | Many SGD steps per Metal command buffer. Cut MLP per-step cost ~4.4× and moved the GPU-beats-CPU crossover from batch >2048 to ~60. |
| [features/DEVICE_ROUTING.md](features/DEVICE_ROUTING.md) | v0.2.0, v0.7.0 | `device="auto"` for the MLP and the scientific ops. Picks GPU or CPU from measured crossovers, and accounts for residency — which moves the df64 threshold by ~50x. |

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

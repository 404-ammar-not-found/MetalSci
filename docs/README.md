# Documentation

[Classical ML, sequence analysis, optimisation and simulation](features/cluster/ML.md)

[Linear Kalman filtering for single and batched tracks](features/control/KALMAN.md)

[Pairwise distances, top-k, vector search, KNN and Lloyd k-means](features/cluster/SPATIAL.md)

[Generated Python API and operator capabilities](API.md)

[Standalone plans, asynchronous replay, mixed-radix FFT and sparse solves](features/engineering/SCALING.md)

[Batched products, normalisation, masks and cached compilation](features/engineering/RESIDENT_PIPELINES.md)

[Execution contracts, scheduling and release gates](features/engineering/EXECUTION.md)

[Numerical range, memory accounting and FFT plans](features/engineering/RELIABILITY.md)

## Design

| Document | Contents |
|---|---|
| [Framework design](FRAMEWORK_DESIGN.md) | Research sources, architecture and execution boundaries |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Layer diagram, runtime primitives, execution surfaces, verification strategy |
| [JAX execution](ARCHITECTURE.md#jax-execution) | JAX CPU backend, Metal FFI calls and transfer boundaries |
| [Prior art](features/numerics/PRIOR_ART.md) | Reproducibility, refinement and differentiable solver literature |

## Features

Each feature guide covers the API, implementation, measurements and limits.

### Tensor operations and routing

[Operator contracts, optimisation, explicit transfers and scientific workloads](features/engineering/CONFORMANCE.md)

[Graph compilation, layout operations, dense parallelism and scientific routines](features/core/COMPILATION.md)

[Mixed execution graphs, strided views, scoped allocation and resident science](features/core/GRAPHS.md)

[Scheduled pointwise chains, broadcasting and reductions](features/core/SCHEDULING.md)

| Feature | Summary |
|---|---|
| [Resident tensors and plans](features/core/TENSORS.md) | Explicit transfers, GPU matmul dispatch, output reuse and reduction modes. |
| [Compensated reductions](features/core/COMPENSATED_REDUCTIONS.md) | Neumaier f32 summation. 127× more accurate than a tree sum on adversarial input, at no measurable cost. Works around Apple GPUs having no `float64`. |
| [Device routing](features/core/DEVICE_ROUTING.md) | `device="auto"` for the MLP and the scientific ops. Picks GPU or CPU from measured crossovers, and accounts for residency — which moves the df64 threshold by ~50x. |

### Linear algebra

| Feature | Summary |
|---|---|
| [Linear algebra API](features/linalg/LINALG.md) | Host and resident matrix products, buffer ownership and solve selection. |
| [Async MPS](features/linalg/ASYNC_MPS.md) | Nonblocking resident matrix products with explicit completion. |
| [Dense SPD refinement](features/linalg/REFINED_SOLVE.md) | Mixed-precision correction, reproducible residuals and comparisons with LAPACK. |
| [Refined batches](features/linalg/REFINED_BATCH.md) | Per-system factorization and correction in a single GPU dispatch. |
| [Differentiable batched solve](features/linalg/DIFFERENTIABLE_BATCHED_SOLVE.md) | JAX FFI, reverse-mode differentiation and control simulations. |
| [Batched solve](features/linalg/BATCHED_SOLVE.md) | Thousands of independent 2×2–8×8 solves, one GPU thread per system, LU with partial pivoting. Up to 14x a scalar C loop when resident, plus an SPD Cholesky path worth a further 2.7x (2-3x through the numpy-facing copy path), 15-24x over numpy batched. |
| [GPU Cholesky](features/linalg/GPU_CHOLESKY.md) | Blocked right-looking Cholesky, one command buffer, MPS GEMM for the trailing update. Parity with direct LAPACK at N=4096, 13× faster than Apple's own MPS Cholesky. |

### Numerical precision

| Feature | Summary |
|---|---|
| [Reproducible reductions](features/numerics/REPRODUCIBLE_REDUCTIONS.md) | Order-independent f32 reductions and CPU/GPU bit checks. |
| [Two-limb arithmetic](features/numerics/DF64_PRECISION.md) | Double-single ~48-bit arithmetic on a GPU with no `double` type. 1e7x more accurate than f32 on cancelling work, and 1.65-1.88x FASTER than CPU float64 when resident above ~4M elements. |

### Clustering

- [e-means: training, revival, validation and CPU/Metal comparison](features/cluster/EMEANS.md)

### Optimisation and fitting

| Feature | Summary |
|---|---|
| [Fit workspace](features/optimize/FIT_WORKSPACE.md) | Bounded scratch pool shared by native fitting paths. |
| [Fit calibration](features/optimize/FIT_CALIBRATION.md) | Opt-in routing from measured local profiles. |
| [CPU fitting and host routing](features/optimize/CPU_FIT_ROUTING.md) | Native f32/f64 CPU fits and opt-in NumPy backend selection. |
| [Native CPU fitting benchmark](features/optimize/CPU_FIT_BASELINE.md) | Matched C++/Accelerate and Metal performance and fit quality. |
| [Metal Voigt evaluation](features/optimize/VOIGT.md) | Faddeeva profile, derivatives and numerical limits. |
| [Fit reliability](features/optimize/FIT_RELIABILITY.md) | Metal Huber and soft L1, objective diagnostics and noisy image patches. |
| [Fit inference](features/optimize/FIT_INFERENCE.md) | Seeded batched bootstrap intervals, convergence accounting and Gaussian AIC/BIC. |
| [Advanced fitting](features/optimize/ADVANCED_FITTING.md) | Image and spectral fits, automatic seeds, precision, uncertainty and robust options. |
| [Fit gradients](features/optimize/FIT_GRAD.md) | JAX and MLX implicit reverse-mode differentiation. |
| [Batched curve fitting](features/optimize/CURVE_FITTING.md) | Gaussian peaks and exponential decays on Metal with NumPy and MLX. |
| [Overlapping spectral peaks](features/optimize/MULTI_PEAK.md) | Variable projection on Metal for Gaussian, Lorentzian and Voigt mixtures; hyperspectral map example. |

### Signal processing

| Feature | Summary |
|---|---|
| [Spectral plans](features/signal/SIGNAL_PLANS.md) | Fixed-grid projections and fused Metal preprocessing. |
| [Batched signal processing](features/signal/SIGNAL.md) | Savitzky–Golay smoothing, polynomial baseline removal and peak masks on NumPy and resident MLX. |

### MLX integrations

| Feature | Summary |
|---|---|
| [Resident bootstrap](features/mlx/MLX_BOOTSTRAP.md) | Keyed GPU draws, refits and percentile intervals. |
| [Resident peak fitting](features/mlx/MLX_PEAKS.md) | GPU seeding and overlapping spectral fits on MLX. |

### Neural networks

| Feature | Summary |
|---|---|
| [Chunked training](features/nn/CHUNKED_TRAINING.md) | Many SGD steps per Metal command buffer. At hidden width 128 the GPU crossover is around batch 60 on M4 Pro. |

### Engineering and validation

- [Native layouts, plans, grouped reductions and compiler experiments](features/engineering/PLANS.md)

- [Native scheduling, storage, binding comparison and compiler flags](features/engineering/NATIVE.md)

- [Framework validation and comparison protocol](features/engineering/HARDENING.md)

[Operator registration and contract tests](features/engineering/OPERATORS.md)

| Feature | Summary |
|---|---|
| [ctypes declarations](ARCHITECTURE.md#python-bindings) | Shared signatures and lazy native bindings. |
| [Observed measurements](features/engineering/MEASUREMENTS.md) | NIST spectroscopy and adsorption, ImageJ fluorescence microscopy. |
| [Binary wheels](features/engineering/WHEELS.md) | Build and verify a precompiled macOS arm64 wheel. |

## Feature documentation

Describe the supported API, numerical guarantees and limits. Include a reproducible
measurement, the hardware and the comparison baseline. Document invariants such as
compiler flags, matching host and kernel constants, and ordering requirements.

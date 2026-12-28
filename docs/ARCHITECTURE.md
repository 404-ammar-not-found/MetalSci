# Architecture

The Python package exposes numerical operations rather than a JAX device. All GPU
paths use the same Metal runtime. The interface determines where data lives and
which operations can be traced:

| Python | Native boundary | Execution |
|---|---|---|
| `optimize.curve_fit` (Metal) | `capi_curve_fit.mm` | Gaussian, exponential, Lorentzian, Voigt and 2D Gaussian; one SIMD group per fit, optional weights, bounds, linear-loss covariance or Huber/soft L1. |
| `optimize.curve_fit` (native CPU) | `src/cpu/fit_cpu.cpp` | Plain Gaussian and exponential fits; explicit CPU or opt-in host routing. |
| `optimize.curve_fit` (advanced) | `optimize/_advanced.py` | SciPy for custom models and by default for f64 and robust losses; hybrid uses Metal corrections with host f64 residuals. |
| `jax.fit_params`, `mlx.fit_params` | `jax.py`, `_integrations/mlx_grad.py` | Implicit reverse-mode gradients for Gaussian and exponential fits. |
| `mlx.curve_fit` | `mx.fast.metal_kernel` | MLX binds its own buffers and stream to the same embedded MSL solver. |
| `repro` | `capi_repro.mm` | Reproducible reductions; independent CPU implementation in `src/cpu/repro_cpu.cpp`. |
| `solve` | `capi_refine.mm` | GPU Cholesky, Accelerate triangular corrections on shared storage, GPU residuals; CPU LAPACK alternative. |
| `refine.batched_solve` | `capi_refine_batch.mm` | Independent tiny LU factorizations and refinements within Metal. |
| `bsolve` | `batched_solve_ffi.cpp` | CPU XLA FFI target dispatches batched solves to Metal; JAX supplies the surrounding program. |
| `ffi.matmul` | `metal_ffi.cpp` | Jittable Metal/MPS matmul. |
| `_capi.buffers` | `capi_buffers.mm` | Device discovery and resident buffer ownership. |
| `_capi` feature modules | Matching `capi_<feature>.mm` | Matmul, reductions, Cholesky, batched solves, df64 and MLP training. |

## Binding and execution

Compiled expressions assign argument positions in `_dispatch/lowering.py`, not from
buffer identity. The ABI passes these as a separate array to preserve the existing
node layout. Native `graph::Plan` validates bindings and submits ordered commands;
`Event` retains the actual storage. The ordinary float32 Tensor and eager int32
storage are separate types. See [execution contracts](features/engineering/EXECUTION.md)
for supported dtype combinations and explicit scheduling options.

## Where to make a change

[Framework design decisions](FRAMEWORK_DESIGN.md) links the upstream guidance and
explains the storage and execution boundaries. [Tensor contracts](features/core/TENSORS.md)
describe the supported resident operations.

Start at [the package exports](../python/metalsci/__init__.py). The short names
are aliases, not a separate implementation. Follow one of these paths:

- **Resident tensors:** [tensor.py](../python/metalsci/_core/tensor.py) owns shape and
  storage lifetime. [matmul.py](../python/metalsci/_dispatch/matmul.py) maps matrix
  implementations to capabilities, resolves an immutable plan and checks live
  operands. It does not submit work itself: the selected binding calls the same
  native operation as the low-level buffer API.
- **Pointwise arithmetic and creation:** [pointwise.py](../python/metalsci/_core/pointwise.py)
  and matmul both use `_core.tensor.prepare_output`. It checks storage identity rather
  than Python tensor identity because reshape views share a buffer. The lazy
  [_capi/tensor.py](../python/metalsci/_capi/tensor.py) bindings call
  [capi_tensor.mm](../src/capi/core/capi_tensor.mm). Each kernel library
  protects its pipeline cache during lookup and construction, not while encoding
  or waiting. Scalar operands travel as Metal constants.
- **Expression compilation:** [compiler.py](../python/metalsci/_dispatch/compiler.py)
  lowers fixed-shape expressions to Graph. It tracks last consumers and recycles
  exact-size temporaries. [Array bindings](../src/capi/core/capi_arrays.mm) decode descriptors.
  [Native arrays](../src/ops/core/arrays.cpp) validate signed extents and region copies.
  [Native FFTs](../src/ops/signal/fft.cpp) schedule transform stages.
- **Scheduling:** [PointwisePlan](../python/metalsci/_dispatch/pointwise.py) owns
  one reusable scratch buffer for multi-step chains. The dispatcher holds a serial
  encoder until submission. [Graph](../python/metalsci/_dispatch/graph.py) also
  schedules MPS products, ending the compute encoder before MPS and reopening
  it on the next dispatch. [Native storage leases](../src/core/allocator.cpp)
  keep cached memory live through completion, including for reshape and slice
  views. No implicit batching or fusion occurs in eager mode.
- **Matrix products:** [linalg.py](../python/metalsci/linalg.py) handles vector
  promotion, batch broadcasting and eager JAX conversion. [_capi/matmul.py](../python/metalsci/_capi/matmul.py)
  handles a single matrix pair or resident buffers. The host crossover is in
  [capi_matmul.mm](../src/capi/linalg/capi_matmul.mm), not the Python device list.
- **Fitting:** [optimize/_curve.py](../python/metalsci/optimize/_curve.py) normalizes
  host inputs and dispatches the fit. [Fit policy](../python/metalsci/optimize/_policy.py)
  selects one route: CPU, plain Metal, extended Metal, hybrid or SciPy. Extended
  Metal and SciPy share host weight and bound checks; only the Metal adapter
  converts bounds to float32 and checks for collapse. Host and resident fits
  share the iteration limit, and JAX and MLX share shape checks.
  The Metal, CPU and SciPy paths live in
  `_metal.py`, `_cpu.py` and `_advanced.py`. They import the same `FitResult` from
  `_result.py` rather than importing the public package during initialization.
  The omitted backend and explicit `auto` have different routing contracts.
  Fit calibration owns grid limits and checked profile publication. The benchmark
  owns the synthetic data, quality checks and timing loop.
  For peak mixtures, `_peak_layout.py` owns model numbers, packed parameter
  dimensions and width axes. NumPy and MLX keep separate grid checks and arithmetic: only the host raises on invalid grid values.
- **Training:** [mlp.py](../python/metalsci/mlp.py) owns the factory, cost model
  and CPU trainer. The GPU trainer calls the resident native implementation below.

The [compiler entry point](../python/metalsci/_dispatch/compiler.py) orchestrates
[symbolic values and traversal](../python/metalsci/_dispatch/ir.py),
[CSE and fusion policy](../python/metalsci/_dispatch/passes.py) and
[last-consumer lowering](../python/metalsci/_dispatch/lowering.py).
Fusion keeps binary maps and ordered scalar chains in logical form. Only lowering
packs their native flags, dimensions and scalar bits. Variance and standard
deviation use the same checked correction for tracing, recording and eager execution.
[Native planning](features/engineering/PLANS.md) separates symbolic tracing
from allocation and execution. C++ validates signed-stride Tensor extents,
assigns exact-size temporary slots, prepares binary iterator descriptors and
pins allocations in frozen plans. Python supplies logical graph nodes and
retains the live-wrapper checks. The [operator table](../schema/operators.csv)
feeds a single portable reader, `tools/quality/operator_schema.py`. The generators
use named fields for Python and preserve native aggregate order for C++. The
site and portable reference use the same validated rows. At import time the
registry binds each contract to its exported function in table order and reads
host capabilities from dispatch. Eager calls do not consult the registry.

Eager and recorded products share transpose encoding in `_core/specs.py`.
This module also checks fractional interpolation tables and validates FIR and
biquad coefficient shapes. `tools/quality/generate_ops.py` emits internal
graph instruction codes for both languages. These are distinct
from expression bytecode and array instructions. A separate bounded native workspace
services synchronous FFT, SPD and resident e-means calls.

C++ consumers link `MetalSci::Runtime` for the [typed Tensor operations](../include/metalsci/ops/tensor_ops.h).
See [embedding, memory and release checks](features/engineering/RELIABILITY.md).

The standalone [graph library](../include/metalsci/graph/plan.h) owns
[planning and submission](../src/graph/plan.cpp), including event lifetimes,
input rebinding, recurrence and expression-only rewrites. [Encoding](../src/graph/encoder.mm)
uses typed storage, not C handles. The C adapter translates handles and errors.
[Scaling and scientific plans](features/engineering/SCALING.md) covers native
mixed-radix FFT, sparse linear algebra, stable grouping and GPU permutations.

[Native execution and binding measurements](features/engineering/NATIVE.md)
cover the C++ Tensor/Shape and allocator, optional nanobind module, native
recurrences, FFT and SPD correction paths. Dense reads and assignment positions share key
interpretation in `_core/arrays.py`. `_capi/buffers.py` owns float buffer
handles from allocation, row selection and pool checkout. The Python context selects a pool;
C++ owns idle storage, accounting, and per-generation recycling. Clustering
uses [native epochs](../src/ops/cluster/emeans.cpp) with NumPy-driven shuffles
and revival callbacks on CPU/hybrid paths. [Resident e-means](features/cluster/EMEANS.md)
keeps training state and revivals on Metal, with one host permutation per epoch.
The default platform wheel uses the C ABI throughout.

## Module boundaries

[Static dependency rules](../tools/quality/check_repo.py) check direct Python imports,
including imports inside functions. Storage and pointwise operations depend on the
native bindings; matrix plans depend on storage, never the other way around at
import time. The narrow lazy exceptions are Tensor and StridedView matrix products,
Tensor's reproducible sum and two MLX callbacks. These rules do not inspect dynamic imports.

[Resident specs](../python/metalsci/_core/specs.py) supply graph opcodes, arity,
backend, broadcast and axis validation, and precision metadata. They depend on
[dtype policy](../python/metalsci/dtypes.py), not public callables. The compiler
interns identical ordered expressions, then rewrites profitable squares before
last-use analysis. [Interop](../python/metalsci/interop.py) is the explicit
copying boundary, not a fallback inside dispatch.

[Validation](../python/metalsci/_validation.py) is shared by the binding and
frontend layers. It does not choose a backend. [Factories](../python/metalsci/_core/creation.py)
own upload and fill decisions. [Signal execution](../python/metalsci/_integrations/signal.py)
preserves lazy MLX inputs. In [signal.py](../python/metalsci/signal.py), both
spectral plans use the same fixed-grid implementation for projection setup,
placement and sample checks. The bootstrap policy in `_bootstrap.py`
validates scalar options and determines how many successful refits an interval
requires. NumPy and MLX retain their own draws and quantile calculations.

MetalSci builds one shared library, not a separate GPU runtime for every operation.
Each feature owns its ctypes signatures and wrappers in `python/metalsci/_capi/`
and its C entry points in `src/capi/`. The Python package re-exports the flat API,
so callers need not know which module implements an operation. The refinement
and reproducibility APIs bind their own symbols lazily.

- `_capi/_runtime.py` locates and loads the dylib and defines pointer conversions.
  Feature bindings depend on this module, not on each other.
- `src/capi/buffer_handle.h` defines the shared resident handle. A buffer allocated
  by one module can be consumed by another without copying its contents.
- Algorithms belong in `src/ops/` or `src/cpu/`, not in the bindings. JAX adapters
  in `src/ffi/` are optional and use the same numerical operations.

The C ABI is declared in `include/metalsci/capi/`. Objective-C++ wrappers in
`src/ops/` encode operations from `kernels/<domain>/*.metal`. Python never holds Objective-C
objects directly. FFI targets are compiled only when `JAX_FFI_INCLUDE_DIR` is set.

### Python bindings

The ctypes helper `_bind(name, restype, *argtypes)` in `_capi/_runtime.py` caches
functions by name. A conflicting declaration raises `TypeError` rather than changing
a live signature. Match the native argument widths and order, using `None` for a
void return and `c_void_p` for opaque handles. The fitting wrappers use immutable
argument tuples and bind the plain and loss variants independently. Wrappers own
array validation, backend selection and status handling.
The fitting policy declares each loss's Metal code, if supported, separately from
its automatic seed preparation. The adapters retain their numerical formulas.

Run `.venv/bin/python -m pytest tests/python/core/test_capi_bindings.py` to check
signatures, lazy loading, conflicting declarations and resident transfers.

### JAX execution

JAX is optional. Inside `jax.jit`, the CPU backend passes host buffers to XLA FFI
handlers for [matrix multiplication](../examples/integrations/ffi_jit.py) and
[differentiable batched solves](features/linalg/DIFFERENTIABLE_BATCHED_SOLVE.md).
Each call copies inputs to Metal, waits for GPU completion and returns host results.
MetalSci does not register a PJRT device. For GPU-resident intermediates, use
[compiled graphs](features/core/COMPILATION.md) outside JAX tracing. See the
[wheel guide](features/engineering/WHEELS.md) for compatible JAX headers.

## Runtime primitives (`src/metal`, `src/runtime`)

- **`MetalContext`** — owns the single `MTLDevice` + `MTLCommandQueue`; the factory
  for device buffers. Process-wide singleton.
- **`MetalBuffer`** — an `id<MTLBuffer>` with `MTLResourceStorageModeShared`. On
  Apple Silicon's unified memory this means `contents()` is a valid CPU pointer and
  host↔device transfer is a plain `memcpy` — no blit encoder, no staging.
- **`KernelLibrary`** — compiles MSL modules at runtime (`newLibraryWithSource:`,
  no `metal` CLI / `.metallib` needed) and caches `MTLComputePipelineState` by
  function name.
- **`Dispatcher`** — encodes a compute pass: binds buffers at indices `0..k-1`,
  push constants at index `k`, and dispatches a 1-D or threadgroup grid.

Kernels compile with **`MTLMathModeSafe`**, so `+ − × ÷` are IEEE-exact against the
CPU/NumPy reference and `exp`/`log` are within ~1e-4 — this is what makes bit-level
parity testing possible.

## The resident MLP (`src/ops/nn/mlp.mm`) — the performance core

A `784→H→10` MLP (ReLU hidden, softmax cross-entropy, plain SGD) keeps **every**
tensor — parameters, gradients, activations, and the current minibatch — resident
on the GPU across the whole training loop. Parameters are uploaded once via
`set_params` so init matches the golden reference exactly.

The trainer submits one command buffer for a **chunk** of steps. Individual
`train_step` calls use a chunk of one. MPS transpose flags avoid materializing
`h1ᵀ`, `W2ᵀ`, and `xᵀ` for backward GEMMs. The
`1/B` averaging is baked once into `dlogits` by the fused softmax-XE kernel.

`@autoreleasepool` wraps each step's command-buffer body so the transient MPS /
encoder objects don't accumulate when driven from a Python loop (no run loop to
drain the pool otherwise).

## Numerical verification strategy

- Compare f32 bit patterns across devices, launch shapes and permutations. Use
  rational sums and products to check accuracy independently of repeatability.
- Check triangular corrections and residuals independently. Force GPU refinement for
  the LAPACK accuracy sweep; auto routing is a separate timing test.
- Check the batched solve reverse rule against JAX and finite differences. The
  [control examples](../examples/control/) use synthetic data, not physical hardware.
- For the MLP, the comparisons are:

1. **Kernel unit tests** (`tests/cpp/nn/nn_test.cpp`, `mlp_test.cpp`) — each kernel and
   the full MLP step vs a double-precision CPU reference.
2. **Golden reference** (`python/metalsci/reference.py`) — a pure-NumPy MLP that
   matches `jax.grad` to ~1e-8; the GPU matches it to ~1e-7.
3. **Correctness gate** (`tests/python/mlp/test_mlp_gate.py`) — GPU vs golden across
   seeds × batch × hidden, run before every training run locally.

## Build

CMake (Ninja, ObjC++). `kernels/<domain>/*.metal` are embedded as C++ string headers at
build time by `cmake/EmbedMetal.cmake`, then compiled from source **at runtime**
(Command Line Tools have no `metal` compiler). Targets: `metal_rt` (static runtime),
`libmetalsci.dylib` (C ABI + optional FFI handler), `kernel_tests`, `arith_demo`.

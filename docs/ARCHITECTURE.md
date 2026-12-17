# Architecture

The Python package exposes numerical operations rather than a JAX device. All GPU
paths use the same Metal runtime. The interface determines where data lives and
which operations can be traced:

| Python | Native boundary | Execution |
|---|---|---|
| `optimize.curve_fit` (Metal) | `capi_curve_fit.mm` | Gaussian, exponential, Lorentzian, Voigt and 2D Gaussian; one SIMD group per fit, optional weights, bounds, linear-loss covariance or Huber/soft L1. |
| `optimize.curve_fit` (native CPU) | `src/cpu/fit_cpu.cpp` | Plain Gaussian and exponential fits; explicit CPU or opt-in host routing. |
| `optimize.curve_fit` (advanced) | `optimize/_advanced.py` | SciPy for custom models and by default for f64 and robust losses; hybrid uses Metal corrections with host f64 residuals. |
| `jax.fit_params`, `mlx.fit_params` | `jax.py`, `_mlx_grad.py` | Implicit reverse-mode gradients for Gaussian and exponential fits. |
| `mlx.curve_fit` | `mx.fast.metal_kernel` | MLX binds its own buffers and stream to the same embedded MSL solver. |
| `repro` | `capi_repro.mm` | Reproducible reductions; independent CPU implementation in `src/cpu/repro_cpu.cpp`. |
| `solve` | `capi_refine.mm` | GPU Cholesky, Accelerate triangular corrections on shared storage, GPU residuals; CPU LAPACK alternative. |
| `refine.batched_solve` | `capi_refine_batch.mm` | Independent tiny LU factorizations and refinements within Metal. |
| `bsolve` | `batched_solve_ffi.cpp` | CPU XLA FFI target dispatches batched solves to Metal; JAX supplies the surrounding program. |
| `ffi.matmul` | `metal_ffi.cpp` | Jittable Metal/MPS matmul. |
| `_capi.buffers` | `capi_buffers.mm` | Device discovery and resident buffer ownership. |
| `_capi` feature modules | Matching `capi_<feature>.mm` | Matmul, reductions, Cholesky, batched solves, df64 and MLP training. |

## Module boundaries

MetalSci builds one shared library, not a separate GPU runtime for every operation.
Each feature owns its ctypes signatures and wrappers in `python/metalsci/_capi/`
and its C entry points in `src/capi/`. The Python package re-exports the flat API,
so callers need not know which module implements an operation. The newer refinement
and reproducibility APIs bind their own symbols lazily.

- `_capi/_runtime.py` locates and loads the dylib and defines pointer conversions.
  Feature bindings depend on this module, not on each other.
- `src/capi/buffer_handle.h` defines the shared resident handle. A buffer allocated
  by one module can be consumed by another without copying its contents.
- Algorithms belong in `src/ops/` or `src/cpu/`, not in the bindings. JAX adapters
  in `src/ffi/` are optional and use the same numerical operations.

The C ABI is declared in `include/metalsci/capi/`. Objective-C++ wrappers in
`src/ops/` encode operations from `kernels/*.metal`. Python never holds Objective-C
objects directly. FFI targets are compiled only when `JAX_FFI_INCLUDE_DIR` is set.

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

## The resident MLP (`src/ops/mlp.mm`) — the performance core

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

1. **Kernel unit tests** (`tests/cpp/nn_test.cpp`, `mlp_test.cpp`) — each kernel and
   the full MLP step vs a double-precision CPU reference.
2. **Golden reference** (`python/metalsci/reference.py`) — a pure-NumPy MLP that
   matches `jax.grad` to ~1e-8; the GPU matches it to ~1e-7.
3. **Correctness gate** (`tests/python/test_mlp_gate.py`) — GPU vs golden across
   seeds × batch × hidden, run before every training run locally.

## Build

CMake (Ninja, ObjC++). `kernels/*.metal` are embedded as C++ string headers at
build time by `cmake/EmbedMetal.cmake`, then compiled from source **at runtime**
(Command Line Tools have no `metal` compiler). Targets: `metal_rt` (static runtime),
`libmetalsci.dylib` (C ABI + optional FFI handler), `kernel_tests`, `arith_demo`.

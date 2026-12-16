# Architecture

The Python package exposes numerical operations rather than a JAX device. All GPU
paths use the same Metal runtime. The interface determines where data lives and
which operations can be traced:

| Python | Native boundary | Execution |
|---|---|---|
| `repro` | `capi_repro.mm` | Reproducible reductions; independent CPU implementation in `src/cpu/repro_cpu.cpp`. |
| `solve` | `capi_refine.mm` | GPU Cholesky, Accelerate triangular corrections on shared storage, GPU residuals; CPU LAPACK alternative. |
| `refine.batched_solve` | `capi_refine_batch.mm` | Independent tiny LU factorizations and refinements within Metal. |
| `bsolve` | `batched_solve_ffi.cpp` | CPU XLA FFI target dispatches batched solves to Metal; JAX supplies the surrounding program. |
| `ffi.matmul` | `metal_ffi.cpp` | Jittable Metal/MPS matmul. |
| `_capi` | `metal_capi.mm` | Eager operations, explicit resident buffers, and the MLP trainer. |

The C ABI is declared in `include/jaxmetal/capi/`. Objective-C++ wrappers in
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
2. **Golden reference** (`python/jaxmetal/reference.py`) — a pure-NumPy MLP that
   matches `jax.grad` to ~1e-8; the GPU matches it to ~1e-7.
3. **Correctness gate** (`tests/python/test_mlp_gate.py`) — GPU vs golden across
   seeds × batch × hidden, run before every training run locally.

## Build

CMake (Ninja, ObjC++). `kernels/*.metal` are embedded as C++ string headers at
build time by `cmake/EmbedMetal.cmake`, then compiled from source **at runtime**
(Command Line Tools have no `metal` compiler). Targets: `metal_rt` (static runtime),
`libmetal_capi.dylib` (C ABI + optional FFI handler), `kernel_tests`, `arith_demo`.

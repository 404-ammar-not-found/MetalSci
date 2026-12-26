# Framework design decisions

Research notes for the incremental framework migration. These are MetalSci decisions informed by the linked sources, not claims that those projects use this exact design.

## Audit remediation gates

Review of [FX tracing](https://github.com/pytorch/pytorch/blob/main/torch/fx/proxy.py),
[OpInfo](https://github.com/pytorch/pytorch/blob/main/torch/testing/_internal/opinfo/core.py),
[SciPy CG](https://github.com/scipy/scipy/blob/main/scipy/sparse/linalg/_isolve/iterative.py)
and [package development](https://github.com/Naareman/python-package-development)
informs these changes: reject unsupported value-dependent tracing, test every
backend against an independent contract, and test installed consumers separately.
CG uses relative recursive residuals, not a certificate of forward error. Scale
extreme RHS values on-device before forming squared metrics. Preserve normal-range
arithmetic, ABI symbols, opt-in ordering, routing and performance gates. New
optimisations require completed-call comparisons on matched hardware.

For FFTs compare [MLX Metal planning](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/fft.cpp)
and [PocketFFT](https://github.com/mreineck/pocketfft/blob/cpp/pocketfft_hdronly.h).
Require independent complex forward/inverse checks for strided lines, batch and
prime lengths. Combine adjacent binary stages in registers without changing their
bit-reversal convention. Use a padded convolution internally for expensive prime
factors; never change the public transform length. Measure warmed plans separately
from setup, report additional storage and retain the original 1-D path.

## Evidence and application

- [PyTorch native operators](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md): Declare implementations per operation. Separate availability from policy. Keep the host matmul crossover in C++; do not duplicate its threshold in Python.
- [PyTorch OpInfo](https://github.com/pytorch/pytorch/blob/main/torch/testing/_internal/opinfo/core.py): Pair implementation metadata with independent reference, sample and error cases in tests. Test every advertised backend, not just auto.
- [NumPy copies and views](https://github.com/numpy/numpy/blob/main/doc/source/user/basics.copies.rst): Separate storage from metadata. Full contiguous reshapes remain tensors. Explicit strided views share storage with a separate read-only API; Tensor transpose still materializes a contiguous result.
- [SciPy array API development](https://docs.scipy.org/doc/scipy/dev/api-dev/array_api.html): Preserve the input array family on new tensor calls. Reject mixed residency rather than silently transferring. Keep the legacy eager JAX return type for non-tensor matmul.
- [NumPy NEP 18](https://github.com/numpy/numpy/blob/main/doc/neps/nep-0018-array-function-protocol.rst): Foreign arrays need intentional dispatch semantics. Do not implement partial NumPy overrides or implicit host conversion; expose explicit downloads.
- [Apple Metal command buffers](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/CommandBuffers.html): Avoid unnecessary submissions while keeping the GPU fed. Preserve chunked training, async jobs and specialised native plans. A Python plan caches selection and dimensions; it does not fuse commands.
- [MLX lazy evaluation](https://github.com/ml-explore/mlx/blob/main/docs/src/usage/lazy_evaluation.rst): Make execution and synchronization boundaries visible. Do not time lazy graph construction as computation or force evaluation in framework adapters.
- [PyTorch benchmark Timer](https://github.com/pytorch/pytorch/blob/main/torch/utils/benchmark/utils/timer.py): Warm up, measure multiple completed calls, report median and dispersion. Separate host transfers, resident compute and reusable-plan execution. Compare like hardware, library builds and shapes.
- [pytest good practices](https://github.com/pytest-dev/pytest/blob/main/doc/en/explanation/goodpractices.rst): Exercise the installed distribution outside the checkout as well as editable development. Verify wheel resources and optional dependency isolation.
- [Naareman's package skill](https://github.com/Naareman/python-package-development/tree/main/skills/python-package-development/references) (API, testing, docs and pre-commit): keep one public surface, negative tests and a reproducible reference check. Use a static architecture gate on Linux; inspect actual exports only with the native library built.
- [Python design patterns, type safety and testing skills](https://github.com/wshobson/agents/tree/main/plugins/python-development/skills): separate responsibilities rather than splitting at an arbitrary line count. Use typed, immutable records and parametrized contract tests. Keep reference oracles independent.
- [PyTorch native dispatcher](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md): associate operators with concrete implementations. In MetalSci the built-in registry describes supported paths, not installed hardware. Resolve once per plan, not once per kernel call.
- [Naareman scaffold](https://github.com/Naareman/python-package-development/blob/main/skills/python-package-development/references/01-scaffold.md) and [packaging pitfalls](https://github.com/Naareman/python-package-development/blob/main/skills/python-package-development/references/07-common-mistakes.md): keep importable code isolated under `python/` and tests outside the wheel. The [mirrored native domains](../kernels/README.md) are MetalSci's adaptation, not a Python packaging requirement. Verify the two MLX shader resources from an installed wheel.
- [Naareman Python package API guide](https://github.com/Naareman/python-package-development/blob/main/skills/python-package-development/references/02-api-design.md): Use consistent names and actionable typed exceptions. Preserve ValueError/RuntimeError compatibility and avoid printing from numerical routines.

## Change sequence and acceptance criteria

1. Capture a local performance baseline before changing dispatch. Keep fixed-seed numerical controls separate from timing. A timing gate is not proof of speed equivalence.
2. Establish the smallest complete path: matrix metadata → capability selection → reusable plan → existing native implementation. Keep metadata immutable and selection off the repeated execution path. Keep old array and raw buffer APIs usable.
3. Require a second operation to use the same ownership and validation rules before expanding the abstraction. Document destructive operations explicitly. Never silently substitute a CPU implementation or lower precision.
4. Grow shared tests with each backend: invalid shapes, released storage, dtype, aliasing, explicit transfer boundaries, reference accuracy, and direct versus planned parity. Retain specialised bitwise, gradient and conditioning tests.
5. Migrate other domains only when their contracts fit. In particular, fit profiles, reproducible reductions and refinement have different decision rules. Do not collapse storage, accumulation and residual precision into one dtype.
6. Keep JAX tracing and MLX streams under their framework owners. New interoperability requires lifetime and synchronization tests. Defer graph compilation, allocators, zero-copy exchange and custom autograd until measured workloads justify them.

## What gets reused?

Run `.venv/bin/python tools/maintenance/audit_primitives.py` for a syntax inventory of the
package, examples and benchmarks. Before adding pointwise tensors, the package
had 90 reshape calls across 15 files, 21 ravel calls across nine, 27 empty calls
across 12 and 23 sum calls across 12. Multiplication occurred at 177 sites across
24 files, addition at 127 across 22, subtraction at 118 across 19 and division
at 93 across 14. These include shape calculations, scalar math and non-NumPy
libraries. They measure reach, **not** execution frequency or GPU suitability.

Prioritize shape metadata, storage lifetime, output validation and arithmetic.
Retain the specialized host conversions (36 asarray and 28 ascontiguousarray
calls) where dtype, precision or framework ownership differs. Do not turn every
NumPy operation into a blocking GPU submission. The first integration workload
is [residual scoring](../examples/intro/resident_residual.py): matmul, subtraction,
squaring and a scalar reduction use two reusable intermediates.

## Mixed resident execution

[PyTorch views](https://github.com/pytorch/pytorch/blob/main/docs/source/tensor_view.md)
share storage, while its [allocator and graph notes](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md)
distinguish live references from reusable memory. Apply those distinctions here:
explicit read-only strided views, scoped exact-size reuse only after the last
storage reference, and fixed graph operands with one synchronous submission.
Reuse the resident MLP's encoder boundaries around MPS. Keep order-changing
reductions and fusion explicit; compare to separate passes on the same device.

## Compilation and layout boundaries

[Inductor memory planning](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/memory_planning.py)
tracks live ranges and [wrapper reuse keys](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/wrapper.py)
distinguish storage requirements. For fixed float32 graphs use last consumers,
exact element counts and a dedicated output; never recycle an input during its
last read. Keep explicit writes available. Validate strided extents before Metal
reads and leave order-changing dense kernels opt-in. Separate hardware and
protocol identity from the build hash when comparing releases.

## Operator and precision consolidation

[ATen native schemas](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md)
separate operator definitions from implementations. Use immutable, dependency-light
specifications for the shared resident subset, not a dynamic plugin registry.
[Inductor post-grad passes](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/fx_passes/post_grad.py)
motivate distinct canonicalization and fusion before storage assignment. Preserve
operand order and use stored scalar bits as keys. Following the distinction in
[NEP 50](https://numpy.org/neps/nep-0050-scalar-promotion.html), describe weak
scalars separately from array storage: explicit uploads convert, but resident
operations never silently change storage or move data to another backend.

## Review rule

For each migration record the public contract, transfer count, numerical guarantees, benchmark command, observed limitations and rollback path. A new namespace alone is not an architecture. A generic interface that obscures a backend-specific accuracy guarantee is a regression.

## Hardening audit and clustering design

The largest Python module is an independent numerical oracle (263 lines), not a
candidate for sharing production code. In contrast the compiler mixes tracing,
DAG traversal, cost policy and scratch allocation. Separate passes over immutable
values, as in [FX](https://docs.pytorch.org/docs/stable/fx.html). Keep ABI decoding
private to the C bridge but separate graph encoding from submission. The two
core C wrappers total 384 lines before changes. Leave specialised MLP (429 lines)
and refinement (358) intact until their hardware tests justify further changes.
Move per-name precision exceptions into the same specifications as graph ops.
Use explicit destinations for composite statistics and quadrature, not implicit
storage conversion. Follow [PyTorch timing guidance](https://docs.pytorch.org/docs/stable/benchmark_utils.html)
for warmup and completion, and test [package metadata](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
against each supported interpreter in isolated environments.

[e-means v1](https://arxiv.org/html/2611.09501v1), Algorithm 1, equations 5–8
and Table 2 specify shuffled EMA training, count-weighted revival and last-epoch
means. Use bounded nearest-centre searches, a host reference and an explicitly
hybrid device option. Do not claim the paper's speedups on Apple hardware.

## Standalone execution and scaling

Reviewed PyTorch's [typed dispatcher](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/core/dispatch/Dispatcher.h),
[event interface](https://github.com/pytorch/pytorch/blob/main/c10/core/Event.h),
[spectral operations](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/SpectralOps.cpp)
and [sparse math](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/sparse/SparseTensorMath.cpp).
Require a plan test linked against metal_rt alone. Keep raw handle translation
in the C adapter, pin resources until completion, and use queue ordering for
single-queue dependencies. Never delete observable explicit graph writes.
Validate rebindings before submission. Preserve deterministic grouping as a
control. Benchmark alternatives on completed, independently checked results;
report CPU staging, dtype, normalization, workspace and algorithmic limits.

## Second native migration: acceptance criteria

Reviewed [ATen TensorIterator](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/TensorIterator.h)
and [native_functions.yaml](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml):
keep the contiguous fast path, infer joint shapes and zero strides centrally, and
use scoped generated contracts rather than one global opcode space. Require
storage-bound checked views, frozen plans retaining storage through completion,
and exact last-use reuse with a distinct final output. Preserve serial reduction
order. Device EMA is a distinct opt-in float32 contract, not a substitute for
CPU or hybrid accumulation. Check duplicate indices and empty groups explicitly.
[Packaging guidance](https://nanobind.readthedocs.io/en/latest/packaging.html)
and [Clang profiling](https://clang.llvm.org/docs/UsersManual.html) motivate
isolated ABI builds and paired trained/untrained native workloads. Do not change
shipping flags or wheel compatibility based on microbenchmarks alone.

## Native-first boundaries

[TensorImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h)
and [StorageImpl](https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h)
separate layout from shared backing storage. Use this for native view lifetimes
and bounded scratch, not a second independent Python allocation cache. Move
loops with repeated submissions and temporary construction first. Keep Python
tracing and NumPy's seeded RNG protocol. Compare the [nanobind benchmark](https://nanobind.readthedocs.io/en/latest/benchmark.html)
claims locally against pybind11; test owned views, scalar calls and [GIL release](https://pybind11.readthedocs.io/en/stable/advanced/misc.html)
separately. Preserve the interpreter-neutral C ABI for coarse calls. Keep Release
-O3 without fast math; validate actual compile lines and independent outputs.

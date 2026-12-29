# Contributing

Thanks for your interest. This is a learning-focused numerical computing project, so
clarity and correctness matter more than feature count.

## Prerequisites

- macOS on **Apple Silicon** with **Xcode Command Line Tools** (`xcode-select
  --install`). A full Xcode is *not* required — MSL is compiled at runtime.
- [Homebrew](https://brew.sh), and [`uv`](https://docs.astral.sh/uv/) for Python.

## Setup

```bash
brew install cmake ninja
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"

cmake -S . -B build -G Ninja \
  -DJAX_FFI_INCLUDE_DIR=$(.venv/bin/python -c "import jax.ffi; print(jax.ffi.include_dir())")
cmake --build build
```

## Test before you push

Run these commands after the editable install above. Tests, examples and benchmarks
import the installed package; do not prepend `python/` to `sys.path`.

```bash
uvx ruff@0.17.8 check python tests/python tools benchmarks examples site-src
uvx ruff@0.17.8 format --check python tests/python tools benchmarks examples site-src
git ls-files -z '*.cpp' '*.h' '*.mm' | xargs -0 uvx --from clang-format==20.1.8 clang-format --dry-run --Werror
ctest --test-dir build --output-on-failure     # C++ kernels + runtime + MLP
.venv/bin/python -m pytest tests/python
METALSCI_PERF=1 .venv/bin/python -m pytest tests/python -m perf
.venv/bin/python python/metalsci/reference.py   # golden reference vs jax.grad
```

Run `bash tools/quality/verify_numerics.sh` for a clean out-of-tree build, three correctness
runs, timing gates and the active numerics benchmarks. Run locally on a Metal GPU. CTest exit code 125 means skipped, not verified.
Use fixed seeds and mark every timing assertion `@pytest.mark.perf`. Include a negative
control for accuracy tests, e.g. a plain f32 sum that loses the low bits. Keep Metal
safe math enabled and disable contraction for reproducible CPU reference arithmetic.

## GitHub-hosted checks

GitHub-hosted Linux runners check the source, numerical reference routines,
performance comparison rules and documentation. GitHub-hosted Apple Silicon
runners compile the native code and C++ consumer, exercise CPU tests and check
the installed wheel. They do not establish Metal GPU correctness or speed.

CI installs third-party Python packages at the versions pinned in
`.github/ci-constraints-requirements.txt`, so upstream releases cannot break
an unrelated commit. Dependabot proposes updates monthly in one grouped pull
request. If one fails to resolve, or bumps a package for only some Python
versions, run `python tools/maintenance/update_ci_constraints.py` instead and
let CI test the diff.

No self-hosted runner, background job or scheduled local verification is needed.
Run the full numerics gate above only when you want to check real Metal hardware.
For optional local timing history see [fleet verification](docs/features/engineering/EXECUTION.md#fleet-histories-and-verification).

## Adding a resident operation

Read [the design decisions](docs/FRAMEWORK_DESIGN.md) first. State accepted shapes,
precision, lifetime, aliasing and transfer rules. Test every supported backend against
an independent reference and include a failing input. For a planned operation verify
that output reuse avoids new transfers and allocations; see `tests/python/core/test_tensor.py`.
Keep native hardware benchmarks separate from ordinary correctness tests.

~~~bash
.venv/bin/python benchmarks/core/bench_framework.py --output /tmp/metalsci-before.json
# After a Python-only change, on the same machine and native build:
.venv/bin/python benchmarks/core/bench_framework.py --baseline /tmp/metalsci-before.json
~~~

## Architecture and API checks

Run `python tools/quality/check_repo.py` and `python tools/quality/test_check_repo.py`
without importing the package. Source CI also runs Ruff and package-wide mypy. Only missing optional
JAX, MLX and ML extra imports are exempted; install those integrations locally to check
against their actual APIs. The [release notes](docs/features/engineering/RELIABILITY.md)
include standalone CMake consumer tests and the numerical-range regressions.
After an API change, rebuild locally and run
`.venv/bin/python tools/quality/api_reference.py`. Commit the refreshed [reference](docs/API.md).
The local numerics gate uses `--check` to reject stale output. See the
[registration guide](docs/features/engineering/OPERATORS.md) for new tensor operators.

## Where a change belongs

- Keep public imports in the domain module. Tensor storage and operations live in
  `python/metalsci/_core/`, selection and plans in `_dispatch/`, and private
  optional adapters in `_integrations/`. Keep optional imports lazy.
- Match the native domain in `src/capi/<domain>/`. Keep shared handles in
  `src/capi/` and public ABI declarations in `include/metalsci/capi/`.
- Put correctness tests in `tests/python/<domain>/` and measurements in
  `benchmarks/<domain>/`. Use [shared timing](benchmarks/_timing.py) for
  comparable runs. Independent reference checks go in `benchmarks/validation/`.
- Add a guide under `docs/features/<domain>/` and link it in the [index](docs/README.md).
  Put runnable demos in `examples/intro/`, `scientific/`, `control/` or `integrations/`.
- Keep wheel tooling in `tools/packaging/`, verification in `tools/quality/`
  and repository audits in `tools/maintenance/`.

## Python and C++ conventions

- Follow [PEP 8](https://peps.python.org/pep-0008/): four spaces and a 79-column
  code target. Keep literal data, URLs and diagnostics intact when wrapping
  would change their meaning. Use Ruff for formatting and lint checks.
  Declare public names as a literal tuple. Declare other module-level data as a
  tuple, frozenset or `MappingProxyType`; `tools/quality/check_repo.py` rejects
  list, dict and set literals there. Use [strict zip](https://peps.python.org/pep-0618/)
  for parallel sequences that must have the same length.
- Release native handles with `weakref.finalize`, registered once the handle
  is known to be valid, not `__del__`. Explicit `free()`/`close()` call the
  stored finalizer. `check_repo.py` rejects `__del__` in the package.
- Check array lengths and ranks before packing ctypes arguments. Keep native
  checks too: C++ callers do not go through Python. Test malformed inputs as
  well as valid numerical results.
- Use context managers for temporary resources. Stage a replacement in the
  destination filesystem, close it before publishing and preserve the previous
  file on failure. Catch the errors you can handle, retaining the original cause.
- Follow the [LLVM Coding Standards](https://llvm.org/docs/CodingStandards.html)
  for C++ and Objective-C++: two spaces, 80 columns, attached braces and
  descriptive names. Use clang-format with the repository LLVM preset. Preserve
  existing public spelling and ABI, and match neighbouring names when extending
  existing code. The generated contracts and captured website examples are
  verified separately; do not reformat them by hand.
- Use named casts (`static_cast<size_t>(n)`), not C-style `(size_t)n`;
  `tools/quality/check_repo.py` rejects arithmetic C-style casts. At the C
  ABI, start every exported function with `metalsci::capi::clear_last_error()`
  and report failures with
  `metalsci::capi::fail(code, message)` from `src/capi/last_error.h`; do not
  print to stderr. In Python, wrap the message of an exception raised for a
  native failure in `native_error(...)` so it carries the native reason.
  Release functions (`*_free`, `*_destroy`, `*_close`) never clear or set
  the message: Python finalizers run them at any time. `check_repo.py`
  enforces both rules.
- Keep C++ free of compiler warnings (CI builds with
  `-DCMAKE_COMPILE_WARNING_AS_ERROR=ON`) and of the bug-finding checks in
  `.clang-tidy`; the macOS workflow shows the exact command, which reads
  `build/compile_commands.json`. Configure with `-DMETALSCI_SANITIZE=ON` for an
  AddressSanitizer and UBSan build before changing memory or index arithmetic.
- Follow the [C++ Core Guidelines on resource management](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#S-resource).
  Use automatic owners internally. At the C interface, pair every transferred
  owning handle with an explicit release operation and keep exceptions in C++.
- Initialise a cached kernel library in one function-local static declaration:
  `static KernelLibrary lib(ctx, "name", source);` or
  `static KernelLibrary lib(ctx, register_kernels);`. Failed construction releases
  partially registered modules and the next call retries automatically.

## Adding a kernel (the golden path)

Every new op lands with a numeric test **first**. Pick the same [domain](kernels/README.md)
for shader, wrapper and tests. Run one domain with e.g.
`ctest --test-dir build -L numerics --output-on-failure`.

1. Write the MSL in the relevant `kernels/<domain>/*.metal` (buffers at indices `0..k-1`,
   push constant at index `k`, guard `if (gid >= n) return;`). If it's a new file,
   list its domain-relative path (e.g. `core/elementwise.metal`) in `kernels/Sources.cmake`.
2. Add a `_into` C++ wrapper in `src/ops/<domain>/` (header in `include/metalsci/ops/`) that
   takes explicit dims and does **not** wait — so a scheduler can chain a whole step
   and sync once. Mirror `src/ops/nn/nn.mm`.
3. Add a `TEST(...)` in `tests/cpp/<domain>/` comparing the GPU output to a **double-precision
   CPU reference**. Each `TEST(...)` auto-registers as its own CTest case. Add the
   file to `TEST_SRCS` in `CMakeLists.txt` if it's new.
4. Tolerances: `1e-6` for `+ − × ÷` (safe-math is bit-exact), `1e-4` for `exp`/`log`.

## Runtime and packaging contracts

- **C++/ObjC++17**, namespace `metalsci`, PIMPL for headers that must stay pure C++
  (so they can be included from `.cc` translation units). No exceptions across the C
  ABI — wrap in `try/catch` and return an error code.
- **Buffers** are always `MTLResourceStorageModeShared` (unified memory). Never
  introduce a `Private` buffer without a blit path — it breaks the `memcpy`
  assumption centralized in `MetalBuffer`.
- **Python**: implement operations in their domain module, list public names in
  `__all__`, and re-export common names from `python/metalsci/__init__.py` rather
  than adding forwarding wrappers. Keep optional framework imports out of the base
  import path. Cover aliases and installation behavior in `tests/python/core/test_package_api.py`.
  For packaging changes, run `.venv/bin/python tools/packaging/build_wheel.py --jax-ffi`
  to test a fresh installation outside the checkout.
- **ctypes**: bindings in `python/metalsci/_capi/` must set `argtypes`/`restype` for **every**
  function (an unset `c_void_p` argtype truncates 64-bit handles → segfault).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the layering and the
single-command-buffer design.

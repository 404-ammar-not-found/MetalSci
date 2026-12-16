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

```bash
ctest --test-dir build --output-on-failure     # C++ kernels + runtime + MLP
.venv/bin/python -m pytest tests/python
METALSCI_PERF=1 .venv/bin/python -m pytest tests/python -m perf
.venv/bin/python python/metalsci/reference.py   # golden reference vs jax.grad
```

Run `bash tools/verify_numerics.sh` for a clean out-of-tree build, three correctness
runs, timing gates and the active numerics benchmarks. Run locally on a Metal GPU. CTest exit code 125 means skipped, not verified.
Use fixed seeds and mark every timing assertion `@pytest.mark.perf`. Include a negative
control for accuracy tests, e.g. a plain f32 sum that loses the low bits. Keep Metal
safe math enabled and disable contraction for reproducible CPU reference arithmetic.

## Adding a kernel (the golden path)

Every new op lands with a numeric test **first**. The workflow:

1. Write the MSL in the relevant `kernels/*.metal` (buffers at indices `0..k-1`,
   push constant at index `k`, guard `if (gid >= n) return;`). If it's a new file,
   add an `embed_metal(...)` line in `CMakeLists.txt`.
2. Add a `_into` C++ wrapper in `src/ops/` (header in `include/metalsci/ops/`) that
   takes explicit dims and does **not** wait — so a scheduler can chain a whole step
   and sync once. Mirror `src/ops/nn.mm`.
3. Add a `TEST(...)` in `tests/cpp/` comparing the GPU output to a **double-precision
   CPU reference**. Each `TEST(...)` auto-registers as its own CTest case. Add the
   file to `TEST_SRCS` in `CMakeLists.txt` if it's new.
4. Tolerances: `1e-6` for `+ − × ÷` (safe-math is bit-exact), `1e-4` for `exp`/`log`.

## Conventions

- **C++/ObjC++17**, namespace `metalsci`, PIMPL for headers that must stay pure C++
  (so they can be included from `.cc` translation units). No exceptions across the C
  ABI — wrap in `try/catch` and return an error code.
- **Buffers** are always `MTLResourceStorageModeShared` (unified memory). Never
  introduce a `Private` buffer without a blit path — it breaks the `memcpy`
  assumption centralized in `MetalBuffer`.
- **Python**: keep the public surface in `python/metalsci/__init__.py`; the ctypes
  binding lives in `python/metalsci/_capi/` and must set `argtypes`/`restype` for **every**
  function (an unset `c_void_p` argtype truncates 64-bit handles → segfault).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the layering and the
single-command-buffer design.

# Precompiled macOS arm64 wheels

**Previous problem.** Before the PEP 517 backend, `uv build --wheel` produced `metalsci-0.8.0-py3-none-any.whl` without
`libmetalsci.dylib`. When this wheel is installed outside a checkout, `import metalsci`
raises `FileNotFoundError: Could not locate libmetalsci.dylib` unless the user has CMake,
Ninja and the Command Line Tools and builds the library themselves.
`tools/packaging/build_wheel.py` produces `metalsci-0.8.0-py3-none-macosx_14_0_arm64.whl`. This wheel
contains the dylib, and a clean `uv pip install` of it runs the native GPU curve fit.
No compiler or JAX is needed.

Normal `uv build` now builds an sdist and a platform wheel with the C ABI.
The backend reuses the release builder’s native inspection and RECORD checks.
Editable installs use the local developer build. Only the internal payload stage
omits the library; it is never a standalone release artifact.

## Reproduce

```bash
python3 tools/packaging/build_wheel.py                       # NumPy-only wheel + test
python3 tools/packaging/build_wheel.py --jax-ffi             # + XLA FFI handlers + JAX test
python3 tools/packaging/build_wheel.py --jax-ffi --matrix    # CPython 3.10–3.12
# Add --previous /path/to/previous.whl to test in-place replacement.
python3 tools/packaging/build_wheel.py --work-dir /tmp/w --out-dir /tmp/wheels --macos-target 14.0
python3 tools/packaging/build_wheel.py --jax-ffi-include "$(python -c 'import jax.ffi;print(jax.ffi.include_dir())')"
```

Any Python 3.10+ can run the script. It needs `uv`, `cmake`, `ninja`, `git`, and the Xcode
CLT (`otool`, `lipo`, `nm`). The script writes nothing to the checkout. It refuses a
`--work-dir` or `--out-dir` inside the checkout, and it never uses `./build` or `./.venv`.

## Experimental extension builds

The default platform wheel continues to use the C ABI. With nanobind installed
in the build venv, the following build and test two separate Python 3.12 wheels:

```sh
uv pip install --python .venv nanobind==3.1.0
.venv/bin/python tools/packaging/build_wheel.py --binding cpython
.venv/bin/python tools/packaging/build_wheel.py --binding abi3
```

The first uses the matching CPython tag and the second CMake's Development.SABIModule
and nanobind STABLE_ABI. Both use an @loader_path rpath and require
`METALSCI_NANOBIND=1` at runtime. The isolated smoke test enables it and checks
native object construction. CPython 3.12 accepted both cp312-cp312 and cp312-abi3.
The latter cannot serve 3.10/3.11; the package's existing Python upper bound also
excludes 3.13+. There is no reduction in the supported matrix from replacing the
portable wheel. Do not use --matrix with --binding. This is not a forward ABI
compatibility test on future interpreters.

## How it works

1. **Snapshot.** The script copies `git ls-files --cached --others --exclude-standard`
   into `<work>/src`. The copy includes tracked and untracked files from the working tree
   but skips ignored ones, so it has no `build/`, `.venv/`, `__pycache__/`, `*.dylib` or
   `*.egg-info`. Building from this snapshot keeps setuptools' `build/` and `egg-info`
   output out of the checkout.
2. **Native build in a fresh CMake directory.** The script runs
   `cmake -S <work>/src -B <work>/cmake -G Ninja` with Release, `CMAKE_OSX_ARCHITECTURES=arm64`
   and `CMAKE_OSX_DEPLOYMENT_TARGET=14.0`. It adds `-Werror=unguarded-availability(-new)`
   and passes `JAX_FFI_INCLUDE_DIR` empty unless `--jax-ffi` is set. It then builds only
   `--target metalsci`. Default FFI headers are pinned to jaxlib 0.6.2 for
   [runtime compatibility](HARDENING.md). Explicit include directories override this.
   With `--jax-ffi`, the script gets the include dir from a throwaway
   `uv run --isolated --no-project --with jax==0.6.2 --with jaxlib==0.6.2` environment.
3. **Inspect the dylib.**
   - `lipo -archs` must report exactly `arm64`.
   - `otool -l` reads `LC_BUILD_VERSION minos`, which is the macOS floor the loader enforces.
   - `otool -L` must list only `/System/Library/` and `/usr/lib/` dependencies, so no
     delocation is needed.
   - `nm -gU` checks that the FFI handler symbols are present exactly when `--jax-ffi` was
     requested.
4. **Platform tag from `minos`.** If `minos` is 14.0, the tag is `macosx_14_0_arm64`.
   pip and `packaging` generate only `macosx_<major>_0` tags for macOS 11 and later, so a
   non-zero minor rounds **up**: 14.5 becomes `macosx_15_0`. Tagging 14.5 as `macosx_14_0`
   would claim compatibility with a system that cannot load the library.
5. **Pure wheel, then retag with standard tooling.**
   - `uv build --wheel -Cmetalsci-payload=1 <work>/src --out-dir <work>/stage` builds the pure wheel.
   - `wheel unpack` (from `uvx --from "wheel>=0.43,<1"`) unpacks it.
   - The dylib is copied to `metalsci/libmetalsci.dylib`. `_find_dylib` already checks this
     location before `build/`.
   - In `WHEEL`, `Root-Is-Purelib` is set to `false` and `Tag` to `py3-none-<platform>`.
   - `wheel pack` regenerates `RECORD` and the filename.

   The tag is `py3-none` because the dylib is loaded with ctypes and has no CPython ABI.
   The FFI handlers use only the header-only XLA FFI API and do not link jaxlib.
6. **Verify the wheel.** Every `RECORD` entry must match the zip members, with sha256 and
   size recomputed. `WHEEL` must contain the new tag and the platlib flag. The bundled dylib
   must be byte-identical to the CMake output.
7. **Test outside the checkout.** The script creates `uv venv` environments under
   `<work>`, installs only the wheel, and runs `python -I` with cwd `<work>/test-cwd`.
   It removes `METALSCI_DYLIB` and `PYTHONPATH` from the environment.
   - **NumPy-only environment:**
     - `jax` is not installed, and importing `metalsci` does not import it.
     - `library_path()` is the dylib in site-packages, not a file in the checkout.
     - `curve_fit("gaussian")` runs on 256 noisy curves with a fixed seed, along with
       `reduce_sum`.
     - Negative control: an exponential fit of the same data must have a median RSS more
       than 100× higher.
   - **`--jax-ffi` only:** a second environment installs `wheel[jax]` and checks
     `jax.jit(metalsci.ffi.matmul)` against a float64 NumPy matmul.

## Results (M4 Pro, macOS 26.6.2, SDK 26.4, uv 0.11.15, 2026-12-16)

| Build | Wheel | minos | FFI symbols | Clean-install test |
|---|---|---|---|---|
| default | `metalsci-0.8.0-py3-none-macosx_14_0_arm64.whl` | 14.0 | none | 256/256 fits converge, max param err 1.24e-3, median RSS 6.0e-5; reduce_sum rel err 2.0e-8 |
| `--jax-ffi` (jax 0.12.1) | same filename | 14.0 | present | same NumPy results; `jit(ffi.matmul)` max err 5.7e-6 |

The dylib is 315,600 bytes and has 9 dependencies, all system ones (Metal, MPS,
Accelerate, Foundation, CoreFoundation, libobjc, libc++, libSystem). The wheel has 35
RECORD entries.

## Invariants

- **Deployment target ≤ minos ≤ tag.** The tag comes from `otool`, not from
  `--macos-target`. If a dependency or toolchain raises `minos`, the tag follows it.
  `-Werror=unguarded-availability` turns an unguarded API newer than the target into a
  build error. The repository already guards its macOS 15 calls with `@available`.
- The FFI and NumPy-only wheels have **the same filename**. Keep them in separate
  `--out-dir`s. The JAX extra still installs `jax[cpu]`. A wheel built without FFI fails
  lazily, with the "libmetalsci lacks …" message from `metalsci.ffi`, and only when FFI is
  used.
- Install name is `@rpath/libmetalsci.dylib`. ctypes loads it by absolute path, so no
  rpath fix-up is needed. The only dependencies are system libraries, which `otool -L`
  enforces.

## Limits

- The script builds only for arm64. It does not build universal2 wheels, because Apple
  GPUs ship only on arm64 Macs. There is no x86_64 Metal path to test.
- It has been tested on one machine only. The 14.0 floor comes from the build flags and
  load commands; the wheel has not run on a real macOS 14 system. GPU behaviour on other
  Apple GPU families is covered by the repository test suite, not by this script.
- Building it does not upload or sign it, and it is not notarized. `docs/README.md` does
  not list this doc yet, because that file is owned elsewhere.
- `uv build` and `uvx wheel` need network access, or the packages already in the uv cache,
  to fetch `setuptools`, `wheel`, `numpy` and, with `--jax-ffi`, `jax`.

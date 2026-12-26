# Native execution and binding decision

## Where the time went

`benchmarks/core/bench_native.py` runs the previous Python orchestration and new
native path in alternating order, checks output bits and measures 31 completed
calls after warmup. Inputs are resident. M4 Pro, median ± MAD in µs:

| Workload | Prior | Native | Speedup |
|---|---:|---:|---:|
| Autonomous RK4, y'=-y, 4096 states, eight steps | 13512 ± 78 | 417 ± 8 | 32.4× |
| Real FFT, 4096 samples | 374 ± 5 | 145 ± 2 | 2.58× |
| SPD solve, 128 rows, two parallel corrections | 2435 ± 41 | 1376 ± 43 | 1.77× |

These are scheduling changes, not general language speedups. The RK4 timing
includes tracing. The real FFT reads real values directly on its first stage,
removing the explicit zero vector and stack. The new native scheduler uses at
most one scratch pair buffer and alternates destinations based on stage parity.
The SPD path keeps checked Cholesky separate, then encodes the initial triangular
solves and all requested corrections in one command buffer. It needs at most
three native scratch vectors, regardless of iteration count.

```python
import metalsci as ms

x = ms.ones(4096)
y = ms.integrate.rk4_autonomous(lambda state: -state, x, 0, 1, steps=8)
```

This opt-in solver accepts a pure time-independent symbolic function. It traces
four slopes once, preserves arithmetic order, then repeats the compiled step in
native batches of roughly 1024 nodes with a private state slot. The previous
output is copied into the state slot on GPU. No intermediate downloads. Use
`rk4(rhs, ...)` for a Python function of time and state, side effects, or
unsupported expressions. Neither routine provides adaptive step selection.

## Native storage

[Shape and Tensor](../../../include/metalsci/core/tensor.h) describe checked
contiguous views of shared float32 Metal storage. [StoragePool](../../../src/core/allocator.cpp)
returns aliasing shared pointers with a per-checkout lease. Last release returns
storage to the exact-size cache through a weak reference; an expired or closed
cache cannot receive late returns. Each context entry creates a new generation.
The limit bounds idle bytes only, not live data, GPU scratch or async jobs.
The Python facade retains context selection and preserves identity-based alias
checks. Each Python Tensor and signed-stride view now retains a native Tensor.
See [native planning](PLANS.md) for the updated metadata costs, workspace
recycling and split between Python tracing and native execution. See [e-means](../cluster/EMEANS.md) for the new CPU and GPU paths.

## Binding experiment

Same CPython 3.12.3 and Apple Clang 21, C++17 Release, four build jobs. Both
extensions expose the same checked Shape plus shared-owner view probe. No GPU
work. Median ns per call, seven sets of 200,000 calls, single thread. Build time
is a single clean target build, excluding configure, including nanobind's support
library. Binary sizes reflect these targets' defaults, not a matched strip study.

| Binding | Scalar | Released GIL | Size method | Shared view | Build | Module bytes |
|---|---:|---:|---:|---:|---:|---:|
| nanobind 3.1.0 | 43 | 48 | 17 | 66 | 1.41 s | 127696 |
| pybind11 3.1.0 | 65 | 72 | 37 | 165 | 1.60 s | 261472 |
| ctypes CDLL | — | 202 | — | — | — | — |

Both extension libraries provide ownership policies, C++ exception translation
and explicit GIL release. The probe uses a shared-owner metadata object, not an
actual allocation or data conversion. Neither benchmark establishes a general
ranking for complex types or multithreaded execution. Nanobind is the choice for
the opt-in object adapter. Real `reshape(8,-1)` on a 16×16 Tensor took 0.58 µs
with nanobind vs 1.22 µs portable; flat reshape 0.46 vs 0.62 µs. Cached 4 MiB
allocation/close was 1.36 vs 1.55 µs. These include Python wrapper work.

Keep coarse operations on the C ABI: ctypes releases the GIL during native
execution and keeps one platform wheel for Python 3.10–3.12. The optional module
links the same dylib; build for the active interpreter. No extension is silently
loaded from a different Python version. The default wheel does not bundle nanobind; [extension builds](WHEELS.md) are opt-in.

```sh
uv run --no-project --python .venv/bin/python --with nanobind==3.1.0 --with pybind11==3.1.0 python benchmarks/bindings/compare.py
uv pip install --python .venv nanobind==3.1.0
cmake -S . -B build -G Ninja -DMETALSCI_NANOBIND=ON \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
  -Dnanobind_DIR="$(.venv/bin/python -m nanobind --cmake_dir)"
cmake --build build
for mode in 0 1; do
  METALSCI_NANOBIND=$mode .venv/bin/python benchmarks/bindings/metadata.py
  METALSCI_NANOBIND=$mode .venv/bin/python -m pytest tests/python/core tests/python/cluster
done
.venv/bin/python benchmarks/core/bench_native.py
.venv/bin/python benchmarks/core/bench_emeans.py
ctest --test-dir build -R Native --output-on-failure
```

## Compiler policy

`ninja -C build -t commands` confirms `-O3 -DNDEBUG` for both C++ and Objective-C++
in Release. The wheel builder explicitly selects Release. Keep contraction off
for CPU reproducibility and EMA updates. Metal compiles separately at runtime
with safe math. Do not substitute `-Ofast` or `-ffast-math`.

A separate Release build with `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE=ON`
produced `-flto=thin`. Exploratory timings were mixed (CPU e-means 4.41 vs
4.13 ms, SPD 1.58 vs 1.56 ms, FFT 217 vs 256 µs). These were separate runs,
not matched alternating builds; the FFT timing also varied across normal builds.
There was no reliable general case for enabling ThinLTO by default.

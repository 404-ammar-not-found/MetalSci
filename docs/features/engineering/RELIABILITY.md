# Numerical and execution contracts

## Backend guarantees

Run `.venv/bin/python -m pytest tests/python/core/test_{audit,engineering}_contracts.py`.
The regression cases include optimized Python (`-O`), generated metadata checked against
independent expectations, and seeded Hypothesis examples for negative strides and replay.

- Tiny solves support dimensions 2–8 on CPU, GPU and auto. Each backend reports
  pivot health. For the SPD matrix defined by lower rows `[4]`,
  `[1,4]` and RHS `[1,1]`, even a NaN above the diagonal is ignored: expect `[.2,.2]`
  and `.9375`. A zero pivot or nonfinite active input yields zero health. Discard the
  solution of a flagged system. This ratio is not a condition number.
- DF64 binary inputs must have the same shape. Stencils take exactly three coefficients.
  A float32 high limb and rounded residual do not encode every double exactly or extend
  the float32 exponent range. Resident outputs must be disjoint from DF64 inputs.
- `compile_graph` rejects symbolic comparisons, truth tests, array conversion and captured
  matrix operands. Pass every resident operand explicitly, e.g. `lambda a, b: a @ b`.
  Python identity tests (`is`) are not interceptable graph operations. Arguments
  bind independently by position, even when examples share storage. `graph.explain()`
  reports nodes, parameter count, compiler scratch slots/bytes and submissions per replay;
  it does not count private MPS work. Single-use transpose and negation elimination run
  before slot assignment. Manual graph writes remain observable.
- MLP model and input dimensions, label ranges and training readiness are checked without
  `assert`. Checked C upload variants return status; void symbols provide wrappers for ABI
  compatibility. Callers of raw pointer interfaces still own host extent and lifetime.
- Negative Cholesky status means execution failure; positive status identifies a failed
  pivot. Production ignores `METALSCI_CHOL_PHASES`, `_NB` and `_STRIPS` overrides.
  The dispatcher, direct MPS product and MLP check completion, not just submission.

## Numerical limits

Compensated sums preserve a single signed infinity, propagate NaN and return NaN for
opposing infinities. An overflowing subtotal can still lose later cancellation. Ordinary
sums do not guarantee signed-zero bits, preservation of subnormals or permutation
invariance. For exact cross-order comparisons use the [reproducible path](../numerics/REPRODUCIBLE_REDUCTIONS.md)
under its own contract. Means retry with power-of-two scaling on nonfinite totals;
centered variance of the constant `[2e38,2e38]` is zero. Squared deviations can
still overflow. For grid `[-2e38,2e38]`, values `[0,1]`, query zero returns `.5` rather
than zero. Coordinates must be finite and strictly increasing.

`ms.sparse.cg(A,b,return_info=True)` returns `solution`, `iterations`, `converged`,
`status` (`converged` or `maxiter`) and `residual_norm` in original units. Exhaustion
raises by default. Breakdown raises in both modes. Extreme right-hand sides are scaled
on the GPU; identity solves recover `1e-25` and `1e20` rather than zero or failure.
The recurrence remains float32. Verify `b-A@x` independently: scaling does not fix an
ill-conditioned matrix, subnormal inputs, overflow in matrix products or residual drift.

## Native ownership and consumption

`ms.memory.stats()` reports live MetalSci-owned buffer count and bytes including caches,
peak bytes, and shared-workspace idle bytes and hits. It does not measure driver or
MPS-private memory. `reset_peak_stats()` starts at current bytes. `empty_cache()` only
releases idle shared scientific workspace, not user pools, live plans or pending jobs.

`MetalSci::Runtime` exposes [typed Tensor operations](../../../include/metalsci/ops/tensor_ops.h)
for full contiguous storage: add, matmul, axis sum, Cholesky and SPD correction solves.
These are blocking; no implicit CPU fallback. The [consumer](../../../tests/consumers/main.cpp)
works with either the source tree or an installed static library:

```bash
d=$(mktemp -d)
cmake -S tests/consumers -B "$d/embedded" -G Ninja -DMETALSCI_SOURCE="$PWD"
cmake --build "$d/embedded" && "$d/embedded/consumer"
cmake --install build --prefix "$d/install"
cmake -S tests/consumers -B "$d/installed" -G Ninja -DCMAKE_PREFIX_PATH="$d/install"
cmake --build "$d/installed" && "$d/installed/consumer"
```

## FFT and sparse measurements

Apple M4 Pro, 31 warmed calls per run. Ranges show two medians in µs, not
confidence intervals. Replay uses a preallocated output.

| Shape | Replay | Plan setup |
|---|---:|---:|
| 16×48×64, last two axes | 800–812 | 3–4 |
| 8×257, last axis | 289–290 | 214–216 |
| 4×1031, last axis | 466–469 | 245–247 |
| 64×1024, last axis | 254 | 3 |

Binary stages use 2/4/8/16-point register blocks. Axes with factors above 31 use
Bluestein: cached chirp and transformed convolution kernel, plus two reusable padded
complex work buffers sized to the largest padded batch. Padding is the next power of
two at least `2*n-1`; padded element counts must fit INT32_MAX. The result length is
unchanged. Plan construction performs GPU work on these axes. SciPy is faster
on these host workloads. The 1-D radix-2 APIs use a dedicated path.

CSR products with a multiple of four columns process four RHS entries together with
the same per-result FMA order. For 32,768 tridiagonal rows × 16 RHS, scalar medians
were 303 and 199 µs, packed 203 and 205 µs. No consistent speedup; this does not
establish a CPU/GPU crossover. See [uneven row scheduling](EXECUTION.md).

```bash
.venv/bin/python benchmarks/signal/bench_fft_plans.py --reps 31
.venv/bin/python -c 'from benchmarks.core.bench_scaling import science; import numpy as np; science(np.random.default_rng(19),31)'
.venv/bin/python -m pytest tests/python/signal/test_fftn.py tests/python/linalg/test_sparse.py
```

## Maintenance policy

The C ABI and installed shader resources are active interfaces. Legacy void uploads
are compatibility adapters. Keep independent numerical oracles and CPU controls for
validation. The unselected `matmul_tiled` kernel is an experimental reference, not
the production `matmul_blocked` path. Portable CI checks source contracts and typing; the local
`tools/quality/verify_numerics.sh` gate requires real Metal hardware. See also the
[wheel matrix](WHEELS.md). Do not run timing gates alongside GPU workloads.

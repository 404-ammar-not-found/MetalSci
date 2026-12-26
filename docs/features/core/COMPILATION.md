# Compiling resident expressions and operating on layouts

## From Python expressions to a replayable graph

```python
import metalsci as ms

x, weight, bias = ms.ones((128, 64)), ms.eye(64), ms.ones(64)
with ms.compile_graph(lambda a, b, c: ((a @ b) + c).mean(1), x, weight, bias) as g:
    y = g.execute()
    assert y.sum() == 256
    print(g.scratch_bytes)
```

`compile_graph(fn, *inputs)` calls a pure Python expression once with symbolic
shapes. It supports matrix `.T`, `abs`, `@`, `+`, `-`, `*`, `/`, unary minus, right scalar operands,
`sum(axis)` and `mean(axis)` with optional `keepdims`. Return one computed value.
All tensor operands must be arguments. Python side effects happen at trace time;
this is not a general Python compiler or an automatic differentiation system.
Data-dependent branching, arbitrary NumPy code, dynamic shapes and strided inputs
are not supported. Use [explicit graphs](GRAPHS.md) for other graph options.

The [optimiser](../engineering/CONFORMANCE.md) shares exact repeats and can
fuse single-use squares into reductions. Only reachable operations are lowered. The planner counts every consumer before
assigning destinations in dependency order. A scratch buffer becomes available
**after** the final consuming operation, never during it. Exact-size storage can
be reshaped on reuse. In the 5×5 branching test `p=x@y; a=p+2; b=a*a;
return ((b-1)+p).sum(1)`, five intermediate values occupy three buffers (300
instead of 500 bytes). `scratch_bytes` excludes inputs, final output and driver
scratch. Replay always writes the same final tensor: download a copy before
replay to retain earlier results. Closing the graph releases its references,
not separately retained outputs. Closing any live operand prevents replay.
See [standalone plans](../engineering/SCALING.md) for expression-only transpose
propagation, waitable submissions and per-call replacement inputs.

## Strides and manipulation

`v = x[::-1, ::2].T` is a metadata-only layout. `v * 2`, `ms.sqrt(v)`,
`ms.add(v, dense)`, `v.sum(axis)` and `v.mean(axis)` read signed strides in the
kernel. The native boundary checks the entire reachable address interval. The
two operands can use independent strides and broadcast shapes. Real scalars
work on either side. Outputs are dense. No intermediate gather is needed:
the regression test rejects both gathers and allocations when `out=` is supplied.
MPS products accept full dense and transposed layouts without copies. Other
matrix slices and dense-only consumers still need `v.contiguous()`.

`concatenate` joins an existing axis, `stack` inserts one, `pad` takes per-axis
constant padding pairs, and `take` gathers a nonempty sequence of host integer
indices on one axis (including repeats and negatives). These operations issue
GPU region copies, in batches of at most 1024. `split(x, sections, axis)` returns
equal, nonempty strided views. There is no boolean masking or general multi-axis
advanced indexing. Large index lists cost a dispatch per index.

## Parallel dense kernels

Pass `parallel=True` to `ms.linalg.norm`, `residual`, `solve_triangular` or
`solve_spd`. Triangular solves assign each pending row to a lane and exchange
the solved pivot via threadgroup memory. A row keeps the original FMA order.
Residuals use a 256-lane four-limb tree per row, while a scaled norm uses a
parallel maximum and compensated local sums. These reductions may differ in
low bits from serial execution. Existing defaults, the host refinement driver
and reproducible accumulator are unchanged. No automatic threshold is assumed.

M4 Pro, 1024×1024 matrix, one RHS, 15 alternating preallocated samples,
median ± MAD (µs), serial resident Metal versus parallel resident Metal:

| Operation | Serial | Parallel |
|---|---:|---:|
| Flattened norm | 205753.71 ± 1872.33 | 1987.96 ± 267.08 |
| Residual | 395.42 ± 4.46 | 153.75 ± 2.54 |
| Lower triangular solve | 38036.08 ± 156.79 | 814.46 ± 50.42 |

These controls measure improvement over the existing serial GPU kernels, **not**
Accelerate or another framework. A single workgroup per RHS limits occupancy.

## Signal and numerical functions

- `ms.fft.fft(x)` and `ms.fft.ifft(x)` accept a real power-of-two vector or
  `[n,2]` float32 real/imaginary pairs. Both return pairs. Radix-2 butterflies
  alternate two buffers in one submission after packing. The inverse divides
  by two per stage. Seeded real and complex tests up to 4096 samples require
  relative forward error below 1e-6 versus NumPy. No arbitrary sizes or batches.
- For arbitrary lengths and axes, use [mixed-radix plans](../engineering/SCALING.md).
- `ms.fft.convolve(a,b)` is **direct** full linear convolution for two real
  vectors. It costs O(nm), not FFT-based overlap-add.
- `ms.interp_grid(q,x,values)` uses a binary search per query. Supply finite,
  strictly increasing float32 knots (a precondition, not checked by downloading
  them); queries clamp at endpoints. `ms.integrate.trapezoid_grid(y,x)` integrates
  vector samples in supplied order, including negative intervals.
- [Native autonomous RK4](../engineering/NATIVE.md) traces a shape-preserving
  `rhs(y)` and executes repeated steps in bounded native command buffers.
- `ms.integrate.rk4(rhs, initial, t0, t1, steps=n)` returns the final state of a
  fixed-step RK4 integration. The Python callback takes scalar time and a resident
  state and must return a same-shaped Tensor without mutating its inputs. No
  adaptive error control, stiffness handling or graph capture. For `y'=-y` on
  `[0,1]`, the test requires at least a 50× error reduction from 2 to 8 steps.
- `ms.special.expit` avoids positive exponent overflow. `ms.special.erf` uses
  Abramowitz & Stegun 7.1.26; tests check absolute error ≤5e-7 on 2001 points
  in `[-10,10]`. Do not rely on relative accuracy near zero.

## Hardware history and reproduction

The local release gate runs `benchmarks/core/history.py` after verification.
It appends JSONL under `~/.metalsci/history.jsonl` (override with `--path`).
Records include version, Git description and native SHA-256, but those fields
are deliberately **not** matching keys across builds. Match GPU, core counts,
Mac model, OS, Python, NumPy, profile flag, protocol and repetitions. Never
compare different chips as if they were one time series. The existing strict
same-build benchmark remains separate.

The monitor compares each median against up to five previous matching records.
It warns only above both 15% and three times the largest of current MAD,
typical historical MAD and between-run MAD. `--fail` opts into a nonzero exit.
This is a rolling diagnostic, not a permanent release baseline. Confirm warnings
on an idle machine; concurrent runs, power and temperature still matter.

```sh
cmake --build build
.venv/bin/python -m pytest tests/python/core/test_compilation.py tests/python/linalg/test_parallel_dense.py tests/python/signal/test_spectral.py
.venv/bin/python benchmarks/linalg/bench_parallel.py
.venv/bin/python benchmarks/core/history.py
```

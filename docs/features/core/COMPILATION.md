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
and `sum(axis)`, `mean(axis)` and `std(axis)` with optional `keepdims`. The product
accepts two matrices or two equal-length batches of matrices. See
[cached functions](../engineering/RESIDENT_PIPELINES.md). Return one computed value.
All tensor operands must be arguments. Python side effects happen at trace time;
this is not a general Python compiler or an automatic differentiation system.
Each native plan has concrete dimensions. With `@ms.compile(dynamic=True)`,
Python traces once for fixed argument ranks. A new shape reuses that expression,
checks dimensions, and lowers a new native plan; LRU eviction drops a plan, not
the trace. Shape inspection in dynamic expressions, data-dependent branching,
arbitrary NumPy code and strided inputs are unsupported. Use [explicit graphs](GRAPHS.md) for other graph options.

The [optimiser](../engineering/CONFORMANCE.md) shares exact repeats and can
fuse single-use squares into reductions. Equal-shaped binary arithmetic can
include one right scalar operation. With `fusion='force'` a single-use binary
map can feed serial sum or mean directly, with or without that scalar. Neither
broadcasting nor arbitrary many-input expressions fuse into this kernel. Only reachable operations are lowered. The planner counts every consumer before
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

## Shape-independent arithmetic

```python
import metalsci as ms

@ms.compile_pointwise
def blend(x, y, weight, offset):
    return (x-y)*weight + offset

x = ms.ones(100, dtype=ms.float16)
y = ms.zeros(100, dtype=ms.float16)
result = blend(x, y, x, y)
```

The compiler records an ordered postfix program once per arity and dtype.
The same immutable C++ program runs different ranks and lengths by deriving
the launch extent from live storage. Each call allocates an independent
output. One dispatch accepts 1–8 inputs, 32 instructions including loads and
16 stack entries. It supports binary `+`, `-`, `*` and floating-point `/`, not
shape inspection or Python branching. Inputs have equal shapes unless
`broadcast=True` enables trailing-axis broadcasting (rank ≤16). With `dag=True`,
shared computed intermediates use save/load instructions rather than repeated
arithmetic. Without this option, reusing a computed value raises.
Larger DAGs or calls with more than eight inputs use a topological schedule.
The tracer groups single-use arithmetic into bounded expression programs.
Native C++ validates dependencies, assigns scratch slots by last use and
encodes all map stages in one command buffer. Stages materialise the full
broadcast extent. Typed workspace leases survive completion and are reusable
on subsequent calls. Both compilation APIs accept disjoint `out=` on replay.

On M4 Pro, a shared product, doubling, 42 additions and a subtraction over
1024×256 float32 elements took 739 ± 18 µs compiled versus 6704 ± 147 µs
eager (resident, warmed, bitwise identical; median ± MAD over 31 calls).
Run `python benchmarks/core/bench_execution.py --replay --reps 31`. This
submission-heavy expression is not representative of all graphs.

For float32 graphs, `@ms.compile(dynamic=True, fusion="measure")` traces once
at fixed ranks and can compose `.biquad(c)`, `.simpson(dx=h)` and `.variance(axis)`.
Use `dynamic="ranks"` for a bounded LRU of traces by argument ranks. Both
modes specialise native graphs by concrete shape. Under measured fusion,
on each shape miss a candidate with fewer nodes must match the unfused
example output bit for bit (two explicit downloads). Eleven alternating
completed runs per plan select fusion only if the median saving exceeds both
15% and three times the larger MAD. This checks the example, not every possible
input. Cache hits reuse the decision. The default does not time or download.

```python
@ms.compile_pointwise(dag=True, broadcast=True)
def scaled_energy(x, scale):
    y = x * scale
    return (y * y).sum(-1)

x = ms.ones((32, 64), dtype=ms.int32)
s = ms.full(64, 2, dtype=ms.int32)
energy = scaled_energy(x, s)  # 32 resident int32 values, each 256
```

The optional terminal single-axis sum reads a materialised map result. Single-program int32
maps and their sums share a native submission. Staged maps submit a separate
terminal reduction. Floating sums use the
ordinary resident reduction path and packed values widen before summation.

Homogeneous float32, float16, bfloat16, int32 and int64 programs compute in their storage type.
Half rounds at each instruction, unlike eager packed operations. Integer math
wraps modulo 2³² or 2⁶⁴. Embedded integer constants must fit int32. `promote_inputs=True` converts inputs to float32 on Metal
before running the expression; this also accepts bfloat16. Conversions cost
extra dispatches. Use `cache_clear()` when captured scalar constants change.

## Dimension-independent matrix and reduction plans

`ms.MatrixReductionPlan(3, operation="mean", axis=-1)` accepts two dense float32
batches of matrices. Call the same plan on different batch counts and matrix
sizes at fixed rank. Use rank 2 for ordinary products, omit `operation` for a
product alone, or pass `product=False` for a standalone `sum` or `mean` on ranks
1–16. A native topology binds fresh dimensions and encodes the nodes per call;
it does not cache a separate graph per shape. A product feeding a reduction
leases workspace until completion. Results own independent storage.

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
equal, nonempty strided views. Host sequences passed to `take` cost one copy
per index. A resident int32 index tensor instead uses one gather dispatch and
replaces the selected dimension with the index shape.

Dense float32, int32 and int64 support `x[[2, 0, -1]]` and `x[ids]` along axis zero.
`x[x > 0]` compacts a full-shape resident mask in row-major order. Blocks of
256 elements count matches, then a prefix scan assigns stable write positions.
Only the result count or index error flag is read on the host. Selections own
their output. Empty results raise `IndexError`. Tuple indexing such as `x[rows, ::-1, cols]` broadcasts
integer arrays, retaining NumPy's placement of adjacent or separated indices.
Negative coordinates are checked independently before linearisation. The GPU
normalises each index array, then combines broadcast offsets and gathers from a
flat view. Slice ranges are uploaded as int32 vectors. Mixed selection requires
fewer than 2³¹ source elements. Use `ms.masked_select(x, mask, axis=i)` to compact
consecutive axes matching the mask shape, preserving surrounding dimensions.
No matches produce a zero-byte layout through this function.

For float32, int32 and int64, `x[key] = value` accepts a scalar or values
broadcastable to the selection shape. A standalone mask selects leading axes. The implementation
allocates a resident int32 offset grid the size of the destination, validates
indices before mutation and snapshots aliased sources. The last repeated index wins.
For at least 1024 updates touching a destination no larger than 16 times the
update count, atomic integer maxima elect one writer per destination before
any store. Smaller or sparser updates use ordered serial writes.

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

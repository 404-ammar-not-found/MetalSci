# Execution contracts and release gates

Design and acceptance criteria: follow [PyTorch FX](https://docs.pytorch.org/docs/stable/fx.html)
placeholder identity rather than inferring arguments from example pointers. Keep the
[Metal compute pipeline](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate)
execution width separate from arithmetic order. As in [NumPy integer arithmetic](https://numpy.org/doc/stable/reference/arrays.scalars.html), specify storage and overflow explicitly.

- Bind by argument position after optimisation. Test repeated inputs, swapping, destination aliases and asynchronous lifetime. Keep explicit graph writes ordered.
- Reject unrepresentable extents and invalid launch descriptors before encoding. Raw pointers still require valid ownership and host capacity.
- Compare each registered operation with a generated independent reference. Require bitwise CSR parity across schedules, and deterministic, collision-free permutations for non-power-of-two lengths. No default random stream changes.
- Keep machine histories separate; synthetic fixtures are not physical measurements. Require the full three-run local gate before reporting release verification.

## Parameter positions and native submission

```python
import metalsci as ms

x = ms.ones(4)
with ms.compile_graph(lambda a, b: a - b, x, x) as plan:
    assert plan.execute(x, ms.full(4, 2)).sum() == -4
    assert plan.execute().sum() == 0
```

Both operands initially point to the same allocation. Each node carries two
parameter indices independent of buffer identity. A negative sentinel (-1) marks
internal or absent operands. Rewrites propagate parameter indices alongside
operands, including through transpose flags. The pointer-binding ABI is
available, but Python uses `metal_plan_parameters` and `metal_plan_apply`.
Replay checks input shapes and rejects written buffers as replacements. Plans
remain fixed shape, own their original bindings and reuse their output and scratch.
Default replay requires live example tensors. Explicit replacements work even after
closing the examples. Wait for an event before starting another replay.

Pointwise batches, ordinary graph descriptors, frozen plans and asynchronous
submissions use `graph::Plan`; synchronous replay waits on the same event path.
Recurrences, tiled grouped reductions and domain-specific encoders still have
specialised schedules. Metal dispatch checks pipeline availability, buffers,
inline constant lengths and threadgroup sizes. Reproducible matrix operations and
batched limb solves check index products before allocation. A raw C pointer has no
length or lifetime metadata: the caller must provide valid arrays and live handles.

## Explicit int32 execution

```python
x = ms.tensor([16777217, -2], dtype=ms.int32)
y = ms.full(2, 3, dtype=ms.int32)
out = ms.empty(2, dtype=ms.int32)
ms.add(x, y, out=out)
assert out.numpy().tolist() == [16777220, 1]
```

`tensor`, `empty`, `zeros`, `ones` and `full` select `IntTensor` for native
int32; no conversion through float32 occurs. Upload rejects non-integer data and
out-of-range values. Contiguous add/subtract/multiply, signed min/max
(`fmin`, `fmax`), negation and absolute value execute on Metal. Arithmetic wraps
modulo 2³², including `abs(INT32_MIN)`. Binary operations also accept an in-range
integer scalar or broadcast differing shapes over trailing axes up to rank 16.
Integer and float32 indexing accept integers, negative steps, one ellipsis
and `None` for new axes. Views retain storage; empty layouts are unsupported.
An integer view gathers on `.contiguous()`, download or reduction. Integer
`.sum(axis=None, keepdims=False)` wraps modulo 2³² and returns resident int32,
including a one-element result for a full reduction. No implicit integer/float
mixing, integer division, general graph tracing or integer linear algebra.
See [shape-independent arithmetic](../core/COMPILATION.md#shape-independent-arithmetic)
for compiled modular expressions.

## Packed storage

Use `ms.tensor(data, dtype=ms.float16)` or `ms.bfloat16`, also accepted by
`ones`, `zeros`, `empty` and `full`. These explicit storage tags are distinct from NumPy
dtype requests. `ms.astype(x, ms.bfloat16)` packs on Metal, rounding float32
to nearest even with NaN preservation. Half uses Metal's half conversion.
A packed tensor owns two bytes per element but widening needs a separate
float32 allocation. Basic binary arithmetic, packed-left matrix products and
axis sums widen before computation; `.numpy()` returns float32. This is not
native half accumulation or a throughput guarantee. Use `a, b = ms.promote(a, b)`
for explicit mixed conversion to resident float32, including int32 values
which can round beyond 2²⁴. Regular graph inputs require dense float32.
The separate pointwise compiler uses Metal half or bfloat arithmetic for
homogeneous packed inputs. Its bfloat kernel compiles on demand; a device or
compiler lacking bfloat support raises an execution error, not a CPU fallback.

## Bounded scheduling

`run_chunks` in the native dispatcher encodes ordered ranges and waits for
completion before consulting shared state. Recurrent graphs budget 1024
logical dispatches per chunk, sparse CG checks convergence every 32 iterations,
and resident e-means batches up to 256 updates without changing sample order.
The same blocking batch primitive brackets FFT stages, corrected SPD solves,
mask counts and grouped reductions. Temporary storage spans the completion wait.
`Dispatcher::status_1d` appends a zeroed status word to factorisation, gather,
index validation and assignment dispatches. It waits before returning the word;
callers distinguish bad coordinates from numerical failures.

## Skewed CSR and parallel permutations

`A.matmul(x, schedule='stored')` processes rows in stored order. For matrices whose
longest row exceeds eight times the mean, construction also caches a stable row
permutation by log₂ length (four additional bytes per row). `schedule='length'`
uses this permutation when available. `schedule='auto'` queries the compiled Metal
pipeline's SIMD width W, and only uses reordered execution for at least W² rows
and 4 or 16 RHS columns below W. Both choices preserve each dot product's stored FMA
sequence, including duplicates. This heuristic is opt-in, not a tuned crossover.
It groups comparable rows but does not split an individual long dot product.

`ms.emeans(..., device='resident', gpu_shuffle='parallel')` launches one thread
per row. Each applies a seeded permutation on a power-of-two domain until the
result falls inside the requested interval. Addition, odd multiplication and
right-shift XOR are invertible on that domain. Restricting each cycle to valid
indices preserves bijectivity, without atomics, sorting or a host permutation.
Iteration count can vary. This deterministic stream is **not** uniform over all
permutations. `True` keeps serial Fisher–Yates; `False` keeps NumPy. Different
streams can change model quality, so compare inertia as well as latency.

### Measurements and rejected choices

Two 31-sample runs on M4 Pro, rotating completed calls with preallocated outputs.
32,768 rows, 512 columns, 0–4 entries per row except 512 every 32nd row. Each
sample below is the range of the two medians (µs), not a confidence interval.

| RHS width | Stored | Length grouped |
|---:|---:|---:|
| 1 | 321–483 | 536–1290 |
| 4 | 344–408 | 325–384 |
| 16 | 302–363 | 291–336 |
| 32 | 279–319 | 304–341 |

Automatic grouping excludes single-column products because they can be slower.
For 4 and 16 columns the gains are small relative to run-to-run variation. Stored
order is the default. Length grouping can reduce divergence
but also concentrate long work in too few threadgroups.

For 16,384×16 samples, 16 centers, 3 epochs and 2,048-row batches, complete resident
e-means fits took 6.48–6.52 ms with NumPy permutations, 14.47–14.59 ms with serial
GPU Fisher–Yates and 6.21–6.30 ms with the parallel stream. Seed 3 training MSEs
were 12.5222, 12.5301 and 12.5141 respectively. This compares entire fits under
different streams, not isolated shuffle throughput or equal-quality stopping times.

## Fleet histories and verification

```sh
# Run on each real machine, using its own stable label and output file.
.venv/bin/python benchmarks/core/history.py --machine lab-a --path lab-a.jsonl
# Offline, read-only aggregation. No Metal, Python package install or GPU needed.
python3 benchmarks/core/fleet.py lab-a.jsonl lab-b.jsonl
# Add another read-only history; only exact environment matches count.
.venv/bin/python benchmarks/core/history.py --machine lab-a --path new.jsonl --baseline lab-a.jsonl --fail
```

The reader orders UTC records, deduplicates identical observations and reports
accepted/rejected counts plus per-workload medians of the last five accepted runs
per environment. Machine labels distinguish otherwise identical hardware. Don't
use hostnames or identifiers you want kept private in shared records. A synthetic
two-device test verifies segregation but cannot establish hardware speedups.

```sh
.venv/bin/python -m pytest tests/python/core/test_execution_contracts.py tests/python/core/test_operators.py tests/python/core/test_fleet.py tests/python/cluster/test_device_order.py
.venv/bin/python benchmarks/core/bench_execution.py --reps 31
bash tools/quality/verify_numerics.sh
```

The release gate writes its refinement plot and history to the temporary build
by default. Set `METALSCI_GATE_IMAGES` (directory) and `METALSCI_GATE_HISTORY`
(JSONL file) to retain them. This keeps the checkout and accepted personal
baseline untouched. It builds a fresh portable library, tests its installed C++
consumer, runs correctness three times, then isolated timing gates and benchmarks.

The release gate now passes `--fail`. Use a persistent history to compare runs:

~~~sh
METALSCI_MACHINE=lab-a METALSCI_GATE_HISTORY="$HOME/.metalsci/lab-a.jsonl" \
  METALSCI_GATE_SUMMARY=/tmp/metalsci.md bash tools/quality/verify_numerics.sh
~~~

The Markdown summary appends one row per workload. A new environment seeds a
baseline; it is **not** evidence of unchanged speed. For each workload compare
the current median with the median of its measurements in the last five accepted
matching runs. A slowdown must exceed both 15% and three times the largest of
current MAD, median prior MAD and MAD of prior medians. Equality passes. Missing
workloads fail even if every remaining workload is fast. New workloads are marked
as new. Rejected runs remain in the log but never train the baseline.

If a workload was intentionally removed or fundamentally changed, version the
benchmark protocol before collecting a new baseline. For unexpected alerts,
check system load and rerun on the same idle machine before attributing a slowdown
to a code change. Do not delete rejected records or silently loosen tolerances.

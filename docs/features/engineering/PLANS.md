# Native layouts, execution plans and grouped reductions

The [C++ Tensor](../../../include/metalsci/core/tensor.h) owns an allocation and
checked per-view metadata. Both binding paths now construct it for Tensor and
StridedView. Python normalizes slice syntax and caches the native shape as an
immutable tuple; closing a wrapper drops its native lease. Dimensions, offset and
signed element strides must describe addresses inside the original allocation.
A sliced view is not a dense input: use `contiguous()` when required.

[Native planning](../../../src/capi/core/planning.cpp) aligns binary operands on
the right and inserts zero strides for missing or singleton axes. Dense equal
shapes, scalar arguments and unary operations retain specialized kernels. This
is not general dtype promotion or arbitrary strided output support. Graph and
array opcode spaces remain distinct. Run `python tools/quality/generate_ops.py`
after editing [the resident schema](../../../schema/operators.csv); `--check`
compares both generated tables. Kernel code and public wrappers remain handwritten.

## Plans and workspaces

Tracing, CSE, fusion policy and logical node recording remain Python. C++ assigns
slots using exact element counts and last-consumer counts including duplicate
operands. Allocate before releasing the operands; the final destination always
gets its own slot. Freezing replaces transient Python descriptors with an owning
[native plan](SCALING.md) with typed shared storage references. Python keeps the explicit closed-Tensor check and per-plan
execution lock. Each replay still encodes a fresh Metal command buffer.

```python
import metalsci as ms

x = ms.ones((4, 3, 8))
with ms.Graph() as g:
    v = g.variance(x, -1, out=ms.empty((4, 3)))
    area = g.trapezoid(v, dx=.5, out=ms.empty(4))
    y = g.interp(area, ms.tensor([1., 2.]), out=ms.empty(4))
    assert g.execute() is y
    assert g.execute().sum() == 4
```

Variance performs a compensated mean followed by a centered compensated sum of
squares, and divides by width minus ddof. Uniform trapezoids add adjacent half
samples before compensated accumulation, then multiply by dx. `interp_grid`
packs a grid and evaluates it in one command buffer; `Graph.interp` is for
uniform fractional indices. The serial axis kernels trade parallelism along a
single very long axis for a fixed accumulation order. No adaptive selection.

The internal synchronous workspace pool is independent of `MemoryPool` and
retains at most 64 MiB **idle** across FFTs, SPD corrections and resident EMA.
Leases must survive the GPU wait, not merely the encoding callback. This does
not cap live allocations, asynchronous jobs or all driver-managed memory.

## Indexed GPU operations

`argmin` and `argmax` return resident float32 indices; first ties and first NaN
win. `histogram(ids, bins, weights=...)` counts or weights integer labels, not
continuous bins. `segment_sum(rows, ids, segments)` and
`scatter_add(ids, rows, size)` group along the first axis; both overwrite `out=`
from a zero base. Invalid labels (negative, fractional, nonfinite, too large)
are ignored. Empty groups are zero. Float32 index axes, group counts and
unweighted histogram lengths are limited to 2²⁴. One writer per destination
scans input rows in order with compensation, avoiding unordered atomic adds.
Default cost is proportional to rows × groups × row width; target small group counts.
For larger workloads, [tiled=True](SCALING.md) preserves within-group order without
scanning nonmembers for every feature.

## Measurements and reproducibility

M4 Pro, 31 alternating warmed resident calls, median ± MAD in µs. Each pair was
checked for bitwise agreement before timing. The baseline uses the previous
multi-operation composition on this build, not another scientific library.

| 64 × 64, last axis | Composed | Native |
|---|---:|---:|
| Centered variance | 461.25 ± 25.50 | 123.50 ± 5.63 |
| Uniform trapezoid | 806.71 ± 23.63 | 118.46 ± 6.62 |

Metadata has a cost. In the initial migration benchmark, portable inferred
reshape increased from the earlier 1.22 to 2.03 µs and cached allocation from
1.55 to 3.07 µs. These are historical comparisons, not paired builds. Nanobind
measured 0.55 and 1.39 µs respectively. A same-shape view now shares the
immutable native object instead of rebuilding it. Don't infer an end-to-end
speedup from binding latency.

A matched compiler experiment trained Clang instrumentation on 3,072 rows and
measured 4,096 rows, 32 features and 32 clusters, 24 fixed-order CPU e-means
epochs per process, all six execution orders twice. Output centers and labels
matched. Median ± MAD µs per epoch: `-O3` 1005.59 ± 35.64, ThinLTO 1005.46 ±
34.57, profile-guided 1008.66 ± 23.49. Clang reported width-two vectorization
for EMA updates. No reliable advantage; leave the release flags unchanged. This
isolates a native CPU loop, not Metal, shuffling or an entire wheel.

```sh
.venv/bin/python benchmarks/core/compiler.py 2> /tmp/metalsci-vectorization.log
.venv/bin/python benchmarks/core/bench_native.py
.venv/bin/python benchmarks/core/bench_emeans.py
for mode in 0 1; do
  METALSCI_NANOBIND=$mode .venv/bin/python benchmarks/bindings/metadata.py
done
.venv/bin/python -m pytest tests/python/core/test_native_plans.py tests/python/cluster
ctest --test-dir build -R Native --output-on-failure
```

See [native builds](NATIVE.md), [extension packaging](WHEELS.md) and
[resident clustering](../cluster/EMEANS.md).

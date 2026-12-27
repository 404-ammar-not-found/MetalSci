# Resident contracts, compiler controls and scientific benchmarks

## One definition per shared operation

[Resident specifications](../../../python/metalsci/_core/specs.py) describe the
10 pointwise operations, MPS matrix and equal-batch products, axis sum, mean, squared sum,
variance, standard deviation, uniform trapezoids, causal FIR and fractional-index interpolation. See the
[shared schema](../../../schema/operators.csv) for additional single-node and
dedicated contracts.
The eager frontend, recorder, pointwise plans and expression compiler share
shape or lowering rules. Native code still validates actual capacities and
bounds. Graph IDs are scoped to the graph ABI, not the layout or spectral ABI.
Mean shares the sum opcode with a flag. `graph_spec` is `None` for operations
outside the publicly recordable subset. See the [generated table](../../API.md) for the registered
paths. A graph backend is not a statement about host routing or the tiled kernel.

```python
import metalsci as ms

x = ms.ones((1024, 1024), dtype=ms.float32)
assert ms.result_type(x, 0.25) == ms.float32
assert ms.operators.lookup('mean').precision.accumulation == 'compensated-f32'
with ms.compile_graph(lambda a: ((a+1)*(a+1)).sum(1), x) as plan:
    assert plan.node_count == 2
    assert plan.scratch_bytes == x.size * 4
    assert plan.execute().sum() == 4194304
```

Resident factories default to float32 storage. Explicit int32 selects a separate
[integer execution path](EXECUTION.md) without implicit promotion. By default, `tensor` explicitly converts
real host data, including booleans. Python and NumPy real scalar operands round
to the float32 ABI; they never promote the resident tensor. `result_type`
describes that policy, not NumPy's host promotion rules. No float64 GPU type,
complex scalar promotion, automatic host fallback or general autocast is implied.
The host refinement and specialised multi-limb paths keep their own contracts.

## Optimisation boundaries

`compile_graph` interns exact ordered expressions using operand identity and
float32 constant bits. In particular `+0` and `-0` are not interchangeable.
It never reorders addition, contracts multiply-add pairs, or silently changes
serial reduction order. A single-consumer `x*x` can feed the existing square
sum/mean kernel directly. A chain of up to 16 scalar-right arithmetic operations
can run in a single kernel with the original order and float32 constants.
The default heuristic requires at least 1 MiB of
avoided write/read traffic and 256 output elements. It is not an autotuner.
`fusion='force'` ignores the size rule but still requires a single use;
`fusion='off'` preserves common-subexpression elimination (CSE) only.
`optimize=False` disables both optimisations. All paths retain last-use planning.

M4 Pro, `((a+1)*(a+1)).sum(1)` with resident inputs and 11 alternating warmed
samples; median ± MAD in µs. The benchmark checks output bytes after timing.

| Shape | Unoptimised | CSE | Auto | Forced fusion |
|---|---:|---:|---:|---:|
| 8×131072 | 11356.79 ± 322.25 | 11104.25 ± 141.92 | 11646.29 ± 145.08 | 11138.00 ± 327.71 |
| 1024×1024 | 485.67 ± 20.17 | 435.42 ± 6.38 | 391.04 ± 10.92 | 412.38 ± 8.08 |

Auto and CSE produce the same graph for eight rows; auto and forced produce the
same graph for 1024. The variation illustrates why the few-row results are not
evidence of a fusion win. The 1024 case goes from four nodes to two.

## Layouts and transfer boundaries

Arithmetic accepts dense/strided pairs in either order and two strided views.
Each operand has a separately bounds-checked offset and strides, with zero
strides for broadcast dimensions. For example `x[::-1, :1] - x[:1, ::-1]`
produces a dense matrix without gathering either input. `x.view().T @ x` uses
MPS transpose flags. Only full-storage dense or transposed matrix layouts are
accepted, not arbitrary matrix slices. Requesting `metal` for matrix views fails
rather than switching backends. These are eager paths, not symbolic graph inputs.

- `ms.stats.mean`, `variance` and `covariance` are aliases of the flat functions.
  `ms.interpolate.interp` and `interp_grid` use the same implementations as their
  flat names. `ms.linalg`, `ms.fft`, `ms.integrate` and `ms.special` remain separate.
- `ms.interop.from_numpy` and `to_numpy` copy. `from_jax`, `to_jax`, `from_mlx`
  and `to_mlx` stage through host memory. They may synchronize, evaluate lazy
  inputs and round values. There is no gradient, shared-storage or JIT guarantee.
  Tracers are rejected; use the JAX FFI inside JIT. Optional imports are local.
- `ms.interop.scipy_call(scipy.linalg.norm, x)` explicitly downloads direct
  tensor arguments and leaves results on the host. Containers are not traversed.
  Ordinary Tensor operations do not invoke these adapters.

## Conformance and end-to-end latency

`ms.testing.assert_ulp` compares finite float32 representable steps, identifying
signed zeros; use `assert_same_bits` to distinguish zeros and NaN payloads.
`backward_error(A,x,b)` computes the normwise infinity-norm ratio in host
float64. Tests compare serial and parallel SPD solutions against independent
float64 references at condition numbers 1, 100 and 10000, check perturbed
solutions, and exercise overflow, underflow, nonfinite and backend controls.

The same M4 Pro run measured **host-to-host** latency including uploads, output
copies and Python orchestration. Generation and quality checks are not timed.

| Workload | Median ± MAD (µs) | Independent check |
|---|---:|---|
| 4096 decays, 8 RK4 steps | 13506.38 ± 226.42 | analytic exponential |
| 512 noisy exponential fits, 64 samples | 275.50 ± 18.50 | seeded parameters and convergence |
| Windowed 4096-point periodogram | 665.96 ± 40.50 | NumPy FFT power |
| 1024×32 ridge regression | 1988.83 ± 72.17 | float64 normal equations |

```sh
cmake --build build
.venv/bin/python -m pytest tests/python/core/test_consolidation.py tests/python/numerics/test_conformance.py
.venv/bin/python benchmarks/core/bench_science.py --reps 11
.venv/bin/python benchmarks/core/history.py
```

History records the four science workloads alongside resident controls under
`resident-science-v4`. It also checks autonomous RK4, SPD corrections, FFT plans,
CSR products, tiled segments, queued graphs and resident clustering. Match the active
binding and available local compiler flags; set `METALSCI_BUILD_LABEL` for an installed
wheel without a CMake cache. Regressions remain observations, not future baselines.
See [fleet history](EXECUTION.md) for read-only multi-machine aggregation, additional
baseline files and distinguishing machines with identical specifications. Timings
are local observations, not release thresholds.

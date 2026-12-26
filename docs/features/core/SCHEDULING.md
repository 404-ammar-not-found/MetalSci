# Scheduled arithmetic and resident reductions

Three eager arithmetic calls mean three command buffers and three waits. A
`PointwisePlan` reduces both counts to one for the chain. It is explicit: no
tracing, kernel fusion, reassociation or change to eager evaluation.

```python
import metalsci as ms

x = ms.tensor([[1, 2, 3], [4, 5, 6]])
centered = x - x.mean(axis=-1, keepdims=True)
out = ms.empty(x.shape)
with ms.PointwisePlan(x.shape, ('mul', centered), ('add', 1), 'sqrt') as plan:
    plan.execute(centered, out=out)
    ms.testing.assert_same_bits(out, ms.sqrt(centered * centered + 1))
```

## Replaying safely

- A plan accepts 1–1024 steps. Unary names are `neg`, `abs`, `exp`, `sqrt`.
  Binary steps are `(name, rhs)` for `add`, `sub`, `mul`, `div`, `fmin`, `fmax`.
  The accumulator is always on the left. Right operands are scalar constants or
  live, same-shaped tensors; writes between calls are visible. Closed inputs fail.
- With `out=` the chain needs no new tensor storage on replay. Multi-step plans
  alternate between that destination and **one** private, full-size buffer;
  `scratch_bytes` reports its cost. Single-step plans use none. `close()` releases
  scratch and references, not caller tensors. This is not a global memory pool.
- Inputs cannot alias the destination, even via reshape. One plan serializes its
  calls. Do not concurrently mutate shared operands. A serial compute encoder
  orders dependencies; encoding failures discard the unsubmitted batch. On a GPU
  failure discard the output. No asynchronous lifetime extension is promised.

## Eager shape operations

Binary tensor arithmetic aligns trailing axes. A missing or singleton dimension
uses a zero input stride, not a materialized copy. Differing shapes support up to
16 dimensions and a uint32 result count. Equal shapes and scalar constants retain
their specialized kernels. Matrix multiplication and plans do not broadcast.

`x.sum(axis)` / `ms.sum_axis(x, axis)` and `x.mean(axis)` / `ms.mean(x, axis)`
return resident tensors. Negative axes, `keepdims=True` and distinct `out=` work.
Reducing a vector produces shape `(1,)`. By default one thread per output traverses the
axis in order using compensated float32 addition. This favors many outputs, not
a single long vector. [Parallel reductions](GRAPHS.md) opt into a different addition order. Mean divides after summation, so overflow is possible.
Compensation is not permutation invariance. Use `x.sum(mode='reproducible')`
for a reproducible whole-buffer scalar. No axis-wise reproducible mode is implied.

## Measurements

Apple M4 Pro, resident float32 `(a+b)*c-d`, alternating 31 samples, median ± MAD
in microseconds. Both arms reuse storage and wait for completion. The benchmark
checks bitwise equality; times exclude construction, upload and final comparison.

| Square side | Three eager calls | Scheduled | Ratio |
|---:|---:|---:|---:|
| 64 | 427.88 ± 82.58 | 145.12 ± 16.92 | 2.95× |
| 512 | 502.29 ± 49.21 | 226.54 ± 15.38 | 2.22× |
| 1024 | 652.46 ± 63.54 | 386.29 ± 38.25 | 1.69× |

These are local latency samples, not throughput guarantees. Reproduce with:

```sh
cmake --build build
.venv/bin/python benchmarks/core/bench_schedule.py
.venv/bin/python -m pytest tests/python/core/test_resident_workflows.py
```

`ms.testing` downloads tensors deliberately. `assert_same_bits` compares dtype,
shape and bytes (including negative zero), `assert_close` requires explicit
`rtol` and `atol`, and `relative_error` compares max norms in float64. None
broadcast inputs. These helpers compare results; use independent references for
accuracy, not another invocation of the implementation under test.

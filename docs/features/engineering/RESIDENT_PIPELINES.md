# Resident scientific pipelines

```python
import metalsci as ms

@ms.compile(maxsize=2)
def project(x, weights):
    z = x @ weights
    return (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-6)

x = ms.randn(32, 128, 128, seed=7)
w = ms.randn(32, 128, 256, seed=8)
y = project(x, w)
positive = ms.where(y > 0, y, 0)
print(positive.shape, project.cache_info())
project.cache_clear()
```

`randn` uses a local NumPy generator and uploads float32 samples once. Products,
normalisation, comparison and selection stay on the GPU. Call `.numpy()` to
copy results to the host. Masks are eager operations outside the compiled region.

## Shapes and numerical contracts

- Like [PyTorch bmm](https://docs.pytorch.org/docs/stable/generated/torch.bmm.html),
  `ms.bmm(a, b)` multiplies `[B,M,K]` by `[B,K,N]` without batch broadcasting.
  Dense rank-three `@` uses the same [MPS matrix operation](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)
  with contiguous matrix strides. Native C++ callers can use `metalsci::bmm`
  and `metalsci::stddev` from `metalsci/ops/tensor_ops.h`.
- `ms.std(x, axis, ddof=0, keepdims=False, parallel=False, out=None)` computes
  centred variance with the square root in the same kernel. Choose `0 <= ddof < width`.
  Serial execution uses compensated sums in stored order. `parallel=True` on
  `std` or `variance` assigns one hardware SIMD group per output, combining
  compensated lane totals with a SIMD sum. Results can differ in low bits.
  Squared deviations can overflow or underflow before the square root. Metal
  sqrt is not guaranteed correctly rounded: on the M4 Pro, sqrt(12.25) gave
  3.5000002 in both the fused and standalone kernels.
- `<`, `<=`, `>` and `>=` compare dense float32 tensors with a same-shaped
  tensor or scalar. For numerical equality use `ms.compare(x, y, '==')` or
  `'!='`; Python `Tensor` equality remains object identity. `BoolTensor` stores
  one byte per element. `where` selects same-shaped float32 tensors or scalars,
  not a weighted sum: an unselected NaN does not contaminate the result.
  Explicit `out=` must be disjoint. Masks cannot be used as Python truth values.
- [Trailing-axis broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
  for int32 uses the same native extent and stride checks as float32. See
  [integer arithmetic](EXECUTION.md#explicit-int32-execution) for overflow rules.

## Replay and ownership

`ms.compile` caches up to four [graphs](../core/COMPILATION.md) per function by
ordered input shapes. Only positional float32 Tensor arguments are supported.
Pass all tensor inputs explicitly. Captured scalar constants are fixed at trace
time; call `cache_clear()` if they change. Each entry retains example buffers,
scratch and output until eviction or clearing. `cache_info()` reports hits,
misses and size. Calls on one wrapper are serialised through the final GPU copy,
so returning a result never exposes a later replay's writes. For low latency,
`ms.compile_graph` reuses output storage instead of copying. A single-use chain
of 2–16 scalar-right `+`, `-`, `*` or `/` operations can run as one dispatch;
longer chains split at the instruction limit. The [fusion controls](CONFORMANCE.md#optimisation-boundaries)
apply without changing operation order.

## Completed-call measurements

Apple M4 Pro, 31 interleaved samples, median ± MAD in µs, float32 projection
and row normalisation as above. NumPy float64 is the independent reference;
maximum absolute GPU error was 2.70e-6 or less. Graph construction took 424 µs
in one observation, excluding replay. The serial graph has six logical nodes,
8,421,376 scratch bytes and one submission.

| Execution and data boundary | µs |
|---|---:|
| NumPy float32, host | 1218 ± 32 |
| MetalSci serial graph, uploads and download included | 1130 ± 107 |
| MetalSci eager, resident | 1823 ± 130 |
| Cached function, resident with independent output | 883 ± 84 |
| Graph replay, resident with reused output | 551 ± 49 |
| Graph replay, SIMD standard deviation, reused output | 495 ± 61 |

The host timings overlap in their variation; resident replay is not a host-to-host
speedup. On the same input, four scalar operations took 155 ± 6 µs fused and
197 ± 5 µs separately, with identical output bits. For standalone `std` on
1024×1024, serial and SIMD medians were 523 and 161 µs. These results are
shape- and device-specific. Calibration reports both modes without changing
dispatch defaults. Add `--save profile.json` to persist a local profile:

```python
import metalsci as ms

policy = ms.scheduling.Schedule.load("profile.json")
y = policy.apply("std", ms.randn(1024, 1024, seed=1))
```

Profiles cover last-axis mean, variance and standard deviation on one exact
matrix shape. The CLI and `ms.scheduling.calibrate(..., extended=True)` also
measure sum and squared sum. Use `ms.scheduling.ScheduleSet(directory)` to
route across JSON profiles: foreign environments are ignored, duplicate local
shapes rejected and unmatched shapes stay serial. Loading checks the device, hardware
model, OS kernel, Python, binding and native library hash. With at least nine
samples, parallel execution requires a median saving above both 15% and three
times the larger MAD. The parallel mean uses a threadgroup tree, not the SIMD
moments kernel. Recalibrate on each machine; matching hardware is not evidence
of matching thermal conditions.

The CLI also measures the whole-matrix Frobenius norm. To include a lower
triangular solve with 256 rows and 16 right-hand sides:

```python
policy, report = ms.scheduling.calibrate(256, 16, reps=31, dense=True, triangular=True)
b = ms.randn(256, 16, seed=7)
x = policy.triangular(ms.eye(256), b)
norm = policy.apply("norm", b)
```

On an M4 Pro the norm took 1261 ± 73 µs serial and 149 ± 13 µs parallel,
and the triangular solve took 2617 ± 149 and 243 ± 19 µs respectively
(median ± MAD). These are completed resident calls with reusable outputs.
For blocked LU, `policy, report = ms.scheduling.calibrate(16, 64, reps=31, lu=True)`
keys the profile by batch count and matrix order. `policy.lu(a)` uses 8-column
panels only if factors and permutations agree bitwise with 16-column panels,
reconstruction passes, and the paired timing rule selects them. M4 Pro
medians for 16 matrices of order 64 were 1362 ± 14 versus 1901 ± 11 µs
(8 versus 16 columns; median ± MAD). At batch 256 and order 32 the choice
varied between runs. Profiles are not portable speed guarantees. Reproduce
with `python benchmarks/core/bench_execution.py --replay --reps 31`.

For grouped sums, `policy, report = ms.scheduling.calibrate(16384, 16, reps=31, grouped=True)`
compares stable serial and tiled grouping with 256 seeded random labels.
On M4 Pro the completed calls measured 2536 ± 444 and 375 ± 51 µs (median ± MAD),
with identical bits and maximum absolute error 9.52e-7 against float64.
`policy.segment_sum(x, ids, 256)` uses the selected schedule for this exact
shape. Other group counts use serial execution. Label skew can change timings.

Triangular calibration uses a seeded near-identity lower triangle, checks
against float64 and is limited to order 2048. The routing key uses the
matrix order and RHS count; it does not characterise conditioning.

```sh
python benchmarks/core/bench_pipelines.py --reps 31
python -m metalsci info
python -m metalsci calibrate --rows 1024 --width 1024 --reps 31
python -m pytest tests/python/core/test_pipelines.py
```

## Filtering, correlation and integration

`ms.signal.fir(x, taps)` or `x.fir(taps)` computes a causal last-axis FIR with
zero initial state. Each row starts independently. The method also traces.
`python benchmarks/core/bench_applications.py --reps 31` compares completed
float32 calls against float64 references on 1024 rows of 1024 samples.
Apple M4 Pro, median ± MAD in µs; host MetalSci timings include input uploads
and output download, not graph construction.

| Workload | CPU host | MetalSci resident | MetalSci host |
|---|---:|---:|---:|
| 31-tap low-pass | SciPy lfilter 6843 ± 87 | 1371 ± 43 | 1782 ± 92 |
| Row-wise template dot | NumPy einsum 128 ± 3 | 405 ± 28 | 962 ± 26 |

For the same dot product, warmed JAX CPU JIT takes 116 ± 7 µs and resident
MLX GPU takes 204 ± 9 µs. Both complete before timing stops. Their maximum
absolute errors are 1.34e-5 and 1.23e-5 respectively.
Forced binary map-reduce takes 945 ± 24 µs for the dot product despite saving
4 MiB of scratch. Automatic execution keeps separate passes. Both GPU paths
agree bitwise, with maximum absolute error 4.07e-6; the FIR error is 1.05e-7.

For a recursive filter use `ms.signal.biquad(x, coefficients)` with resident
`[b0,b1,b2,a1,a2]` and normalised a0=1. Each last-axis row uses independent
zero state and transposed direct form II. Users must choose stable coefficients.
`ms.integrate.simpson(y, axis=-1, dx=1.)` uses compensated float32 weighted
sums on odd sample counts of at least three. Intermediate products may overflow.

`ms.integrate.rk23(rhs, initial, t0, t1)` uses the Bogacki–Shampine embedded
3(2) pair with RMS error scaled by `atol + rtol * max(abs(y), abs(trial))`.
The state stays on Metal; each attempted step downloads one scalar. The result
is the final state, not dense output. Use finite, well-scaled non-stiff problems
and a pure RHS. The attempt budget includes rejected steps; float32 roundoff
limits achievable accuracy.

`ms.linalg.qr`, `svd`, `eig`, `eigh` and `lstsq` are explicitly **host** NumPy
LAPACK operations on float64 or complex128 data. Download resident inputs
explicitly. QR and SVD return reduced factors by default.

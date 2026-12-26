# Reproducible reductions (Track R)

**Code:** `kernels/numerics/repro.metal`, `src/ops/numerics/repro.mm`,
`src/cpu/repro_cpu.cpp`, `src/capi/numerics/capi_repro.mm`, `python/metalsci/repro.py`,
`python/metalsci/repro_ref.py` · **Tests:** `ctest -R Repro` (28 cases),
`tests/python/numerics/test_repro.py`, `tests/python/numerics/test_repro_ref.py`

## The problem, measured

Floating-point addition is not associative, so a reduction's bits depend on the order
the hardware happens to add in. Measured on adversarial data (cancelling huge values plus
small ones):

| method | distinct results | source |
|---|---:|---|
| plain f32 loop, 50 permutations of a 100k array | **50 / 50** | `ctest -R ReproCpuNaiveIsNotReproducible -V` |
| GPU tree sum (`reduce_sum_f32(compensated=false)`), 20 permutations of 2^18 elements | **12 / 20** | `ctest -R ReproGpuTreeSumIsNotReproducible -V` |
| naive f32 dot of a vector pair whose exact dot is 0 | result **0.0168** | `ctest -R ReproDotCancellation -V` |
| `metalsci.repro.sum` / `.dot`, any permutation or launch shape | **1**, and it is the correctly rounded exact value | the tests below |

After this feature, `sum`, `dot`, `gemv`, the axis-0 sum and the df64 residual
`r = b - A x` return **the same bits** whatever the thread count, threadgroup size,
input permutation or row split, and **the CPU and GPU return the same bits**. The bits
are also **correct**: each result is the exact value rounded once (round to nearest,
ties to even), so the error is ≤ 0.5 ulp rather than the plan's ≤ 2 ulp.

## How it works: an exact integer superaccumulator

Every finite f32 is `±m·2^e` with `m < 2^24` and `e ≥ -149`. The product of two
finite f32s is `±m·2^e` with `m < 2^48` and `e ≥ -298`. So every term we ever add
(values, or exact products for dot, gemv and the residual) is an **integer multiple of
2^-298**. The accumulator stores that integer exactly:

```
value = Σ_k limb[k] · 2^(32k) · 2^-298        k = 0..19, limb[k] is int64
```

- **Add a term.** Decode the f32 bits with integer operations (the inputs are bound as
  `uint`). Compute the bit index `p = e + 298`, shift `m` by `p & 31`, and add the
  32-bit pieces into limbs `p>>5`, `p>>5 + 1` and `p>>5 + 2`. Carries are lazy: each
  add puts less than 2^33 into a limb, so an int64 limb can take 2^30 adds before it
  overflows. Accumulators renormalise every **2^24** adds (the renormalisation
  interval). Renormalising means carry-propagating so limbs 0..18 lie in `[0, 2^32)`
  and the top limb carries the sign.
- **Merge.** Merging is limb-wise integer addition. Integer addition is associative
  and commutative, so per-thread accumulators, `simd_sum` lanes, simdgroups,
  threadgroups and the second pass can be combined in any grouping. The integer comes
  out identical, and that is the entire reproducibility argument. Within a
  threadgroup, each normalised limb is split into 16 | 16 | signed-high parts, so a
  32-lane `simd_sum` is exact.
- **Round once.** Find the most significant bit, take 24 bits (fewer for subnormals),
  and apply round-to-nearest-even using the round bit and a sticky bit. Then assemble
  the f32 bits directly, including the subnormal and overflow-to-Inf cases. The df64
  collapse (R7) computes `hi = RNE(exact)`, adds `-hi` exactly, and sets
  `lo = RNE(exact - hi)`.
- **Specials** are tracked as OR-ed flag bits, so they are order-independent too.
  NaN → NaN. +Inf together with -Inf → NaN. Otherwise Inf wins. For products,
  `Inf·0` → NaN. An exact zero gives +0, except that a non-empty input made only of
  -0 terms gives -0 (IEEE).

**Constants.** These must match across `repro_cpu.h`, `repro.metal`, `repro_ref.py` and
`repro.mm`:

| constant | value |
|---|---|
| limbs | 20 × 32 bits = 640 bits |
| LSB | 2^-298 |
| products occupy | bits 0..554 |
| carry headroom | ~85 bits |
| renormalisation interval | 2^24 adds |
| flags | NaN = 1, +Inf = 2, -Inf = 4, not-(-0) = 8, any = 16 |
| max `tg` | 1024 (32 simdgroups) |

**GPU structure.** Sum and dot run in two passes in **one command buffer**:

1. Pass 1 runs `groups × tg` threads over the input in a grid-stride loop, each with
   one private accumulator. The threadgroup merge writes 20 limbs plus flags per
   group.
2. Pass 2 is one threadgroup that merges the partials and rounds.

gemv, the axis-0 sum and the residual use one threadgroup per output row, grid-strided
over rows. `ReproLaunch{groups, tg}` is a runtime parameter everywhere. It exists so
the tests can show that it doesn't matter.

## Numbers

### Correctness

| claim | number | command |
|---|---|---|
| CPU sum accuracy (40 arrays of ~100k, random + adversarial) | worst **0.489 ulp** (correctly rounded) | `ctest --test-dir build -R ReproCpuAccuracy -V` |
| CPU == GPU bitwise | **65** (n, data) cases, n ∈ {1 … 2^24+7}, random / adversarial / NaN / ±Inf / Inf-Inf / ±0 / subnormal | `ctest -R ReproGpuEqualsCpuBitwise -V` |
| launch invariance | (1,32), (1,1024), (7,64), (64,256), (1024,256), (4096,128): identical bits | `ctest -R ReproGpuLaunchInvariant` |
| vs independent Python oracle and `oracles.correctly_rounded_f32` | 200 arrays, **0 ulp**, bitwise | `pytest tests/python/numerics/test_repro.py::test_sum_matches_oracles_on_200_arrays` |
| R7 residual, 64×64 with ‖r‖/‖b‖ = 1.3e-15 | rel. error **1.6e-15** (bound 2^-44 = 5.7e-14); plain f32 > 1e-3 | `ctest -R ReproResidualAccuracy -V`; Fraction check in `test_residual_accuracy_vs_fraction` |

### Cost

Measured on an Apple M4 Pro, resident buffers, best of 20 end-to-end calls:

```
.venv/bin/python benchmarks/numerics/bench_repro.py
```

```
         n |           tree |       neumaier |          repro | repro/tree
      2^16 |    1.7  0.152 |    1.8  0.150 |    0.9  0.277 |  1.82x
      2^18 |    5.6  0.187 |    5.3  0.198 |    3.6  0.293 |  1.56x
      2^20 |   21.5  0.195 |   22.1  0.189 |   11.9  0.354 |  1.81x
      2^22 |   61.5  0.273 |   60.4  0.278 |   21.5  0.779 |  2.86x
      2^24 |  135.0  0.497 |  131.9  0.509 |   79.8  0.841 |  1.69x
      2^26 |  176.7  1.519 |  218.0  1.232 |   98.3  2.730 |  1.80x
                   (GB/s   ms)
repro dot  2^24: 108.4 GB/s, 1.238 ms, 13.55 Gelem/s
```

The repro sum costs **about 1.6–2.9× the tree sum**, inside the plan's 4× sanity bound
(`METALSCI_PERF=1 pytest tests/python/numerics/test_repro.py -m perf`). The tree and Neumaier
sums are bandwidth-bound. The repro sum is compute-bound at roughly 20–30 Gelem/s,
because each element costs a decode plus two read-modify-writes into a dynamically
indexed private array. That array lives in stack memory, not registers.

**Treat these numbers as ±30%.** They were taken while other GPU work was running on
the machine: within this session the tree sum at 2^24 measured anywhere from 0.37 to
0.90 ms.

**Launch sweep at 2^24** (same benchmark): 64–512 groups × 256 threads is fastest, at
about 0.84–0.89 ms. 4096 × 256 takes 1.38 ms and 1024 × 1024 takes 1.77 ms. Every row
returns identical bits. Each threadgroup pays a fixed 20-limb normalise-and-merge, so
the default is `tg=256` and `groups = min(160, ceil(n / (256·64)))`.

## API

```python
import metalsci.repro as R           # loads the dylib on first call, not at import
R.sum(x)                             # np.float32, x must be float32 (or exactly representable)
R.dot(x, y)
R.gemv(A, x)                         # A [M,N] float32
R.sum_axis0(a)
R.residual(A, x, b)                  # float64 in/out, df64-accurate (R7)
R.sum(x, device="cpu")               # C++ reference; identical bits
R.sum(x, groups=7, tg=64)            # launch shape; never changes the result
```

C++: `metalsci::repro_sum/dot/gemv/sum_axis0` (host pointers), the `*_f32` resident
forms and `reduce_sum_axis0_repro` in `include/metalsci/ops/repro.h`; CPU reference in
`include/metalsci/cpu/repro_cpu.h`. C ABI in `include/metalsci/capi/metal_capi_repro.h`.

The **R7 bridge for Track S** is
`void metalsci::repro_residual(const double* A, const double* x, const double* b, double* out, int n, int groups, int tg)`.

- It splits A, x and b to df64 (`hi = f32(v)`, `lo = f32(v - hi)`) and forms all four
  limb products exactly.
- Each row is rounded once to df64, and `out = double(hi) + double(lo)`.
- It throws `std::invalid_argument` when a finite input overflows f32 or `tg` is
  invalid. NaN and Inf propagate. With no GPU, it throws `MetalUnavailable`.

## Load-bearing invariants

- **The accumulator is integer-only.** Inputs are reinterpreted as `uint` bits, and
  neither accumulation nor rounding does any floating-point arithmetic. That is why
  FMA contraction and fast math **cannot** change the result:
  `ReproGpuFastMathImmune` compiles `repro.metal` with `MTLMathModeFast` and gets the
  same bits. If someone "optimises" the decode into float ops (for example
  `frexp`/`ldexp`), that guarantee is gone, and the accuracy and CPU==GPU tests are
  what will catch it. Safe math still stays on for the rest of the library.
- **The constants must match.** The CPU (`repro_cpu.cpp`), GPU (`repro.metal`) and
  Python (`repro_ref.py`) implementations are written independently against the same
  format. Bitwise equality between them is asserted, not assumed. `repro_cpu.cpp` is
  built with `-ffp-contract=off`, although it does no FP arithmetic in the hot path.
- **Every threadgroup must call `racc_tg_reduce` uniformly.** It contains barriers,
  and the row kernels' grid-stride loops are uniform per threadgroup.
- **Partial limbs fit int64.** A per-thread limb stays below 2^33 · 2^24 before
  renormalisation. A threadgroup partial is below 2^42. Pass 2 renormalises every
  1024 partials per thread.

## Limits

- **f32 inputs only.** The Python layer rejects float64 data that would be rounded.
  For f64 inputs, the residual takes doubles and splits them to df64, which holds about
  48 bits, not 53.
- **Speed.** The repro sum is about 2× a tree sum and compute-bound. Use it when bits
  or accuracy matter. It is not a faster sum.
- **Size.** `n < 2^32` per call, and `tg ≤ 1024` and within the pipeline limit.
  gemv uses one threadgroup per row, so short rows waste most of the threadgroup and
  the per-row 20-limb merge dominates. The gemv path is a correctness feature and was
  not tuned.
- **Exact intermediate semantics differ from IEEE.** `dot([1e30, 1e30], [1e30, -1e30])`
  is exactly **0**, where a naive f32 dot gives NaN (`inf - inf`). Only a result whose
  exact value overflows becomes ±Inf.
- **The residual's accuracy** is relative to the df64-represented inputs. The df64
  split of a double carries up to 2^-48 relative representation error. That error
  belongs to the input, not to the reduction.

## Design choices and trade-offs

- **An integer superaccumulator was used instead of ReproBLAS K=3 binning.** The plan
  allowed this "if needed to meet guarantees", and it is needed; see Refuted below.
  `BinnedF32`/`binned_*` remain as aliases of `ReproAcc`/`acc_*` in `repro_cpu.h`.
- **Exact integer products replace `two_prod`** for dot, gemv and the residual.
  `two_prod`'s error term is itself an f32 and underflows for tiny products, which
  would make the dot inexact near the subnormal range. The 24×24-bit integer product
  is always exact.
- **There is no global max-abs pre-pass.** The integer accumulator needs no bin index,
  so the plan's pass 1 (global max-abs) would be wasted bandwidth.
- **The fast-math test asserts immunity, not change.** The plan expected a test showing
  that fast math changes the result. This design is immune, so the test asserts
  identical bits under fast math. The ability to fail is provided by the companion
  tests (`*NaiveIsNotReproducible`, `ReproGpuTreeSumIsNotReproducible`,
  `ReproResidualPlainF32IsWorse`) and by mutation. Two mutations were tried:
  removing RNE in the CPU rounding fails 11 tests, and dropping the carry limb in the
  GPU add fails 5.

## Refuted

- **ReproBLAS-style K=3 binned summation (the plan's design) cannot meet "≤ 2 ulp of
  the exact sum".**
  - *Why it fails:* its error bound is relative to `max|x|` (about `n·2^-(W(K-1))·max|x|`),
    not relative to the result. On cancelling data the exact sum is about
    `2^-40·max|x|`, below the lowest bin.
  - *Measurement:* `test_repro_ref.py::test_refuted_binned_k3_is_not_accurate` runs a
    K=3, W=13 binned sum (`repro_ref.binned_sum`) on `adversarial_sum(4000)`. It is
    reproducible across permutations, but it misses the exact sum by far more than
    2 ulp: every value below 2^13 is dropped. The superaccumulator is correctly
    rounded on the same data.
  - *Fallback considered:* raising K until the bins span the whole f32 range (about 21
    bins) amounts to a slower superaccumulator.
- **Static-index (register) accumulator for the sum.**
  - *Hypothesis:* replacing the dynamically indexed limb update with an unrolled
    `for j in 4..13: l[j] += (j==k) ? t0 : (j==k+1) ? t1 : 0` would keep the
    accumulator in registers and beat the stack-resident array.
  - *Result:* **slower**: at 2^20, 0.43 ms (best, 80 groups) vs 0.14 ms (64 groups); at
    2^24, 0.89–0.92 ms vs 0.57 ms (80–320 groups × 256). Measured with an ad-hoc sweep
    script, not a checked-in benchmark. 10 selects plus 64-bit adds per element cost more than two
    cached stack read-modify-writes. Reverted.
- **More threads is not faster.** At 2^24 the time grows from about 0.85 ms at 64–512
  groups to 1.38 ms at 4096 groups (tg=256), and to 1.77 ms at tg=1024. The
  per-threadgroup normalise-and-merge tail is not free, so the default caps at 160
  groups.

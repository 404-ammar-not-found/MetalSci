# e-means clustering

[Algorithm 1 of e-means v1](https://arxiv.org/html/2611.09501v1) updates
cluster counts and vector sums after each shuffled mini-batch, rather than
waiting for a full Lloyd pass. The default finalization targets training error.

```python
import numpy as np
import metalsci as ms

x = np.random.default_rng(1).normal(size=(4096, 32))
fit = ms.cluster.emeans(x, k=32, epochs=3, batch_size=512, seed=0)
assert fit.centers.shape == (32, 32)
assert fit.labels.shape == (4096,)
print(fit.inertia / len(x))  # mean squared Euclidean distance per sample
```

`ms.emeans` is the same callable. Inputs are finite, real host rows. Call
`.numpy()` explicitly for resident data. The hybrid `device='metal'` path uploads
samples and centroids for each assignment and downloads labels, then runs the
same host updates. Assignment scans centers without storing an n-by-k distance
matrix. Ties select the lowest index. The CPU uses float64 and Metal uses
float32 distances, so close decisions can diverge. GPU labels require k ≤ 2²⁴.

The [C++ epoch engine](../../../src/ops/cluster/emeans.cpp) handles sample
packing, CPU assignment, batch counts, float64 EMA updates, final means and
inertia. Python supplies one permutation per epoch and callbacks for seeded
donor selection and splitting. The Metal adapter reuses three shared workspace
buffers throughout each epoch; it still synchronizes after each batch. This is
not fully GPU-resident. Float64 accumulation order can change low bits.

## Opt-in device training

`device='resident'` uploads scaled samples and initial centers once. The
[Metal kernels](../../../kernels/cluster/ema.metal) compute assignments, EMA
counts and sums, dead-slot splits, last-epoch means and refreshed labels. GPU
state remains live through all epochs. The [native driver](../../../src/ops/cluster/resident.cpp)
waits after at most 256 batches or at each epoch boundary. NumPy supplies the default permutation each epoch. Use `gpu_shuffle=True`
for seeded device-side Fisher-Yates instead. Use `gpu_shuffle='parallel'` for a
[deterministic parallel permutation](../engineering/EXECUTION.md); this is a different
stream and is not uniform sampling over all permutations. Inputs, initial centers and final
float64 inertia evaluation remain host-side.

Use for float32-tolerant workloads only: update rounding, near ties and revival
choices can differ. With revival enabled, an extra seed initializes device-side
weighted draws without replacement, so the subsequent shuffle stream also
changes. Stable tiled grouping now lets each feature visit only its own cluster's
rows, preserving iteration order. Assignment batches of at least 4096 samples
process four rows per lane. See [measurements](../engineering/SCALING.md). Limits include n ≤ 2²⁴, uint32
element and revival bounds and the available memory for all samples.

Before tiled grouping, M4 Pro, same 4096 × 32 example and 11 alternating completed calls: CPU 4.149 ±
0.032 ms, hybrid 8.411 ± 0.213 ms, resident 6.433 ± 0.117 ms. Host paths
reported inertia 108751.48 with five revivals, resident 108642.86 with six.
These are different trajectories, not proof of better clustering. CPU stays
the default. Reproduce with `.venv/bin/python benchmarks/core/bench_emeans.py`.

## Algorithm and implementation choices

- Initialize from distinct row indices, with counts 1e-10. Normalize all data
  by one global maximum magnitude to bound squared distances; restore original
  units on return. Inertia can overflow float64 at extreme input scales.
- The defaults follow Table 2: round the predicted batch size to a power of two,
  clamp to [1,n], and use the smaller coefficient above two million samples.
  The fit targets high-dimensional datasets; adjust `batch_size` and `peak_step`
  explicitly for small datasets. The last partial batch contributes normally.
- Equation 5 uses zero-based batch number t and denominator M (total batches),
  with floor fraction 0.1. Apply that step to sums and counts separately.
- Every fifth update, revive counts below `threshold` times the mean (default
  0.1, zero disables). Sample distinct live donors weighted by count. Split
  each in half, with alternating multiplicative perturbations ±1/1024 (Appendix
  H leaves the small constant open). Defer excess dead slots to a later check.
- Rebuild means from the last epoch's assignments, retaining the previous center
  for empty slots, then run an extra assignment pass for labels and inertia.
  Thus labels are predictions, not necessarily the training partitions whose
  means produced the centers. Duplicate points can leave unused slots.
- No optional slow-EMA finalization, approximate search, or paper speedup claim.

## Reproduction

```sh
cmake --build build
.venv/bin/python -m pytest tests/python/cluster
.venv/bin/python benchmarks/core/bench_emeans.py
```

The tests check shuffled updates against an independent per-cluster loop,
including a partial batch, zero-count recovery and seeded repeatability.

Before native migration, M4 Pro, example above, 11 alternating warmed end-to-end runs: CPU 17.77 ± 0.65 ms,
hybrid Metal 20.55 ± 5.34 ms (median ± MAD). Both recorded five revivals and
inertia 108751.478541. The GPU path did not demonstrate a speedup at this size;
CPU remains the default. This is not a comparison against Lloyd k-means.

### Sensitivity to seeds and budgets

Run `.venv/bin/python benchmarks/core/bench_cluster_sweep.py --seeds 3 --reps 3`.
The M4 Pro sweep tested 4,096×16, 16,384×32 and 32,768×64 rows/features with
16, 32 and 64 centers respectively, across seeds 0–2 and independent 1/3/8-epoch
fits. Each reports host-to-host median/MAD, independent float64 train and held-out
error, revivals and incremental peak MetalSci buffer bytes. The minimum tested
median reaching held-out squared error ≤1.1 times the dimension is reported as
`best_tested_us` (`null` if never reached). This is not a continuous stopping time.
Only 2/9 dataset-seed pairs met this target for each of CPU, hybrid and resident;
GPU shuffle reached 1/9. Peak additional owned Metal bytes reached 149,504 for
hybrid and 8,848,644 for both resident modes. This excludes host arrays and
private driver allocations. The chosen noise-energy target is deliberately
strict, not a global optimum or evidence of superiority over other algorithms.

A paired migration run with a saved copy of the previous Python loop, the same
inputs and 11 alternating samples measured CPU 16.207 ± 0.104 → 4.476 ± 0.020 ms
and hybrid Metal 12.133 ± 0.170 → 8.431 ± 0.054 ms. Labels and centers matched
exactly, while inertia changed from 108751.47854105802 to 108751.47854105812.
The checked-in benchmark measures the current paths, not that saved snapshot.

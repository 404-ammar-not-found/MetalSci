# Synchronous Metal fitting workspace

Plain `curve_fit` used seven new shared Metal buffers per call, weighted fits
with covariance eleven, and `fit_peaks` six. Repeating a shape can now reuse
all of them. Only the native synchronous fitting paths participate; public
buffers, CPU/MLX paths, dispatch, kernels, safe math and routing are unchanged.

## Reproduce

With the local dylib built and selected, run:

```sh
python benchmarks/optimize/bench_fit_workspace.py --batch 64 --reps 50
ctest --test-dir build -R 'FitScratch|CurveFit' --output-on-failure
python -m pytest tests/python/optimize/test_fit_workspace.py
```

The benchmark runs two fresh processes, each with one warmup per workload.
Setting `METALSCI_DISABLE_FIT_POOL` before the first pool access gives zero
retention, not a different solver. Both force Metal and compare digests of all
final output arrays. Local results for 64 rows × 129 samples, 50 measured calls:

| Workload | Fresh allocations | Pooled allocations | Pool hits |
| --- | ---: | ---: | ---: |
| Gaussian | 350 | 0 | 350 |
| Weighted Gaussian + covariance | 550 | 0 | 550 |
| Single Gaussian via multi-peak | 300 | 0 | 300 |

Output bits matched. These counts measure calls to the Metal buffer factory,
not Python allocations or driver-internal allocations. The private ctypes
probe `metal_fit_pool_stats(uint64_t out[4])` reports allocation attempts,
hits, idle buffer count and idle payload bytes, in that order. The first two
are cumulative. Host timings include copies, dispatch and synchronization;
concurrent runs varied enough to reverse the plain-fit timing comparison.
Do not infer a guaranteed latency improvement from fewer allocations.

## Lifetime and limits

- `src/metal/scratch_pool.h` checks positive dimensions and byte overflow,
  and reuses only identical shapes and dtypes on the singleton Metal context.
  A mutex protects idle entries and counters, not GPU work or readback.
  A miss allocates rather than waiting for another call's buffers.
- `src/ops/optimize/fit_workspace.h` holds a noncopyable group lease through submission,
  wait and all output copies. If submission or wait throws, those buffers are
  discarded, never returned to the pool. Submitted commands retain resources.
- A lease is **not zero-filled**. Inputs, including in-place peak parameters,
  are uploaded in full. Kernels write every requested output even on failed
  rows; disabled options bind unused placeholders. New uses must maintain
  this contract and wait synchronously. No user-visible view aliases scratch.
- Retention is capped at 64 idle buffers and 64 MiB of logical payload, evicting
  oldest returns first. Oversized buffers bypass retention. This does not bound
  driver overhead or concurrent active fits. Shape churn and working sets
  larger than the budget can still require repeated allocations.

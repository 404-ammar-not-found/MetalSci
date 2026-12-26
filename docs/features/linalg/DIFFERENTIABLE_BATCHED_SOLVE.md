# Differentiable batched solve

**Since v0.8.0** · `src/ffi/batched_solve_ffi.cpp` · `python/metalsci/bsolve.py` ·
`examples/control/{lqr,kalman,sysid,mppi}.py` · `tests/python/linalg/test_bsolve_grad.py`,
`test_control.py`, `test_kalman.py` · `benchmarks/linalg/bench_bsolve.py`

## The problem, measured

[BATCHED_SOLVE.md](BATCHED_SOLVE.md) gave us a GPU kernel for thousands of independent
n ≤ 8 solves, but only as an eager numpy function. A JAX program could not `jit` it,
`vmap` it or differentiate through it, so the control and estimation code that needs
it (Riccati recursions, Kalman updates, integrators with a mass matrix) had to use
`jnp.linalg.solve`. On the JAX CPU backend that is LAPACK `getrf`/`getrs` per system.
At 65,536 systems of size 6 it takes **17.1 ms**. `metalsci.bsolve.solve` takes
**2.05 ms** (8.3×), and the GPU backward pass still beats `jnp`'s forward pass.

```python
from metalsci import bsolve
x = bsolve.solve(A, b)                 # A [..., n, n], b [..., n]      n in 1..8
X = bsolve.solve(A, B)                 # B [..., n, k]  (k right-hand sides)
x = bsolve.solve(S, b, spd=True)       # Cholesky; reads only the lower triangle
x, pivmin = bsolve.solve_with_pivmin(A, b)   # pivmin == 0.0 flags singular/NaN systems
jax.jit(jax.grad(lambda A, b: loss(bsolve.solve(A, b))))   # all compose
```

## How it works

**Forward.** An XLA FFI handler (`metalsci_batched_solve`, registered on the `cpu`
platform like `metalsci.ffi.matmul`) gets host pointers from XLA and calls
`metal_batched_solve_f32`, which uses one GPU thread per system and keeps the matrix in
registers. It returns `x` and `pivmin`. It takes two attributes:
- `spd`: Cholesky instead of LU.
- `transpose`: solve Aᵀx = b. For LU the handler transposes into a host scratch
  buffer. For SPD it does nothing, because A is symmetric by contract and only the
  lower triangle is read.

n = 1 is a host-side division, because the kernels exist only for n ∈ [2, 8]. n > 8
raises `ValueError` (see the limits below).

**Backward (`jax.custom_vjp`).** For x = A⁻¹b with cotangent x̄:
- b̄ = A⁻ᵀx̄. This is a **second batched GPU solve**: the same FFI target, called with
  `transpose=True`.
- Ā = −b̄ xᵀ, a batched outer product in XLA.

The factorisation is not cached between the two calls. At n ≤ 8, refactoring in
registers costs less than writing the factors out and reading them back.

**vmap.** The handler treats every leading axis as batch, and the call is declared
`vmap_method="broadcast_all"`. A vmapped axis just joins the batch: one FFI call, no
Python loop.

**Matrix right-hand sides** `[..., n, k]` move k into the batch axis. A is broadcast
k times, so each column is its own system, and autodiff sums the broadcast back
correctly.

**Lazy loading.** Importing `bsolve.py` imports neither JAX nor the dylib. Both load
on the first `solve` call, and a missing piece raises a clear error at that point.
`test_import_is_lazy` loads the module in a subprocess with `jax` blocked. (The
package `__init__` currently imports `jax.numpy` itself. That shared file is outside
Track B; see the limits below.)

## Correctness: tests that can fail

| Claim | Test | Measured |
|---|---|---|
| Forward matches f64 LAPACK | `test_forward_matches_numpy` (B=4096, n=2..8, LU and SPD, cond ≤ 1e3) | max rel err 1.6e-5 (LU), 3.7e-5 (SPD), bound 1e-4 |
| `transpose` really transposes | `test_forward_transpose` also asserts the *untransposed* answer differs by > 1e-2 | |
| Gradients | `test_check_grads` (finite differences, `modes=["rev"]`), `test_grad_matches_jnp_linalg` (rel ≤ 1e-3 vs `jax.grad` through `jnp.linalg.solve`) | |
| Backward runs on the GPU | `test_backward_uses_gpu`: exactly 2 custom calls in the lowered `jit(grad)`, one with `transpose = true`, and no LAPACK call | |
| Bitwise determinism | `test_bitwise_*`: system *i* solved alone, in a batch of 10, and at a random position in a batch of 100,000 gives identical bits. The same holds run to run and for gradients | |
| Singular/NaN systems don't leak | `test_forward_singular_flagged_without_leakage` | `pivmin == 0` exactly, neighbours unaffected |

**Simulation gates** (all fixed seed, all against closed-form or library references):

| Workload | Test | Result |
|---|---|---|
| **LQR**, 4096 scenarios (nx,nu) ∈ {(2,1),(4,2),(6,3),(8,4)}, horizon 500, half of them open-loop unstable | `test_lqr_matches_dare` vs `scipy.linalg.solve_discrete_are` | max rel ‖K₀−K_DARE‖ **2.7e-5** (bound 1e-3) |
| | `test_lqr_closed_loop_stable` | every closed-loop eigenvalue inside the unit circle (max \|λ\| 0.897), and every 200-step rollout decays ≥ 1e3× |
| | `test_lqr_cost_matches` | simulated cost = x₀ᵀP₀x₀ within 1% |
| | `test_lqr_short_horizon_does_not_match` (power) | a 3-step horizon is detected as wrong |
| **Kalman**, 2048 CV tracks × 200 steps | `test_kalman_matches_reference` vs a NumPy f64 KF | max rel state error 3.6e-6, covariance ≤ 1e-4 |
| | `test_kalman_nees` / `test_kalman_nis` | ANEES 3.996 (95% band for dof 4·2048: [3.878, 4.123]), inside at 98% of steps. ANIS 2.001, inside at 94% of steps |
| | `test_kalman_mistuned_fails` (power) | with Q×100, ANEES is 2.21 and ANIS 1.54, inside at **0%** of steps. Both tests fail, as they should |
| **System ID**, cart-pole with a 2×2 mass-matrix solve per step | `test_sysid_recovers_mass` | m_c = 1.300004 from a 0.5 start (true 1.3), 500 Adam steps |
| | `test_sysid_grad_fd` | AD gradient within 1% of central differences |
| | `test_sysid_batched` (1024 systems, m* ~ U[0.8, 2.0]) | max \|m − m*\| **1.8e-5** |
| **MPPI**, cart-pole stabilisation, K = 4096 rollouts/tick | `test_mppi_stabilises` (20 initial states, \|θ₀\| up to 0.40 rad, 300 ticks) | final max \|θ\| 0.010 rad, ≤ 0.023 over the last 50 ticks |
| | `test_mppi_dynamics_match_mujoco` (`slow`, skipped unless `mujoco` imports) | accelerations match MuJoCo within 1e-3. Verified once in a throwaway venv, since mujoco is not a dependency |

Reproduce:
```bash
.venv/bin/python -m pytest tests/python/linalg/test_bsolve_grad.py tests/python/control/test_control.py tests/python/control/test_kalman.py -q
.venv/bin/python examples/control/lqr.py      # K0 errors, closed-loop radius, redraw rate
.venv/bin/python examples/control/kalman.py   # ANEES / ANIS, tuned and mistuned
.venv/bin/python examples/control/sysid.py    # recovered masses
.venv/bin/python examples/control/mppi.py     # closed loop + ticks/s
```

## Performance

`.venv/bin/python benchmarks/linalg/bench_bsolve.py` on an M4 Pro, jax 0.12.1. Times are ms
per call, p50 / p99, on host (JAX CPU) arrays, so the copies into and out of Metal
buffers are included. Other GPU work was running on the machine during this
measurement, so treat the p99 column as noisy.

| n | B | GPU fwd | GPU fwd+bwd | `jnp` fwd | `jnp` fwd+bwd | scalar C loop | fwd: jnp / GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 0.166 / 0.437 | 0.308 / 0.820 | 0.006 / 0.009 | 0.010 / 0.031 | 0.005 / 0.009 | 0.03× |
| 3 | 1,024 | 0.201 / 0.494 | 0.360 / 0.663 | 0.187 / 0.235 | 0.289 / 0.341 | 0.038 / 0.057 | 0.93× |
| 3 | 65,536 | 1.021 / 1.149 | 2.064 / 2.607 | 10.518 / 11.029 | 10.743 / 12.765 | 1.936 / 1.964 | 10.30× |
| 6 | 1 | 0.184 / 0.638 | 0.271 / 0.426 | 0.006 / 0.018 | 0.011 / 0.017 | 0.005 / 0.019 | 0.03× |
| 6 | 64 | 0.179 / 0.450 | 0.293 / 0.485 | 0.034 / 0.084 | 0.049 / 0.091 | 0.011 / 0.035 | 0.19× |
| 6 | 1,024 | 0.236 / 0.689 | 0.589 / 1.035 | 0.300 / 0.357 | 0.413 / 0.484 | 0.093 / 0.118 | 1.27× |
| 6 | 4,096 | 0.395 / 0.589 | 0.907 / 2.599 | 1.170 / 1.257 | 1.602 / 1.721 | 0.358 / 0.395 | 2.96× |
| 6 | 16,384 | 0.798 / 1.775 | 1.836 / 4.578 | 4.386 / 4.854 | 4.901 / 6.811 | 1.411 / 1.691 | 5.50× |
| 6 | 65,536 | 2.050 / 2.634 | 5.563 / 6.492 | 17.086 / 17.843 | 17.477 / 20.285 | 5.597 / 5.651 | 8.34× |
| 8 | 65,536 | 4.206 / 7.995 | 9.559 / 11.265 | 23.322 / 31.362 | 22.815 / 25.554 | 10.270 / 10.411 | 5.55× |

(The full 18-row table comes from the same command.)

**Crossover. The CPU wins at small batches, by a lot.** A single solve through the GPU
costs ~0.17–0.27 ms, which is the command-buffer round trip. `jnp.linalg.solve` takes
0.006 ms. The GPU forward pass beats `jnp` from **B ≈ 1k–4k**: 1,024 at n = 6, 4,096
at n = 3 and n = 8. It beats the scalar C loop only from **B ≈ 4k–16k**: 4,096 at
n = 8, 16,384 at n = 3 and n = 6. Forward plus backward beats `jnp` from B = 4,096 at
every n. `test_perf_gpu_beats_jnp_at_64k` (`perf`, `METALSCI_PERF=1`) asserts the
large-batch end at B = 65,536, n = 6.

**MPPI** (`--mppi-only`): 20 episodes × 4,096 rollouts × 30-step horizon, run in
lock-step, so each horizon step is one solve of 81,920 2×2 systems:

| rollout solver | ticks/s | ms/tick |
|---|---:|---:|
| `bsolve` (GPU) | 22.8 | 43.9 |
| `jnp.linalg.solve` (CPU) | 2.9 | 339.9 |
| closed-form 2×2 (Cramer, CPU) | 23.5 | 42.5 |

## Load-bearing invariants

- **One thread per system, no cross-thread reduction.** This is the whole reason the
  `test_bitwise_*` tests hold. A kernel change that splits a system across threads, or
  a reduction for pivmin, would make results depend on batch size. Those tests catch it.
- **The backward pass must stay on the FFI target.** `test_backward_uses_gpu` checks
  the lowered HLO for exactly two custom calls and no LAPACK call. A refactor that
  falls back to `jnp.linalg.solve` in `bwd` would silently move the backward pass to
  the CPU.
- **`spd=True` reads only the lower triangle** (`test_spd_reads_lower_triangle_only`
  fills the upper triangle with 1e30). The transpose no-op for SPD depends on A being
  symmetric.
- **The handler is rank-agnostic.** Under `broadcast_all`, vmap adds leading axes to
  every operand and result. A handler hard-coded to `BufferR3` would reject vmapped
  calls.
- **Safe math** (inherited from the kernels): the residual-based tests in
  `BatchedSolve*` are the guard.

## Limits

- **n ≤ 8.** Above that, Apple's batched MPS LU beats a thread-per-system kernel
  (BATCHED_SOLVE.md). n > 8 raises `ValueError`.
- **f32 only.** Forward error grows like `cond · 6e-8`. For cond ≳ 1e4, use the CPU,
  or refinement (S6 / `metalsci.refine`).
- **The CPU wins below B ≈ 1k–16k** (see the crossover above). There is no `auto`
  router on this path yet: under `jit`, the batch size is static, so a trace-time
  router would be possible, but it isn't built.
- **Reverse mode only.** `jax.jvp` / `jacfwd` raise, because the solve uses
  `custom_vjp`.
- **`spd=True` gradient is the general-matrix gradient** −b̄xᵀ. That matches what
  `jnp.linalg.solve` returns, but it is not symmetrised. Perturbing only the lower
  triangle (which is all the kernel reads) gives a different directional derivative.
- **Host round trip on every call.** Inputs arrive as XLA CPU buffers and go
  memcpy → MTLBuffer → kernel → memcpy. Resident chaining across calls would need the
  PJRT device, which is not pursued.
- **`import metalsci` still imports JAX**, through the shared `__init__.py`, which
  Track B does not own. Only `bsolve.py` itself is lazy. Making the package import
  JAX-free is an INT-1 item.
- **The LQR scenario set is screened.** Scenarios whose optimal closed loop decays
  slower than |λ| = 0.9, or with ‖P_DARE‖ > 1e3, are redrawn. The redraw rate is 1.35% at (2,1) and ≤ 0.2% for the other groups,
  and `lqr.py` prints it. With ‖P‖ = 3e5, the f32 Riccati recursion overflows at
  t ≈ 310 **with `jnp.linalg.solve` as well**, so that is an f32 limit, not a solver
  limit.

## Refuted / negative results

- **"The GPU solve speeds up MPPI."** Only against `jnp.linalg.solve`, which is 7.7×
  slower. A closed-form 2×2 Cramer inverse in jnp runs at 23.5 ticks/s against the
  GPU's 22.8: a tie. At n = 2 the solve is not the bottleneck. The tick is dominated
  by random-number generation and elementwise dynamics on the CPU, plus one GPU round
  trip per horizon step. The GPU path pays off for n ≥ 3 at large B (table above),
  where there is no cheap closed form.
- **Adam with β₂ = 0.999 for system ID.** After 500 steps, systems with m* near 2.0
  (furthest from the 0.5 start) were still up to 0.13 short. With a long second-moment
  memory, the step shrinks along with the gradient. On the 48 hardest and easiest
  systems: β₂ = 0.99 gives max error 4.6e-2, β₂ = 0.9 gives 1.1e-5. `sysid.fit` uses
  β₂ = 0.9.
- **Finite-difference gradient checks on unscaled systems.** `check_grads` failed
  (abs diff 1.3) on cond-10 matrices with singular values in [0.1, 1]: the central
  difference truncation error grows like ‖A⁻¹‖³. This was the test's fault, not the
  VJP's. `jax.grad` agreed with `jnp.linalg.solve` to 1e-5. The gate uses singular
  values in [1, 10].

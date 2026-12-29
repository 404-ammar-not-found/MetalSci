"""Latency / throughput of the differentiable batched solve.

For B in {1, 64, 1k, 4k, 16k, 64k} and n in {3, 6, 8}, p50 and p99 wall-clock per
call of:
  gpu fwd      jax.jit(bsolve.solve)                         (XLA FFI -> Metal)
  gpu fwd+bwd  jax.jit(jax.value_and_grad(sum(w * solve)))   (2 GPU solves)
  jnp fwd      jax.jit(jnp.linalg.solve) on the JAX CPU backend (LAPACK getrf/getrs)
  jnp fwd+bwd  the same value_and_grad through jnp.linalg.solve
  C loop       the scalar single-threaded CPU loop (same algorithm, numpy in/out)
then the crossover (smallest B where the GPU forward beats jnp), and MPPI ticks/s
with the rollout solves done by bsolve vs by jnp.linalg.solve.

Inputs are host (numpy/JAX-CPU) arrays: this is what a JAX user pays, including
the copy into and out of the Metal buffers on every call.

Run:  .venv/bin/python benchmarks/linalg/bench_bsolve.py            (full, ~2 min)
      .venv/bin/python benchmarks/linalg/bench_bsolve.py --mppi-only
      .venv/bin/python benchmarks/linalg/bench_bsolve.py --quick    (fewer reps, no MPPI)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import metalsci
from metalsci import bsolve

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "examples", "control"))

BATCHES = (1, 64, 1024, 4096, 16384, 65536)
SIZES = (3, 6, 8)


def make(B, n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((B, n, n)) + n * np.eye(n)
    b = rng.standard_normal((B, n))
    return A.astype(np.float32), b.astype(np.float32)


def timeit(fn, reps):
    fn()
    ts = np.empty(reps)
    for i in range(reps):
        t = time.perf_counter()
        fn()
        ts[i] = time.perf_counter() - t
    return np.percentile(ts, 50) * 1e3, np.percentile(ts, 99) * 1e3


def reps_for(B, quick):
    r = 200 if B <= 1024 else (60 if B <= 16384 else 25)
    return max(5, r // 5) if quick else r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-mppi", action="store_true")
    ap.add_argument("--mppi-only", action="store_true")
    args = ap.parse_args()
    if args.mppi_only:
        bench_mppi()
        return

    print(
        f"device: {metalsci.device_name()}   jax {jax.__version__}   "
        f"times in ms per call (p50 / p99)"
    )
    gfwd = jax.jit(bsolve.solve)
    jfwd = jax.jit(lambda A, b: jnp.linalg.solve(A, b[..., None])[..., 0])

    def vg(solve):
        return jax.jit(
            jax.value_and_grad(
                lambda A, b, w: jnp.sum(w * solve(A, b)), argnums=(0, 1)
            )
        )

    gvg = vg(bsolve.solve)
    jvg = vg(lambda A, b: jnp.linalg.solve(A, b[..., None])[..., 0])

    rows = []
    hdr = (
        f"{'n':>2} {'B':>6} | {'gpu fwd':>15} | {'gpu fwd+bwd':>15} | {'jnp fwd':>15} | "
        f"{'jnp fwd+bwd':>15} | {'C loop':>15} | {'fwd gpu/jnp':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for n in SIZES:
        for B in BATCHES:
            A, b = make(B, n)
            Aj, bj = jnp.asarray(A), jnp.asarray(b)
            w = jnp.asarray(
                np.random.default_rng(1).standard_normal((B, n)), jnp.float32
            )
            r = reps_for(B, args.quick)
            t_gf = timeit(lambda: gfwd(Aj, bj).block_until_ready(), r)
            t_gb = timeit(lambda: jax.block_until_ready(gvg(Aj, bj, w)), r)
            t_jf = timeit(lambda: jfwd(Aj, bj).block_until_ready(), r)
            t_jb = timeit(lambda: jax.block_until_ready(jvg(Aj, bj, w)), r)
            t_c = timeit(lambda: metalsci.batched_solve_cpu(A, b), r)
            ratio = t_jf[0] / t_gf[0]
            rows.append((n, B, t_gf, t_gb, t_jf, t_jb, t_c))
            f = lambda t: f"{t[0]:7.3f}/{t[1]:7.3f}"  # noqa: E731
            print(
                f"{n:>2} {B:>6} | {f(t_gf)} | {f(t_gb)} | {f(t_jf)} | {f(t_jb)} | {f(t_c)} | "
                f"{ratio:9.2f}x"
            )
        print()

    print("crossover (smallest B where the p50 GPU path beats the CPU arm):")
    for n in SIZES:
        sub = [r for r in rows if r[0] == n]

        def first(pred):
            hits = [r[1] for r in sub if pred(r)]
            return str(hits[0]) if hits else "none"

        print(
            f"  n={n}: fwd vs jnp {first(lambda r: r[2][0] < r[4][0]):>6}   "
            f"fwd+bwd vs jnp {first(lambda r: r[3][0] < r[5][0]):>6}   "
            f"fwd vs C loop {first(lambda r: r[2][0] < r[6][0]):>6}"
        )

    if args.quick or args.no_mppi:
        return
    bench_mppi()


def cramer2(M, f):
    """Closed-form 2x2 solve in jnp: the honest competitor at n = 2."""
    det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    return jnp.stack(
        [
            (M[..., 1, 1] * f[..., 0] - M[..., 0, 1] * f[..., 1]) / det,
            (M[..., 0, 0] * f[..., 1] - M[..., 1, 0] * f[..., 0]) / det,
        ],
        -1,
    )


def bench_mppi():
    import mppi

    print(
        "\nMPPI (20 episodes x 4096 rollouts x 30-step horizon, lock-step), 60 ticks:"
    )
    jsolve = lambda M, f: jnp.linalg.solve(M, f[..., None])[..., 0]  # noqa: E731
    for name, solver in (
        ("bsolve (GPU)", None),
        ("jnp.linalg.solve (CPU)", jsolve),
        ("closed-form 2x2 (CPU)", cramer2),
    ):
        r = mppi.run(ticks=60, solver=solver)
        q0, v0 = mppi.initial_states()
        cl = r["closed_loop"]
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            np.asarray(
                cl(jnp.asarray(q0), jnp.asarray(v0), jax.random.PRNGKey(0))[0]
            )
            ts.append(time.perf_counter() - t)
        dt = min(ts)
        print(
            f"  {name:<24} {60 / dt:7.1f} ticks/s  ({20 * 60 / dt:7.0f} episode-ticks/s, "
            f"{dt / 60 * 1e3:.1f} ms/tick)"
        )


if __name__ == "__main__":
    main()

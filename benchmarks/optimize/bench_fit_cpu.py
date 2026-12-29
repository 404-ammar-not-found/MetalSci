"""Metal vs optimised native CPU for batched Gaussian / exponential fits.

Both arms receive the *same* float32 arrays (seeded `examples.scientific.fit_curves.demo`
data, one shared start), run the same Levenberg-Marquardt algorithm, schedule,
termination test and iteration limit, and are judged on the same fit-quality
metrics: every returned parameter set is re-scored with a float64 RSS against
the same traces, and compared with a float64 run of the CPU solver.

    .venv/bin/python benchmarks/optimize/bench_fit_cpu.py                  # 100k per model
    .venv/bin/python benchmarks/optimize/bench_fit_cpu.py --batch 1000000 --reps 5

The CPU code (src/cpu/fit_cpu.cpp) is compiled with clang++ -O3 -mcpu=native
against Accelerate into a per-user cache directory, never into build/.
Timings are medians of warmed runs, host arrays in and out for both arms
(Metal includes its upload/readback and command-buffer wait).
See docs/features/optimize/CPU_FIT_BASELINE.md.
"""

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.scientific.fit_curves import demo, predict  # noqa: E402

from metalsci.optimize._metal import metal_fit as _metal  # noqa: E402

SOURCE = ROOT / "src/cpu/fit_cpu.cpp"
FLAGS = (
    "-DFIT_CPU_BENCHMARK",
    "-O3",
    "-std=c++17",
    "-mcpu=native",
    "-shared",
    "-fPIC",
    "-Wall",
    "-Wextra",
    "-framework",
    "Accelerate",
)
BOUNDS = {
    "gaussian": ([0.7, -0.65, 0.5, -0.1], [1.5, 0.65, 1.25, 0.1]),
    "exponential": ([0.7, 0.5, -0.1], [1.5, 1.25, 0.1]),
}


def build():
    digest = hashlib.sha256(
        SOURCE.read_bytes() + " ".join(FLAGS).encode()
    ).hexdigest()[:16]
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / "Library/Caches"))
        / "metalsci-bench"
    )
    lib = cache / f"fit_cpu-{digest}.dylib"
    if not lib.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_suffix(".tmp")
        subprocess.run(
            ["clang++", *FLAGS, str(SOURCE), "-o", str(tmp)], check=True
        )
        tmp.replace(lib)
    dll = ctypes.CDLL(str(lib))
    for name in ("fit_cpu_f32", "fit_cpu_f64"):
        fn = getattr(dll, name)
        fn.restype = ctypes.c_int
        fn.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int64] * 2 + [ctypes.c_int] * 4
        )
    return dll, lib


def cpu_fit(dll, x, y, init, limit, threads, exp_mode=0, dtype=np.float32):
    x, y, init = (np.ascontiguousarray(a, dtype=dtype) for a in (x, y, init))
    batch, samples = y.shape
    n = init.shape[1]
    params = np.empty_like(init)
    rss = np.empty(batch, dtype)
    status = np.empty(batch, np.int32)
    iters = np.empty(batch, np.int32)
    fn = dll.fit_cpu_f32 if dtype == np.float32 else dll.fit_cpu_f64
    rc = fn(
        x.ctypes.data,
        y.ctypes.data,
        init.ctypes.data,
        params.ctypes.data,
        rss.ctypes.data,
        status.ctypes.data,
        iters.ctypes.data,
        batch,
        samples,
        n,
        limit,
        threads,
        exp_mode,
    )
    if rc:
        raise RuntimeError(f"fit_cpu rc={rc}")
    return params, rss, status, iters


def metal_fit(model, x, y, init, limit):
    r = _metal(model, x, y, init, limit)
    return r.params, r.rss, r.status, r.iterations


def timed(fn, reps):
    fn()  # warm-up: compile / page-in / thread pool spin-up
    times, out = [], None
    for _ in range(reps):
        t = perf_counter()
        out = fn()
        times.append(perf_counter() - t)
    return float(np.median(times)), float(np.min(times)), out


def rss64(model, x, y, params):
    """Independent float64 score of any returned parameter set."""
    out = np.empty(len(y))
    for s in range(0, len(y), 65536):
        e = slice(s, s + 65536)
        out[e] = (
            (
                predict(model, x.astype(float), params[e].astype(float))
                - y[e].astype(float)
            )
            ** 2
        ).sum(-1)
    return out


def same(a, b):
    return all(np.array_equal(u, v, equal_nan=True) for u, v in zip(a, b))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--batch", type=int, default=100_000)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument(
        "--threads",
        default="1,0",
        help="comma list: 1 serial, 0 GCD all cores, k>1 k std::threads",
    )
    ap.add_argument("--models", default="gaussian,exponential")
    ap.add_argument(
        "--mlx", action="store_true", help="also time MLX GPU-resident inputs"
    )
    args = ap.parse_args()
    dll, lib = build()
    threads = [int(t) for t in args.threads.split(",")]
    print(
        f"CPU library {lib.name}; {os.cpu_count()} logical CPUs; batch {args.batch:,} x "
        f"{args.samples} samples, seed {args.seed}, max_iter {args.max_iter}, median of {args.reps}"
    )
    failures = []
    for model in args.models.split(","):
        x, y, p0 = demo(model, args.batch, args.samples, args.seed)
        truth = (
            np.random.default_rng(args.seed)
            .uniform(*BOUNDS[model], (args.batch, len(p0)))
            .astype("f")
        )
        assert np.abs(predict(model, x, truth) - y).max() < 0.1, (
            "truth reconstruction"
        )
        init = np.ascontiguousarray(np.broadcast_to(p0, (args.batch, len(p0))))
        lim = args.max_iter
        print(f"\n== {model} ({len(p0)} params) ==")

        # --- timing: identical arrays to both arms ---
        rows = {}
        ms, mn, gpu = timed(
            lambda: metal_fit(model, x, y, init, lim), args.reps
        )
        rows["Metal f32 (host in/out)"] = (ms, mn, gpu)
        if args.mlx:
            import mlx.core as mx

            from metalsci import mlx as msmlx

            data = [mx.array(a) for a in (x, y, init)]
            mx.eval(*data)

            def resident():
                r = msmlx.curve_fit(model, *data, max_iter=lim)
                mx.eval(r.params, r.rss, r.status, r.iterations)
                return r

            ms, mn, res = timed(resident, args.reps)
            rows["Metal f32 MLX-resident"] = (ms, mn, None)
            if not np.array_equal(np.array(res.params), gpu[0]):
                failures.append(
                    f"{model}: MLX resident params differ from host Metal"
                )
        cpu_runs = {}
        for t in threads:
            label = {1: "CPU f32 1 thread", 0: "CPU f32 GCD all cores"}.get(
                t, f"CPU f32 {t} threads"
            )
            ms, mn, out = timed(
                lambda: cpu_fit(dll, x, y, init, lim, t), args.reps
            )
            rows[label] = (ms, mn, out)
            cpu_runs[t] = out
        ms, mn, out = timed(
            lambda: cpu_fit(dll, x, y, init, lim, 0, exp_mode=1), args.reps
        )
        rows["CPU f32 GCD, libm exp"] = (ms, mn, out)
        ms, mn, ref = timed(
            lambda: cpu_fit(dll, x, y, init, lim, 0, dtype=np.float64),
            max(1, args.reps // 2),
        )
        rows["CPU f64 GCD (reference)"] = (ms, mn, ref)

        base = rows["Metal f32 (host in/out)"][0]
        print(
            f"{'arm':28s} {'median ms':>10s} {'min ms':>9s} {'Mfits/s':>8s} {'vs Metal':>9s}"
        )
        for k, (ms, mn, _) in rows.items():
            print(
                f"{k:28s} {ms * 1e3:10.2f} {mn * 1e3:9.2f} {args.batch / ms / 1e6:8.2f} {ms / base:8.2f}x"
            )

        # --- determinism: thread count must not change any bit; Metal repeatable ---
        outs = list(cpu_runs.values())
        if not all(same(outs[0], o) for o in outs[1:]):
            failures.append(f"{model}: CPU results depend on thread count")
        if not same(gpu, metal_fit(model, x, y, init, lim)):
            failures.append(f"{model}: Metal not run-to-run identical")

        # --- fit quality on identical inputs ---
        cpu = outs[0]
        ref_ok = ref[2] == 0
        r_ref = rss64(model, x, y, ref[0])
        print(
            f"{'quality':28s} {'conv':>8s} {'st1/2/3/4':>14s} {'med it':>6s} {'med RSS64':>10s} "
            f"{'p99 dRSS':>9s} {'max dRSS':>9s} {'max|dp| ref':>11s} {'RMSE truth':>10s}"
        )
        for name, (pp, _, st, it) in [
            ("Metal f32", gpu),
            ("CPU f32", cpu),
            ("CPU f64", ref),
        ]:
            ok = st == 0
            both = ok & ref_ok
            r = rss64(model, x, y, pp)
            excess = (r[both] - r_ref[both]) / r_ref[both]
            dp = np.abs(pp[both].astype(float) - ref[0][both]).max()
            rmse = np.sqrt(((pp[ok].astype(float) - truth[ok]) ** 2).mean(0))
            other = "/".join(str(int((st == c).sum())) for c in (1, 2, 3, 4))
            print(
                f"{name:28s} {ok.sum():8,d} {other:>14s} {np.median(it):6.0f} {np.median(r[ok]):10.6f} "
                f"{np.quantile(excess, 0.99):9.2e} {excess.max():9.2e} {dp:11.2e} "
                f"{np.array2string(rmse, precision=4)}"
            )
            if name != "CPU f64" and (
                ok.sum() < ref_ok.sum() - max(1, args.batch // 10000)
                or np.quantile(excess, 0.99) > 1e-4
            ):
                failures.append(
                    f"{model}: {name} fit quality below f64 reference"
                )
        both = (gpu[2] == 0) & (cpu[2] == 0)
        print(
            f"Metal vs CPU f32: same status {np.mean(gpu[2] == cpu[2]):.4%}, "
            f"max |dparam| {np.abs(gpu[0][both] - cpu[0][both]).max():.2e}, "
            f"bit-identical params {np.mean((gpu[0] == cpu[0]).all(1)):.2%}, "
            f"same iteration count {np.mean(gpu[3] == cpu[3]):.2%}"
        )
    if failures:
        print("\nFAIL:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(
        "\nPASS: deterministic CPU across thread counts, repeatable Metal, "
        "f32 arms match the f64 reference RSS"
    )


if __name__ == "__main__":
    main()

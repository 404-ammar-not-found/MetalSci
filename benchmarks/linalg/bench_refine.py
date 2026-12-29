"""Compare explicit Metal refinement against CPU LAPACK. Run with --plot."""

import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scipy.linalg import solve as scipy_solve
from scipy.linalg.blas import strsv
from scipy.linalg.lapack import dposv

import metalsci as ms
from metalsci.oracles import bwd_err, fwd_err, spd_with_cond


def accuracy(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    n = 256
    truth = np.random.default_rng(73).normal(size=n)
    print(
        "N=256    condition         f32     refined      LAPACK    backward    iters"
    )
    for p in range(1, 7):
        a, cond = spd_with_cond(n, 10.0**p, 17)
        b = a @ truth
        ref = scipy_solve(a, b, assume_a="pos")
        plain = ms.solve(a, b, device="gpu", precision="f32")
        x, info = ms.solve(a, b, device="gpu", return_info=True)
        if info.device != "gpu" or not info.converged:
            raise RuntimeError(info)
        row = dict(
            condition=cond,
            f32=fwd_err(plain, truth),
            refined=fwd_err(x, truth),
            lapack=fwd_err(ref, truth),
            backward=bwd_err(a, x, b),
            iters=info.iters,
        )
        print(
            f"{cond:18.3e}"
            + "".join(
                f"{row[k]:12.3e}"
                for k in ("f32", "refined", "lapack", "backward")
            )
            + f"{info.iters:9}"
        )
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "refine_accuracy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7.6, 4.6), constrained_layout=True)
    for key, name in [
        ("f32", "Metal f32"),
        ("refined", "Metal refinement"),
        ("lapack", "LAPACK f64"),
    ]:
        ax.loglog(
            [r["condition"] for r in rows],
            [r[key] for r in rows],
            "o-",
            label=name,
        )
    ax.set(
        title="SPD solves · N=256",
        xlabel="Condition number (2-norm)",
        ylabel="Relative forward error (∞-norm)",
    )
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.savefig(out / "refine_accuracy.png", dpi=160)
    plt.close(fig)


def timing(reps):
    print("Best elapsed ms, host operands. factor = native GPU Cholesky only")
    print(
        "trsv* = isolated BLAS pair x (1 + iterations), estimate, not instrumented time"
    )
    print(
        "     N    scipy.pos      dposv   ms.cpu    ms.gpu    factor   trsv*    auto   iters"
    )
    for n in [512, 1024, 2048, 4096, 8192]:
        # Symmetric, strictly diagonally dominant; no QR/SVD in this timing sweep.
        rng = np.random.default_rng(n)
        a = rng.uniform(-0.5 / n, 0.5 / n, size=(n, n))
        a = a + a.T
        a.flat[:: n + 1] += 2
        b = rng.normal(size=n)

        def best(fn):
            fn()
            samples = []
            for _ in range(reps):
                t = time.perf_counter()
                result = fn()
                samples.append(((time.perf_counter() - t) * 1000, result))
            return min(samples, key=lambda s: s[0])

        scipy_ms, ref = best(lambda: scipy_solve(a, b, assume_a="pos"))

        # Both LAPACK paths include conversion of C-order input to Fortran order.
        def direct():
            _, x, status = dposv(a, b, lower=True)
            if status:
                raise RuntimeError(status)
            return x

        lapack_ms, _ = best(direct)
        cpu_ms, (_, cpu) = best(
            lambda: ms.solve(a, b, device="cpu", return_info=True)
        )
        gpu_ms, (x, info) = best(
            lambda: ms.solve(a, b, device="gpu", return_info=True)
        )
        if (
            cpu.device != "cpu"
            or info.device != "gpu"
            or not info.converged
            or fwd_err(x, ref) > 1e-11
        ):
            raise RuntimeError((cpu, info))
        # Estimate the triangular portion separately. Use a
        # preallocated dense lower factor with the same shape, not host copies.
        lower = np.array(a, order="F", dtype=np.float32)
        rhs = b.astype(np.float32)

        def correction():
            y = strsv(lower, rhs, lower=1)
            return strsv(lower, y, lower=1, trans=1, overwrite_x=1)

        pair_ms, _ = best(correction)
        total_trsv = pair_ms * (1 + info.iters)
        lower = None  # release the dense factor before the next size
        auto = "gpu" if ms.routing.prefer_gpu_refine(n) else "cpu"
        print(
            f"{n:6} {scipy_ms:11.3f} {lapack_ms:10.3f} {cpu_ms:8.3f} {gpu_ms:9.3f}"
            f" {info.factor_ms:9.3f} {total_trsv:7.3f} {auto:>7} {info.iters:7}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot", action="store_true", help="write accuracy plot and CSV"
    )
    parser.add_argument(
        "--accuracy-only", action="store_true", help="skip timing"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs/images",
    )
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.plot or args.accuracy_only:
        accuracy(args.out)
    if not args.accuracy_only:
        timing(args.reps)

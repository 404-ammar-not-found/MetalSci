"""Fit measured peaks or decays from an NPZ, or run a reproducible demo.

    python examples/scientific/fit_curves.py --batch 100000 --output fits.npz --plot fits.png
    python examples/scientific/fit_curves.py --input traces.npz --model exponential --output rates.npz

Input: x[samples], y[..., samples], optional initial[..., parameters] (broadcastable).
Output: params, rss, status, iterations, converged and model. Check converged
before using any parameter. The plot shows four example traces, not the whole batch.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from metalsci import optimize


def predict(model, x, params):
    a, t, *rest = np.moveaxis(params[..., None], -2, 0)
    if model == "gaussian":
        sigma, offset = rest
        return a * np.exp(-0.5 * ((x - t) / sigma) ** 2) + offset
    return a * np.exp(-x / t) + rest[0]


def demo(model, batch, samples=64, seed=42):
    rng = np.random.default_rng(seed)
    if model == "gaussian":
        x = np.linspace(-4, 4, samples, dtype="f")
        low, high, start = (
            [0.7, -0.65, 0.5, -0.1],
            [1.5, 0.65, 1.25, 0.1],
            [1, 0, 1, 0],
        )
    else:
        x = np.linspace(0, 5, samples, dtype="f")
        low, high, start = [0.7, 0.5, -0.1], [1.5, 1.25, 0.1], [1, 1, 0]
    truth = rng.uniform(low, high, (batch, len(start))).astype("f")
    y = predict(model, x, truth)
    y += 0.01 * rng.standard_normal(y.shape, dtype="f")
    return x, y, np.array(start, dtype="f")


def plot(path, model, x, y, result):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 5), layout="constrained")
    rows = y.reshape(-1, len(x))
    params = result.params.reshape(len(rows), -1)
    grid = np.linspace(x.min(), x.max(), 300)
    for i, ax in enumerate(axes.flat):
        if i >= len(rows):
            ax.set_visible(False)
            continue
        ax.scatter(x, rows[i], color="#286996", s=10, label="Samples")
        if result.converged.flat[i]:
            ax.plot(
                grid,
                predict(model, grid, params[i]),
                color="#e06528",
                label="Fit",
            )
        ax.set_title(f"Curve {i} · status {result.status.flat[i]}")
    axes[0, 0].legend()
    fig.savefig(path, dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["gaussian", "exponential"], default="gaussian"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path)
    source.add_argument("--batch", type=int, default=10000)
    parser.add_argument(
        "--auto",
        action="store_true",
        help="estimate starting parameters from data",
    )
    parser.add_argument(
        "--precision", choices=["f32", "refined", "f64"], default="f32"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            x, y, initial = data["x"], data["y"], data.get("initial")
    else:
        x, y, initial = demo(args.model, args.batch)
    start = time.perf_counter()
    result = optimize.curve_fit(
        args.model,
        x,
        y,
        None if args.auto else initial,
        precision=args.precision,
    )
    elapsed = time.perf_counter() - start
    print(
        f"{result.backend}: {result.converged.sum():,}/{result.status.size:,} converged in {elapsed * 1e3:.2f} ms"
    )
    codes, counts = np.unique(result.status, return_counts=True)
    print("Status counts:", dict(zip(codes.tolist(), counts.tolist())))
    if args.output:
        np.savez(
            args.output,
            model=args.model,
            converged=result.converged,
            **{k: v for k, v in vars(result).items() if v is not None},
        )
    if args.plot:
        plot(args.plot, args.model, x, y, result)
    return 0 if result.converged.all() else 1


if __name__ == "__main__":
    raise SystemExit(main())

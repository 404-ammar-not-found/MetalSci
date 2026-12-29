"""Warmed resident float32 GEMM, including output allocation and completion."""

import argparse
import sys
from pathlib import Path

import numpy as np

import metalsci as ms
from metalsci._capi.matmul import matmul_cpu

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def compare(n, reps):
    a, b = np.random.default_rng(17).standard_normal((2, n, n), dtype="f")
    reference = a.astype(float) @ b.astype(float)
    x, y = ms.tensor(a), ms.tensor(b)
    calls = {
        "NumPy": lambda: a @ b,
        "MetalSci MPS": lambda: x @ y,
        "Accelerate": lambda: matmul_cpu(a, b),
    }
    try:
        from scipy.linalg.blas import sgemm
    except ImportError:
        print("skip SciPy: not installed")
    else:
        left, right = np.asfortranarray(a), np.asfortranarray(b)
        calls["SciPy BLAS"] = lambda: sgemm(1.0, left, right)
    try:
        import torch
    except ImportError:
        print("skip PyTorch: not installed")
    else:
        if torch.backends.mps.is_available():
            ta, tb = (
                torch.tensor(a, device="mps"),
                torch.tensor(b, device="mps"),
            )

            def torch_call():
                out = ta @ tb
                torch.mps.synchronize()
                return out

            calls["PyTorch MPS"] = torch_call
        else:
            print("skip PyTorch: MPS unavailable")
    try:
        import jax
    except ImportError:
        print("skip JAX: not installed")
    else:
        cpu = jax.devices("cpu")[0]
        ja, jb = jax.device_put(a, cpu), jax.device_put(b, cpu)
        product = jax.jit(lambda u, v: u @ v)
        calls["JAX CPU"] = lambda: product(ja, jb).block_until_ready()
    try:
        import mlx.core as mx
    except ImportError:
        print("skip MLX: not installed")
    else:
        ma, mb = mx.array(a), mx.array(b)

        def mlx_call():
            with mx.stream(mx.gpu):
                out = ma @ mb
                mx.eval(out)
                return out

        calls["MLX GPU"] = mlx_call
    for name, call in calls.items():
        value = call()
        if name == "PyTorch MPS":
            value = value.cpu().numpy()
        if isinstance(value, ms.Tensor):
            value = value.numpy()
        actual = np.asarray(value)
        if (
            actual.dtype != np.float32
            or not ms.testing.relative_error(actual, reference) < 1e-5
        ):
            raise AssertionError(f"{name} failed float32 reference")
    print(ms.device_name(), n, reps)
    for name, row in measure(calls, reps).items():
        print(f"{name:14} {row['median_us']:.2f} ± {row['mad_us']:.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    if args.size < 1 or args.reps < 3:
        parser.error("positive size and at least three repetitions required")
    compare(args.size, args.reps)

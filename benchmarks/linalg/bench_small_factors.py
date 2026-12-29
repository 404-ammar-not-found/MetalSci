"""Compare small symmetric eigensystems or thin SVD, including completed host boundaries."""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def thin_svd(batch, m, n, reps):
    """Return both singular-vector factors, not only singular values."""
    a = np.random.default_rng(98).standard_normal(
        (batch, m, n), dtype=np.float32
    )
    x = ms.tensor(a)
    calls = {
        "numpy_host": lambda: np.linalg.svd(a, full_matrices=False),
        "resident": lambda: ms.linalg.batched_svd(x),
        "host_with_transfers": lambda: tuple(
            v.numpy() for v in ms.linalg.batched_svd(ms.tensor(a))
        ),
    }
    ref = a.astype("d")
    expected = np.linalg.svd(ref, compute_uv=False)
    errors = {}
    for name, fn in calls.items():
        u, s, vt = [
            np.asarray(t.numpy() if isinstance(t, ms.Tensor) else t, dtype="d")
            for t in fn()
        ]
        np.testing.assert_allclose(s, expected, atol=1e-5, rtol=2e-5)
        residual = np.max(np.abs((u * s[:, None, :]) @ vt - ref))
        left = np.max(np.abs(u.transpose(0, 2, 1) @ u - np.eye(n)))
        right = np.max(np.abs(vt @ vt.transpose(0, 2, 1) - np.eye(n)))
        if not np.all(np.array([residual, left, right]) < 2e-5):
            raise ArithmeticError(name)
        errors[name] = dict(
            residual=float(residual), orthogonality=float(max(left, right))
        )
    return dict(
        device=ms.device_name(),
        macos=platform.mac_ver()[0],
        batch=batch,
        m=m,
        n=n,
        reps=reps,
        errors=errors,
        timings=measure(calls, reps),
    )


def run(batch, n, reps):
    rng = np.random.default_rng(98)
    a = rng.standard_normal((batch, n, n), dtype=np.float32)
    a = (a + a.transpose(0, 2, 1)) * 0.5
    x = ms.tensor(a)
    calls = {
        "numpy_host": lambda: np.linalg.eigh(a),
        "resident": lambda: ms.linalg.batched_eigh(x),
        "host_with_transfers": lambda: tuple(
            v.numpy() for v in ms.linalg.batched_eigh(ms.tensor(a))
        ),
    }
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        pass
    else:
        operand = jax.device_put(a, jax.devices("cpu")[0])
        solve = jax.jit(lambda x: jnp.linalg.eigh(x, symmetrize_input=False))
        calls["jax_cpu_jit"] = lambda: jax.block_until_ready(solve(operand))
    ref = a.astype("d")
    expected = np.linalg.eigvalsh(ref)
    errors = {}
    for name, fn in calls.items():
        w, q = [
            np.asarray(t.numpy() if isinstance(t, ms.Tensor) else t, dtype="d")
            for t in fn()
        ]
        np.testing.assert_allclose(w, expected, atol=1e-5, rtol=2e-5)
        residual = np.max(np.abs(ref @ q - q * w[:, None, :]))
        orthogonality = np.max(np.abs(q.transpose(0, 2, 1) @ q - np.eye(n)))
        if not max(residual, orthogonality) < 2e-5:
            raise ArithmeticError(name)
        errors[name] = dict(
            residual=float(residual), orthogonality=float(orthogonality)
        )
    return dict(
        device=ms.device_name(),
        macos=platform.mac_ver()[0],
        batch=batch,
        n=n,
        reps=reps,
        errors=errors,
        timings=measure(calls, reps),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument(
        "--svd-rows",
        type=int,
        help="measure thin SVD with this many rows instead of eigh",
    )
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    if args.batch < 1 or args.reps < 1:
        parser.error("expected positive batch and sample count")
    if args.svd_rows is not None:
        if not 1 <= args.n <= args.svd_rows <= 16:
            parser.error("expected 1 <= n <= svd-rows <= 16")
        result = thin_svd(args.batch, args.svd_rows, args.n, args.reps)
    else:
        if not 2 <= args.n <= 8:
            parser.error("expected 2 <= n <= 8")
        result = run(args.batch, args.n, args.reps)
    print(json.dumps(result, indent=2))

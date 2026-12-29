"""Explicit test-time downloads and shape-strict numerical comparisons."""

from __future__ import annotations

import numpy as np

from ._core.tensor import Tensor
from ._core.views import StridedView

__all__ = (
    "assert_close",
    "assert_same_bits",
    "relative_error",
    "assert_ulp",
    "backward_error",
)


def _pair(actual, expected):
    a, b = (
        x.numpy() if isinstance(x, (Tensor, StridedView)) else np.asarray(x)
        for x in (actual, expected)
    )
    if a.shape != b.shape:
        raise AssertionError(f"shape mismatch: {a.shape} != {b.shape}")
    return a, b


def assert_close(
    actual, expected, *, rtol: float, atol: float, equal_nan: bool = False
) -> None:
    """Download Tensor operands and compare without broadcasting or implicit tolerances."""
    a, b = _pair(actual, expected)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


def assert_same_bits(actual, expected) -> None:
    """Compare dtype, shape and C-order bytes, including NaN payloads and signed zeros."""
    a, b = _pair(actual, expected)
    if a.dtype.hasobject or a.dtype != b.dtype:
        raise AssertionError(
            f"expected matching non-object dtypes, got {a.dtype} and {b.dtype}"
        )
    np.testing.assert_array_equal(a.ravel().view("u1"), b.ravel().view("u1"))


def assert_ulp(actual, expected, *, maxulp: int = 1) -> None:
    """Compare finite float32 arrays in representable steps, treating signed zeros as equal."""
    a, b = _pair(actual, expected)
    if (
        a.dtype != np.float32
        or b.dtype != np.float32
        or not (np.isfinite(a).all() and np.isfinite(b).all())
    ):
        raise ValueError("ULP comparison requires finite float32 operands")
    if not isinstance(maxulp, (int, np.integer)) or maxulp < 0:
        raise ValueError("maxulp must be a nonnegative integer")

    def ordered(x):
        magnitude = np.abs(x).view(np.uint32).astype(np.int64)
        return np.where(np.signbit(x), -magnitude, magnitude)

    distance = np.abs(ordered(a) - ordered(b))
    if np.any(distance > maxulp):
        raise AssertionError(
            f"maximum distance {distance.max()} ULP exceeds {maxulp}"
        )


def backward_error(a, x, b) -> float:
    """Download and evaluate normwise infinity backward error for Ax=b in host float64."""
    arrays = [
        t.numpy() if isinstance(t, (Tensor, StridedView)) else np.asarray(t)
        for t in (a, x, b)
    ]
    if any(
        t.dtype.kind not in "fiu" or not t.size or not np.isfinite(t).all()
        for t in arrays
    ):
        raise ValueError("expected finite real data")
    matrix, solution, rhs = (t.astype(float) for t in arrays)
    if (
        matrix.shape != (rhs.size, solution.size)
        or solution.ndim != 1
        or rhs.ndim != 1
    ):
        raise ValueError("expected A[m,n], x[n], b[m]")
    residual = np.linalg.norm(rhs - matrix @ solution, np.inf)
    scale = np.linalg.norm(matrix, np.inf) * np.linalg.norm(
        solution, np.inf
    ) + np.linalg.norm(rhs, np.inf)
    if not np.isfinite(scale) or not np.isfinite(residual):
        raise ValueError("float64 diagnostic overflow")
    return float(residual / scale) if scale else 0.0


def relative_error(actual, expected) -> float:
    """Max absolute error / max reference magnitude for finite real data, in float64."""
    a, b = _pair(actual, expected)
    if not a.size or any(x.dtype.kind not in "fiu" for x in (a, b)):
        raise ValueError("expected nonempty real arrays")
    a, b = a.astype(float), b.astype(float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("expected finite inputs")
    scale = float(np.max(np.abs(b)))
    error = float(np.max(np.abs(a - b)))
    return error / scale if scale else (float("inf") if error else 0.0)

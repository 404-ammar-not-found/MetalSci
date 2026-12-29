"""Resident float32 dense operations, separate from the host float64 solve policy."""

from __future__ import annotations

from collections.abc import Callable
from operator import index

from .._capi import tensor as native
from .._core.specs import NORM, TRI
from .._core.tensor import Tensor, prepare_output
from ..errors import ShapeError


def norm(
    x: Tensor, *, parallel: bool = False, out: Tensor | None = None
) -> Tensor:
    """Scaled Euclidean (flattened Frobenius) norm in a one-element Tensor."""
    source = x._buffer()
    result, target = prepare_output((1,), out, source)
    native.single(
        NORM.opcode, source, None, target, flags=4 * int(bool(parallel))
    )
    return result


def solve_triangular(
    a: Tensor,
    b: Tensor,
    *,
    upper: bool = False,
    transpose: bool = False,
    parallel: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Solve a nonsingular triangular system, vector or column-stacked right hand sides."""
    if (
        a.ndim != 2
        or a.shape[0] != a.shape[1]
        or b.ndim not in (1, 2)
        or b.shape[0] != a.shape[0]
    ):
        raise ShapeError("expected square A and b[n] or b[n,k]")
    matrix, rhs = a._buffer(), b._buffer()
    result, target = prepare_output(b.shape, out, matrix, rhs)
    native.single(
        TRI.opcode,
        matrix,
        rhs,
        target,
        left=(a.shape[0], b.size // a.shape[0]),
        flags=int(bool(upper))
        + 2 * int(bool(transpose))
        + 4 * int(bool(parallel)),
    )
    return result


def residual(
    a: Tensor,
    x: Tensor,
    b: Tensor,
    *,
    parallel: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Return b-Ax for a square matrix and vectors, rounding after multi-limb accumulation."""
    if x.ndim != 1 or a.shape != (x.size, x.size) or b.shape != x.shape:
        raise ShapeError("expected A[n,n], x[n] and b[n]")
    left, right, rhs = a._buffer(), x._buffer(), b._buffer()
    result, target = prepare_output(x.shape, out, left, right, rhs)
    native.residual(left, right, rhs, target, parallel)
    return result


def refine(
    a: Tensor, b: Tensor, steps: int, factor: Callable, parallel: bool
) -> Tensor:
    steps = index(steps)
    if not 0 <= steps <= 32 or b.ndim != 1 or a.shape != (b.size, b.size):
        raise ShapeError("expected SPD A[n,n], b[n] and 0..32 corrections")
    lower = factor(a)
    result = Tensor(b.shape)
    native.corrections(
        a._buffer(),
        lower._buffer(),
        b._buffer(),
        result._buffer(),
        steps,
        parallel,
    )
    return result

"""Resident float32 statistics and uniform-grid operations."""

from __future__ import annotations

from operator import index

from ._contracts import GraphOp
from .._capi import tensor as native
from .._validation import scalar
from ..errors import ShapeError
from .pointwise import div
from .specs import CONTRACTS, interpolation, moments, reduction
from .reductions import _reduce, mean
from .tensor import Tensor, prepare_output


def fir(x, taps, *, out=None):
    """Causal resident FIR with zero initial state and one output per input sample."""
    if not isinstance(x, Tensor):
        raise TypeError("expected a resident Tensor")
    return x.fir(taps, out=out)


def squared_sum(
    x: Tensor,
    axis: int,
    *,
    average: bool = False,
    parallel: bool = False,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Fuse square and compensated reduction without allocating the squares."""
    return _reduce(x, axis, keepdims, out, average, parallel, True)


def variance(
    x: Tensor,
    axis: int,
    *,
    ddof: int = 0,
    keepdims: bool = False,
    parallel: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Two-pass variance. Parallel mode changes summation order."""
    return _moments(x, axis, ddof, keepdims, False, parallel, out)


def std(
    x: Tensor,
    axis: int,
    *,
    ddof: int = 0,
    keepdims: bool = False,
    parallel: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Two-pass standard deviation with fused square root. Parallel mode changes summation order."""
    return _moments(x, axis, ddof, keepdims, True, parallel, out)


def _moments(x, axis, ddof, keepdims, root, parallel, out):
    from .empty import EmptyTensor

    if isinstance(x, EmptyTensor):
        return x.variance(axis, ddof=ddof, keepdims=keepdims, out=out)
    if not isinstance(x, Tensor):
        raise TypeError("expected float32 Tensor")
    plan = moments(x.shape, axis, ddof, keepdims, root, parallel)
    source = x._buffer()
    result, target = prepare_output(plan.shape, out, source)
    native.single(
        plan.opcode,
        source,
        None,
        target,
        left=plan.dimensions,
        flags=plan.flags,
    )
    return result


def covariance(
    x: Tensor, *, ddof: int = 1, out: Tensor | None = None
) -> Tensor:
    """Feature covariance for a matrix of observations (rows) and features (columns)."""
    ddof = index(ddof)
    if x.ndim != 2 or not 0 <= ddof < x.shape[0]:
        raise ShapeError(
            "expected observations by features with rows > ddof >= 0"
        )
    result, _ = prepare_output((x.shape[1],) * 2, out, x._buffer())
    centered = x - mean(x, 0, keepdims=True)
    return div(centered.view().T @ centered, x.shape[0] - ddof, out=result)


def trapezoid(
    y: Tensor,
    *,
    dx: float = 1.0,
    axis: int = -1,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Composite trapezoidal integral along a uniformly spaced axis of length >= 2."""
    axis = index(axis)
    if not -y.ndim <= axis < y.ndim or y.shape[axis] < 2:
        raise ShapeError("expected an axis with at least two samples")
    spacing = scalar(dx)
    _, shape, dims = reduction(y.shape, axis, keepdims)
    source = y._buffer()
    result, target = prepare_output(shape, out, source)
    native.single(
        CONTRACTS["trapezoid"].opcode,
        source,
        None,
        target,
        left=dims,
        scalar=spacing,
    )
    return result


def interp_grid(
    q: Tensor, x: Tensor, values: Tensor, *, out: Tensor | None = None
) -> Tensor:
    """Linear interpolation with clamped endpoints. Requires finite strictly increasing x."""
    if x.ndim != 1 or x.shape != values.shape:
        raise ShapeError("expected matching grid and sample vectors")
    query, knots, samples = q._buffer(), x._buffer(), values._buffer()
    result, target = prepare_output(q.shape, out, query, knots, samples)
    table = Tensor((x.size, 2))._buffer()
    native.graph(
        (native.Node * 2)(
            native.node(GraphOp.GRID_PACK, knots, samples, table),
            native.node(GraphOp.GRID_INTERP, table, query, target),
        )
    )
    return result


def interp(q: Tensor, values: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Linear interpolation at fractional sample indices with clamped endpoints."""
    op, table, query = interpolation(q, values)
    table, query = table._buffer(), query._buffer()
    result, target = prepare_output(q.shape, out, query, table)
    native.single(op, table, query, target)
    return result

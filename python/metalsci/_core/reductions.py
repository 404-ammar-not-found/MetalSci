"""Single-axis resident reductions, distinct from scalar reduction policies."""

from __future__ import annotations

from .specs import reduction, reduction_code

from .._capi import tensor as native
from .tensor import Tensor, prepare_output


def _reduce(
    a: Tensor,
    axis: int,
    keepdims: bool,
    out: Tensor | None,
    average: bool,
    parallel: bool,
    square: bool = False,
) -> Tensor:
    from .empty import EmptyTensor

    if isinstance(a, EmptyTensor):
        return (a.mean if average else a.sum)(axis, keepdims=keepdims, out=out)
    if not isinstance(a, Tensor):
        raise TypeError("expected a Tensor")
    _, shape, dims = reduction(a.shape, axis, keepdims)
    source = a._buffer()
    out, target = prepare_output(shape, out, source)
    if parallel or square:
        op, flags = reduction_code(average, parallel, square)
        native.single(op, source, None, target, left=dims, flags=flags)
    else:
        native.axis(source, target, *dims, average)
    return out


def sum_axis(
    a: Tensor,
    axis: int,
    *,
    parallel: bool = False,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Resident compensated sum. Reducing a vector returns a one-element tensor."""
    return _reduce(a, axis, keepdims, out, False, parallel)


def mean(
    a: Tensor,
    axis: int,
    *,
    parallel: bool = False,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Resident compensated sum divided by axis length, in float32."""
    return _reduce(a, axis, keepdims, out, True, parallel)

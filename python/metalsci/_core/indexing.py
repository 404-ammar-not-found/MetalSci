"""Dense GPU indexing. Index tensors use exactly representable float32 integers."""

from __future__ import annotations

import math
from operator import index

from .._capi import tensor as native
from ..errors import ShapeError
from .specs import CONTRACTS, reduction
from .tensor import Tensor, prepare_output


def _arg(op, x, axis, keepdims, out):
    _, shape, dims = reduction(x.shape, axis, keepdims)
    if dims[0] > 2**24:
        raise ShapeError("index axis exceeds float32 label range")
    source = x._buffer()
    result, target = prepare_output(shape, out, source)
    native.single(op, source, None, target, left=dims)
    return result


def argmin(
    x: Tensor,
    axis: int = -1,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Resident float32 index of the first minimum, or first NaN, along axis."""
    return _arg(CONTRACTS["argmin"].opcode, x, axis, keepdims, out)


def argmax(
    x: Tensor,
    axis: int = -1,
    *,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Resident float32 index of the first maximum, or first NaN, along axis."""
    return _arg(CONTRACTS["argmax"].opcode, x, axis, keepdims, out)


def _group(name, ids, values, bins, out, tiled):
    bins = index(bins)
    if ids.ndim != 1 or not 1 <= bins <= 2**24 or ids.size >= 2**32:
        raise ShapeError("expected vector labels and 1..2**24 groups")
    if values is None:
        if ids.size > 2**24:
            raise ShapeError("count exceeds exact float32 range")
        shape = (bins,)
    else:
        if values.shape[0] != ids.size or values.size >= 2**32:
            raise ShapeError("one label required per row")
        shape = (bins, *values.shape[1:])
    if math.prod(shape) >= 2**32:
        raise ShapeError("group result too large")
    labels = ids._buffer()
    source = None if values is None else values._buffer()
    result, target = prepare_output(shape, out, labels, source)
    spec = CONTRACTS[name]
    native.single(
        spec.opcode,
        labels,
        source,
        target,
        flags=spec.flags | (4 if tiled else 0),
    )
    return result


def histogram(
    ids: Tensor,
    bins: int,
    *,
    weights: Tensor | None = None,
    tiled: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Count integer labels in [0,bins), or sum vector weights. Ignore other labels."""
    if weights is not None and weights.ndim != 1:
        raise ShapeError("expected vector weights")
    return _group("histogram", ids, weights, bins, out, tiled)


def segment_sum(
    values: Tensor,
    ids: Tensor,
    segments: int,
    *,
    tiled: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Sum rows by unsorted integer ID; empty groups are zero. Ignore invalid labels."""
    return _group("segment_sum", ids, values, segments, out, tiled)


def scatter_add(
    ids: Tensor,
    values: Tensor,
    size: int,
    *,
    tiled: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Scatter rows into a zero-based sum, overwriting out. Ignore invalid labels."""
    return _group("scatter_add", ids, values, size, out, tiled)

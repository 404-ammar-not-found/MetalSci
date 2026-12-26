"""Shape manipulation via batched, bit-preserving row copies."""
from __future__ import annotations

import math
from operator import index
from typing import Sequence

from .._capi import tensor as native
from ..errors import ShapeError
from .creation import full
from .tensor import Tensor
from .views import StridedView


def _axis(axis: int, rank: int) -> int:
    axis = index(axis)
    if not -rank <= axis < rank:
        raise ShapeError('invalid axis')
    return axis % rank


def _copy(x: Tensor, out: Tensor, dim: int, start: int, target: int, width: int):
    stride = math.prod(x.shape[dim+1:])
    region = (x.shape[dim], out.shape[dim], width, start, target)
    return (12, x._buffer(), None, out._buffer(), dict(left=tuple(i*stride for i in region)))


def concatenate(xs: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Join dense tensors along an existing axis without downloading data."""
    if not xs:
        raise ShapeError('no tensors')
    shape = list(xs[0].shape)
    dim = _axis(axis, len(shape))
    for x in xs:
        if x.ndim != len(shape) or any(d != shape[i] for i, d in enumerate(x.shape) if i != dim):
            raise ShapeError('non-concatenated dimensions must agree')
        x._buffer()
    shape[dim] = sum(x.shape[dim] for x in xs)
    out = Tensor(shape)
    pos = 0
    copies = []
    for x in xs:
        copies.append(_copy(x, out, dim, 0, pos, x.shape[dim]))
        pos += x.shape[dim]
    native.arrays(copies)
    return out


def stack(xs: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Insert a new axis and stack equal-shaped dense inputs."""
    if not xs or any(x.shape != xs[0].shape for x in xs):
        raise ShapeError('expected equal shapes')
    dim = _axis(axis, xs[0].ndim+1)
    return concatenate([x.reshape(x.shape[:dim]+(1,)+x.shape[dim:]) for x in xs], dim)


def split(x: Tensor, sections: int, axis: int = 0) -> tuple[StridedView, ...]:
    """Split into equal nonempty zero-copy views."""
    dim = _axis(axis, x.ndim)
    sections = index(sections)
    if sections <= 0 or x.shape[dim] % sections:
        raise ShapeError('sections must divide the axis')
    width = x.shape[dim] // sections
    return tuple(x[(slice(None),)*dim + (slice(i, i+width),)] for i in range(0, x.shape[dim], width))


def take(x: Tensor, indices: Sequence[int], axis: int = 0) -> Tensor:
    """Gather one axis using explicit host integer indices, including repeats and negatives."""
    dim = _axis(axis, x.ndim)
    size = x.shape[dim]
    ids = tuple(map(index, indices))
    if not ids or any(not -size <= i < size for i in ids):
        raise IndexError('empty or out-of-range indices')
    shape = list(x.shape)
    shape[dim] = len(ids)
    out = Tensor(shape)
    native.arrays([_copy(x, out, dim, i % size, j, 1) for j, i in enumerate(ids)])
    return out


def pad(x: Tensor, widths: Sequence[tuple[int, int]], *, value: float = 0.) -> Tensor:
    """Constant padding, one (before, after) pair per dimension."""
    pairs = [(index(lo), index(hi)) for lo, hi in widths]
    if len(pairs) != x.ndim or any(min(pair) < 0 for pair in pairs):
        raise ShapeError('expected nonnegative padding per dimension')
    result = x
    for dim, (lo, hi) in enumerate(pairs):
        if lo or hi:
            shape = list(result.shape)
            width = shape[dim]
            shape[dim] += lo+hi
            out = full(shape, value)
            native.arrays([_copy(result, out, dim, 0, lo, width)])
            result = out
    return result if result is not x else x.view().contiguous()

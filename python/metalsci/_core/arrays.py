"""Shape manipulation via batched, bit-preserving row copies."""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import index
from typing import overload

import numpy as np

from .._capi import tensor as native
from .._capi.buffers import select_rows
from .._capi.planning import layout
from ..errors import ShapeError
from ._contracts import GraphOp
from .creation import full
from .empty import EmptyTensor
from .integer import IntTensor, integer_view
from .long import LongTensor
from .mask import BoolTensor
from .tensor import Tensor
from .views import StridedView


def _axis(axis: int, rank: int) -> int:
    axis = index(axis)
    if not -rank <= axis < rank:
        raise ShapeError("invalid axis")
    return axis % rank


def _copy(
    x: Tensor, out: Tensor, dim: int, start: int, target: int, width: int
):
    stride = math.prod(x.shape[dim + 1 :])
    region = (x.shape[dim], out.shape[dim], width, start, target)
    return (
        12,
        x._buffer(),
        None,
        out._buffer(),
        dict(left=tuple(i * stride for i in region)),
    )


@overload
def concatenate(xs: Sequence[Tensor], axis: int = 0) -> Tensor: ...
@overload
def concatenate(
    xs: Sequence[Tensor | EmptyTensor], axis: int = 0
) -> Tensor | EmptyTensor: ...
def concatenate(
    xs: Sequence[Tensor | EmptyTensor], axis: int = 0
) -> Tensor | EmptyTensor:
    """Join dense tensors along an existing axis without downloading data."""
    if not xs:
        raise ShapeError("no tensors")
    shape = list(xs[0].shape)
    dim = _axis(axis, len(shape))
    for x in xs:
        if x.ndim != len(shape) or any(
            d != shape[i] for i, d in enumerate(x.shape) if i != dim
        ):
            raise ShapeError("non-concatenated dimensions must agree")
        if isinstance(x, EmptyTensor):
            x._check()
            if x.dtype != np.float32:
                raise TypeError("concatenate requires float32 inputs")
        else:
            x._buffer()
    shape[dim] = sum(x.shape[dim] for x in xs)
    if 0 in shape:
        return EmptyTensor(shape)
    out = Tensor(shape)
    pos = 0
    copies = []
    for x in xs:
        if isinstance(x, EmptyTensor):
            continue
        copies.append(_copy(x, out, dim, 0, pos, x.shape[dim]))
        pos += x.shape[dim]
    native.arrays(copies)
    return out


def stack(xs: Sequence[Tensor], axis: int = 0) -> Tensor:
    """Insert a new axis and stack equal-shaped dense inputs."""
    if not xs or any(x.shape != xs[0].shape for x in xs):
        raise ShapeError("expected equal shapes")
    dim = _axis(axis, xs[0].ndim + 1)
    return concatenate(
        [x.reshape(x.shape[:dim] + (1,) + x.shape[dim:]) for x in xs], dim
    )


def split(x: Tensor, sections: int, axis: int = 0) -> tuple[StridedView, ...]:
    """Split into equal nonempty zero-copy views."""
    dim = _axis(axis, x.ndim)
    sections = index(sections)
    if sections <= 0 or x.shape[dim] % sections:
        raise ShapeError("sections must divide the axis")
    if isinstance(x, EmptyTensor) and not x.shape[dim]:
        return tuple(x.reshape(x.shape) for _ in range(sections))
    width = x.shape[dim] // sections
    return tuple(
        x[(slice(None),) * dim + (slice(i, i + width),)]
        for i in range(0, x.shape[dim], width)
    )


_INDEX_ARRAY = (IntTensor, list, np.ndarray)


def select(x, key):
    """Route reads and assignment positions through the same key interpretation."""
    if isinstance(key, tuple) and any(
        isinstance(k, _INDEX_ARRAY) for k in key
    ):
        return mixed(x, key)
    if isinstance(key, (BoolTensor, *_INDEX_ARRAY)):
        return advanced(x, key)
    if isinstance(x, Tensor):
        return x.view()[key]
    return integer_view(x, key)


def mixed(x, key):
    """Broadcast integer coordinates and add signed slice offsets on the GPU."""
    from .._capi.buffers import normalise_indices
    from .specs import broadcast

    if x.size >= 2**31 or x.ndim > 16:
        raise ShapeError("mixed selection exceeds signed indexing limits")
    missing = x.ndim - sum(k is not None and k is not Ellipsis for k in key)
    if missing < 0 or sum(k is Ellipsis for k in key) > 1:
        raise IndexError("too many indices or ellipses")
    # Scalar integers participate in placement of the broadcast block. Even
    # a zero-width ellipsis separates two non-adjacent advanced positions.
    positions = [
        i
        for i, k in enumerate(key)
        if k is not None and k is not Ellipsis and not isinstance(k, slice)
    ]
    adjacent = positions[-1] - positions[0] + 1 == len(positions)
    if not any(k is Ellipsis for k in key):
        key += (Ellipsis,)
    keys = [
        v
        for k in key
        for v in ((slice(None),) * missing if k is Ellipsis else (k,))
    ]
    axis = offset = 0
    basic, ranges, arrays = [], [], []
    insert = None
    block = (1,)
    for k in keys:
        if k is None:
            basic.append(1)
            continue
        width = x.shape[axis]
        axis += 1
        stride = math.prod(x.shape[axis:])
        if isinstance(k, slice):
            r = range(*k.indices(width))
            if not r:
                raise ShapeError("empty selection")
            ranges.append((len(basic), r, stride))
            basic.append(len(r))
            continue
        if insert is None:
            insert = len(basic) if adjacent else 0
        if isinstance(k, _INDEX_ARRAY):
            ids = (
                k
                if isinstance(k, IntTensor)
                else IntTensor.upload(k, device="gpu")
            )
            block = broadcast(block, ids.shape)
            arrays.append((ids, width, stride))
        else:
            if isinstance(k, (bool, np.bool_)):
                raise TypeError("boolean scalar indexing is unsupported")
            i = index(k)
            if not -width <= i < width:
                raise IndexError("index out of bounds")
            offset += (i % width) * stride
    pos = insert or 0
    rank = len(basic) + len(block)
    if rank > 16 or math.prod(basic) * math.prod(block) >= 2**32:
        raise ShapeError("selection exceeds layout limits")
    flat = offset
    for ids, width, stride in arrays:
        normal = IntTensor(ids.shape)
        normalise_indices(ids._live(), normal._live(), width)
        view = (
            (1,) * (pos + len(block) - ids.ndim)
            + ids.shape
            + (1,) * (len(basic) - pos)
        )
        flat = flat + normal.reshape(view) * stride
    for dim, r, stride in ranges:
        dim += len(block) if dim >= pos else 0
        layout = (1,) * dim + (len(r),) + (1,) * (rank - dim - 1)
        steps = np.fromiter(r, dtype=np.int32, count=len(r))
        flat = (
            flat
            + IntTensor.upload(steps, device="gpu").reshape(layout) * stride
        )
    return advanced(x.reshape((x.size,)), flat)


def _positions(shape):
    from .._capi.buffers import index_range

    if math.prod(shape) >= 2**31:
        raise ShapeError("selection exceeds signed indexing limits")
    result = IntTensor(shape)
    index_range(result._live())
    return result


def masked_select(x, mask, *, axis=0):
    """Compact consecutive axes starting at axis, leaving all other dimensions intact."""
    if not isinstance(x, (Tensor, IntTensor, LongTensor)) or not isinstance(
        mask, BoolTensor
    ):
        raise TypeError("expected a dense tensor and resident boolean mask")
    dim = _axis(axis, x.ndim)
    end = dim + len(mask.shape)
    if x.shape[dim:end] != mask.shape:
        raise ShapeError("mask dimensions do not match selected axes")
    x._live() if isinstance(x, (IntTensor, LongTensor)) else x._buffer()
    shape = x.shape[:dim] + (math.prod(mask.shape),) + x.shape[end:]
    try:
        ids = advanced(_positions(mask.shape), mask)
    except IndexError:
        return EmptyTensor(x.shape[:dim] + (0,) + x.shape[end:], x.dtype)
    return advanced(x.reshape(shape), ids, dim)


def assign(x, key, value):
    """Resolve destination offsets before the first write, including aliases."""
    from .._capi.buffers import assign_indices
    from .creation import tensor

    target = (
        x._live() if isinstance(x, (IntTensor, LongTensor)) else x._buffer()
    )
    grid = _positions(x.shape)
    if isinstance(key, BoolTensor):
        ids = masked_select(grid, key)
        if isinstance(ids, EmptyTensor):
            return
    else:
        ids = grid[key]
        if not isinstance(ids, IntTensor):
            ids = ids.contiguous()
    if not isinstance(value, type(x)):
        if (
            isinstance(value, (Tensor, IntTensor, LongTensor))
            or getattr(value, "device", None) == "gpu"
        ):
            raise TypeError("assignment requires matching dense dtype")
        value = tensor([value] if np.isscalar(value) else value, dtype=x.dtype)
    source = (
        value._live()
        if isinstance(value, (IntTensor, LongTensor))
        else value._buffer()
    )
    if value.size != 1 and value.shape != ids.shape:
        from .specs import broadcast

        if broadcast(value.shape, ids.shape) != ids.shape:
            raise ShapeError("assignment must broadcast to selection shape")
        rank = len(ids.shape)
        dims = (1,) * (rank - value.ndim) + value.shape
        strides = tuple(
            0 if d == 1 else math.prod(dims[i + 1 :])
            for i, d in enumerate(dims)
        )
        expanded = type(x)(ids.shape)
        dest = (
            expanded._live()
            if isinstance(x, (IntTensor, LongTensor))
            else expanded._buffer()
        )
        native.single(
            GraphOp.INTEGER_GATHER
            if isinstance(x, (IntTensor, LongTensor))
            else GraphOp.GATHER,
            source,
            None,
            dest,
            rank=rank,
            left=ids.shape,
            right=strides,
        )
        value, source = expanded, dest
    if source is target:
        # A gather snapshots all input bits before the first destination write.
        value = advanced(
            value.reshape((value.size,)), grid.reshape((grid.size,))
        )
        source = (
            value._live()
            if isinstance(value, (IntTensor, LongTensor))
            else value._buffer()
        )
    assign_indices(target, ids._live(), source)


def advanced(x, key, axis=0):
    """Dense one-axis gather or stable full-mask compaction."""
    dim = _axis(axis, x.ndim)
    if isinstance(key, BoolTensor):
        if key.shape != x.shape:
            raise ShapeError("mask must match the input shape")
        shape = None
    else:
        if not isinstance(key, IntTensor):
            key = IntTensor.upload(key, device="gpu")
        shape = x.shape[:dim] + key.shape + x.shape[dim + 1 :]
        if len(shape) > 16 or math.prod(shape) >= 2**32:
            raise ShapeError("selection exceeds layout limits")
    source = (
        x._live() if isinstance(x, (IntTensor, LongTensor)) else x._buffer()
    )
    storage, count = select_rows(
        source, key._live(), x.shape[dim], math.prod(x.shape[dim + 1 :])
    )
    result = object.__new__(type(x))
    result._shape, result._storage = shape or (count,), storage
    if isinstance(result, Tensor):
        result._layout = layout(storage, result.shape)
    return result


def take(
    x: Tensor, indices: Sequence[int] | IntTensor, axis: int = 0
) -> Tensor:
    """Gather one axis using host indices or a resident int32 index tensor."""
    if isinstance(indices, IntTensor):
        return advanced(x, indices, axis)
    dim = _axis(axis, x.ndim)
    size = x.shape[dim]
    ids = tuple(map(index, indices))
    if not ids or any(not -size <= i < size for i in ids):
        raise IndexError("empty or out-of-range indices")
    shape = list(x.shape)
    shape[dim] = len(ids)
    out = Tensor(shape)
    native.arrays(
        [_copy(x, out, dim, i % size, j, 1) for j, i in enumerate(ids)]
    )
    return out


@overload
def pad(
    x: Tensor, widths: Sequence[tuple[int, int]], *, value: float = 0.0
) -> Tensor: ...
@overload
def pad(
    x: EmptyTensor, widths: Sequence[tuple[int, int]], *, value: float = 0.0
) -> Tensor | EmptyTensor: ...
def pad(x, widths, *, value=0.0):
    """Constant padding, one (before, after) pair per dimension."""
    pairs = [(index(lo), index(hi)) for lo, hi in widths]
    if len(pairs) != x.ndim or any(min(pair) < 0 for pair in pairs):
        raise ShapeError("expected nonnegative padding per dimension")
    if isinstance(x, EmptyTensor):
        x._check()
        if x.dtype != np.float32:
            raise TypeError("pad requires float32 operands")
        dims = tuple(
            n + lo + hi for n, (lo, hi) in zip(x.shape, pairs, strict=True)
        )
        return full(dims, value, allow_zero=True)
    result = x
    for dim, (lo, hi) in enumerate(pairs):
        if lo or hi:
            shape = list(result.shape)
            width = shape[dim]
            shape[dim] += lo + hi
            out = full(shape, value)
            native.arrays([_copy(result, out, dim, 0, lo, width)])
            result = out
    return result if result is not x else x.view().contiguous()

"""Read-only element-strided layouts over a retained contiguous owner."""

from __future__ import annotations

from operator import index

import numpy as np

from ._contracts import GraphOp
from ..dtypes import float32, weak_scalar
from . import specs

from .._capi import tensor as native
from .._capi.planning import layout, binary
from ..errors import ShapeError
from .tensor import Tensor, prepare_output


def slice_layout(dims, steps, offset, key):
    """Basic indexing shared by float32 and int32 leases, in element units."""
    keys = key if isinstance(key, tuple) else (key,)
    missing = len(dims) - sum(
        k is not None and k is not Ellipsis for k in keys
    )
    if missing < 0 or sum(k is Ellipsis for k in keys) > 1:
        raise IndexError("too many indices or ellipses")
    if not any(k is Ellipsis for k in keys):
        keys += (Ellipsis,)
    shape, strides = [], []
    src = iter(zip(dims, steps, strict=True))
    for k in keys:
        if k is None:
            shape.append(1)
            strides.append(0)
            continue
        if k is Ellipsis:
            for _ in range(missing):
                n, stride = next(src)
                shape.append(n)
                strides.append(stride)
            continue
        n, stride = next(src)
        if isinstance(k, slice):
            start, stop, step = k.indices(n)
            count = len(range(start, stop, step))
            if count == 0:
                raise ShapeError("empty views are unsupported")
            shape.append(count)
            strides.append(stride * step if count > 1 else 0)
            offset += start * stride
        else:
            if isinstance(k, (bool, np.bool_)):
                raise TypeError("boolean indexing is not supported")
            i = index(k)
            if not -n <= i < n:
                raise IndexError("index out of bounds")
            offset += (i % n) * stride
    if len(shape) > 16:
        raise ShapeError("view rank exceeds 16")
    return tuple(shape or [1]), tuple(strides or [0]), offset


class StridedView:
    """Basic slices and permutations share storage. Materialization is explicit."""

    device = "gpu"
    dtype = float32
    __array_priority__ = 1000

    def __init__(self, x: Tensor):
        if x.ndim > 16 or x.size >= 2**32:
            raise ShapeError("views require rank <= 16 and uint32 counts")
        # A distinct closeable Python lease can share the immutable native layout.
        owner = object.__new__(Tensor)
        owner._storage = x._buffer()
        owner._layout = x._layout
        owner._shape = x.shape
        self._owner = owner

    @property
    def shape(self) -> tuple[int, ...]:
        return self._owner.shape

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(self._layout.strides)

    @property
    def _layout(self):
        value = self._owner._layout
        if value is None:
            self._owner._buffer()  # raise ClosedTensorError
        return value

    @property
    def _offset(self):
        return self._layout.offset

    def _derive(self, shape, strides, offset) -> StridedView:
        owner = object.__new__(Tensor)
        owner._storage = self._owner._buffer()
        owner._layout = layout(owner._storage, shape, strides, offset)
        assert owner._layout is not None
        owner._shape = tuple(owner._layout.shape)
        view = object.__new__(StridedView)
        view._owner = owner
        return view

    def __getitem__(self, key) -> StridedView:
        return self._derive(
            *slice_layout(self.shape, self.strides, self._offset, key)
        )

    def permute(self, *axes: int) -> StridedView:
        """Return a zero-copy permutation of all axes."""
        rank = len(self.shape)
        order = tuple(index(i) for i in axes)
        if (
            len(order) != rank
            or any(not -rank <= i < rank for i in order)
            or len({i % rank for i in order}) != rank
        ):
            raise ShapeError("expected a permutation")
        return self._derive(
            [self.shape[i] for i in order],
            [self.strides[i] for i in order],
            self._offset,
        )

    @property
    def T(self) -> StridedView:
        return self.permute(*reversed(range(len(self.shape))))

    def _compute(
        self,
        op: int,
        rhs=None,
        *,
        axis=None,
        keepdims=False,
        out=None,
        first=False,
    ) -> Tensor:
        view = self
        shape = self.shape
        if axis is not None:
            axis, shape, _ = specs.reduction(shape, axis, keepdims)
            view = self.permute(
                *(i for i in range(len(self.shape)) if i != axis), axis
            )
        source = view._owner._buffer()
        if isinstance(rhs, (Tensor, StridedView)):
            other = rhs.view() if isinstance(rhs, Tensor) else rhs
            shape = specs.broadcast(view.shape, other.shape, strided=True)
            right = other._owner._buffer()
            result, target = prepare_output(shape, out, source, right)
            binary(op, view._layout, other._layout, target)
            return result
        value = weak_scalar(rhs) if op < 6 else 0.0
        result, target = prepare_output(shape, out, source)
        native.arrays(
            [
                (
                    op,
                    source,
                    None,
                    target,
                    dict(
                        left=view.shape,
                        right=view.strides,
                        offset=view._offset,
                        rank=len(view.shape),
                        scalar=value,
                        flags=first,
                    ),
                )
            ]
        )
        return result

    def __matmul__(self, rhs):
        from ..linalg import matmul

        return matmul(self, rhs)

    def __add__(self, rhs):
        return self._compute(specs.POINTWISE["add"].opcode, rhs)

    def __radd__(self, lhs):
        from .pointwise import add

        return add(lhs, self)

    def __sub__(self, rhs):
        return self._compute(specs.POINTWISE["sub"].opcode, rhs)

    def __rsub__(self, lhs):
        from .pointwise import sub

        return sub(lhs, self)

    def __mul__(self, rhs):
        return self._compute(specs.POINTWISE["mul"].opcode, rhs)

    def __rmul__(self, lhs):
        from .pointwise import mul

        return mul(lhs, self)

    def __truediv__(self, rhs):
        return self._compute(specs.POINTWISE["div"].opcode, rhs)

    def __rtruediv__(self, lhs):
        from .pointwise import div

        return div(lhs, self)

    def __neg__(self):
        return self._compute(specs.POINTWISE["neg"].opcode)

    def sum(
        self, axis: int, *, keepdims: bool = False, out: Tensor | None = None
    ) -> Tensor:
        """Compensated axis sum directly over this layout."""
        return self._compute(10, axis=index(axis), keepdims=keepdims, out=out)

    def mean(
        self, axis: int, *, keepdims: bool = False, out: Tensor | None = None
    ) -> Tensor:
        """Compensated axis mean directly over this layout."""
        return self._compute(11, axis=index(axis), keepdims=keepdims, out=out)

    def contiguous(self, *, out: Tensor | None = None) -> Tensor:
        """Gather this layout into a distinct dense GPU buffer."""
        source = self._owner._buffer()
        result, target = prepare_output(self.shape, out, source)
        native.single(
            GraphOp.GATHER,
            source,
            None,
            target,
            rank=len(self.shape),
            left=self.shape,
            right=self.strides,
            offset=self._offset,
        )
        return result

    def numpy(self):
        """Explicitly gather and download only the selected elements."""
        return self.contiguous().numpy()

    def close(self) -> None:
        """Drop this view's reference without invalidating siblings."""
        self._owner.close()

    def __array__(self, dtype=None, copy=None):
        raise TypeError("use contiguous() or numpy() explicitly")

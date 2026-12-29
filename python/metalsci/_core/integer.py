"""Contiguous integer storage is isolated from float-only layout and graph entry points."""

import math
import operator

import numpy as np

from .._capi import tensor as native
from .._capi.buffers import IntStorage, LongStorage
from .._validation import dimensions
from ..dtypes import int32, int64
from ..errors import BackendError, ClosedTensorError, ShapeError
from ._contracts import GraphOp
from .specs import POINTWISE, broadcast, reduction
from .views import slice_layout


def _scalar(value):
    n = operator.index(value)
    if not -(1 << 31) <= n < 1 << 31:
        raise OverflowError("integer outside int32 range")
    return n


class IntTensor:
    """GPU int32 arithmetic with modular overflow. Use tensor(..., dtype=int32)."""

    __slots__ = ("_shape", "_storage")
    dtype = int32
    device = "gpu"

    def __init__(self, shape, *, device="gpu") -> None:
        if hasattr(self, "_storage"):
            raise RuntimeError("cannot rebind storage")
        if device != "gpu":
            raise BackendError("expected GPU storage")
        self._shape = dimensions(shape)
        if self.size >= 2**32:
            raise ShapeError("int32 indexing limit")
        self._storage: IntStorage | None = IntStorage(self.size)

    @property
    def size(self):
        return math.prod(self._shape)

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @classmethod
    def upload(cls, data, *, device):
        host = np.asarray(data)
        if host.dtype.kind not in "iu" or (
            host.size
            and (int(host.min()) < -(2**31) or int(host.max()) >= 2**31)
        ):
            raise TypeError("expected integers fitting int32")
        result = cls(host.shape, device=device)
        result._live().transfer(np.ascontiguousarray(host, dtype=int32), True)
        return result

    @classmethod
    def filled(cls, shape, value, *, device):
        result = cls(shape, device=device)
        result._live().apply(8, None, result._live(), _scalar(value), False)
        return result

    def _live(self):
        if self._storage is None:
            raise ClosedTensorError("closed integer tensor")
        return self._storage

    def numpy(self):
        """Copy to a new host array without float conversion."""
        host = np.empty(self.shape, dtype=int32)
        self._live().transfer(host, False)
        return host

    def reshape(self, shape):
        """Share contiguous int32 storage at a new positive shape."""
        dims = dimensions(shape)
        if math.prod(dims) != self.size:
            raise ShapeError("reshape changes element count")
        result = object.__new__(IntTensor)
        result._shape, result._storage = dims, self._live()
        return result

    def __setitem__(self, key, value):
        from .arrays import assign

        assign(self, key, value)

    def __getitem__(self, key):
        from .arrays import select

        return select(self, key)

    @property
    def T(self):
        return self[...].T

    def sum(self, axis=None, *, keepdims=False, out=None):
        """Resident modular int32 sum. A full reduction returns one GPU element."""
        if axis is None:
            shape = (1,) * self.ndim if keepdims else (1,)
            dims = (self.size, 1)
        else:
            _, shape, dims = reduction(self.shape, axis, keepdims)
        src = self._live()
        if out is None:
            out = IntTensor(shape)
        if (
            not isinstance(out, IntTensor)
            or out.shape != shape
            or out._live() is src
        ):
            raise ShapeError("expected disjoint int32 sum output")
        native.single(GraphOp.INTEGER_SUM, src, None, out._live(), left=dims)
        return out

    def _apply(self, op, other=None, out=None, first=False):
        from ..dtypes import _promote, float32, result_type
        from .empty import EmptyTensor
        from .long import LongTensor

        if op < 4 and (
            isinstance(other, EmptyTensor)
            or (_promote.get() and result_type(self, other) == float32)
        ):
            from .pointwise import _binary

            return (
                _binary(op, other, self, out)
                if first
                else _binary(op, self, other, out)
            )
        if op not in (0, 1, 2, 4, 5, 6, 7):
            raise TypeError("unsupported int32 operation")
        if isinstance(other, LongTensor) and op in (0, 1, 2) and out is None:
            from operator import add, mul, sub

            return other._apply((add, sub, mul)[op], self, not first)
        lhs = self._live()
        rhs = None
        scalar = 0
        shape = self.shape
        if isinstance(other, IntTensor):
            shape = broadcast(self.shape, other.shape)
            rhs = other._live()
        elif op < 6:
            scalar = _scalar(other)
        if out is None:
            out = IntTensor(shape)
        if (
            not isinstance(out, IntTensor)
            or out.shape != shape
            or out is self
            or out is other
        ):
            raise ShapeError(
                "expected disjoint int32 destination of matching shape"
            )
        if rhs is not None and other.shape != self.shape:
            lhs.broadcast(op, self.shape, other.shape, rhs, out._live())
        else:
            lhs.apply(op, rhs, out._live(), scalar, first)
        return out

    def __add__(self, other):
        return self._apply(POINTWISE["add"].opcode, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._apply(POINTWISE["sub"].opcode, other)

    def __rsub__(self, other):
        return self._apply(POINTWISE["sub"].opcode, other, first=True)

    def __mul__(self, other):
        return self._apply(POINTWISE["mul"].opcode, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._apply(3, other)

    def __rtruediv__(self, other):
        return self._apply(3, other, first=True)

    def __neg__(self):
        return self._apply(POINTWISE["neg"].opcode)

    def __abs__(self):
        return self._apply(POINTWISE["abs"].opcode)

    def __array__(self, dtype=None, copy=None):
        raise TypeError("download explicitly with .numpy()")

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release this reference to integer storage."""
        self._storage = None


def integer_view(self, key):
    if self.ndim > 16:
        raise ShapeError("view rank exceeds 16")
    strides = tuple(math.prod(self.shape[i + 1 :]) for i in range(self.ndim))
    return IntView(self._live(), *slice_layout(self.shape, strides, 0, key))


class IntView:
    """Read-only signed layout. Gather only when materialising or reducing."""

    device = "gpu"

    def __init__(self, storage, shape, strides, offset):
        self.dtype = int64 if isinstance(storage, LongStorage) else int32
        self._storage = storage
        self._shape, self._strides, self._offset = shape, strides, offset

    @property
    def shape(self):
        return self._shape

    @property
    def strides(self):
        return self._strides

    def _live(self):
        if self._storage is None:
            raise ClosedTensorError("closed integer view")
        return self._storage

    def __getitem__(self, key):
        return IntView(
            self._live(),
            *slice_layout(self.shape, self.strides, self._offset, key),
        )

    @property
    def T(self):
        return IntView(
            self._live(), self.shape[::-1], self.strides[::-1], self._offset
        )

    def contiguous(self):
        from .long import LongTensor

        result = (
            LongTensor(self.shape)
            if self.dtype == int64
            else IntTensor(self.shape)
        )
        native.single(
            GraphOp.INTEGER_GATHER,
            self._live(),
            None,
            result._live(),
            rank=len(self.shape),
            left=self.shape,
            right=self.strides,
            offset=self._offset,
        )
        return result

    def numpy(self):
        return self.contiguous().numpy()

    def __array__(self, dtype=None, copy=None):
        raise TypeError("download explicitly with .numpy()")

    def sum(self, axis=None, *, keepdims=False, out=None):
        from .long import LongTensor

        if (
            isinstance(out, (LongTensor, IntTensor))
            and out._live() is self._live()
        ):
            raise ShapeError("output aliases view")
        return self.contiguous().sum(axis, keepdims=keepdims, out=out)

    def close(self):
        self._storage = None

"""Dense signed 64-bit integers with modulo 2**64 arithmetic on Metal."""

import math
from operator import add, index, mul, sub, truediv

import numpy as np

from .._capi import tensor as native
from .._capi.buffers import LongStorage
from .._capi.planning import Expression
from .._validation import dimensions
from ..dtypes import int64
from ..errors import BackendError, ClosedTensorError, ShapeError
from ._contracts import GraphOp
from .integer import IntTensor
from .specs import broadcast, reduction


class LongTensor:
    """Exact resident int64 storage. Integer division is not defined."""

    dtype = int64
    device = "gpu"

    def __init__(self, shape, *, device="gpu") -> None:
        if device != "gpu":
            raise BackendError("expected GPU storage")
        self._shape = dimensions(shape)
        if self.size >= 2**32:
            raise ShapeError("uint32 indexing limit")
        self._storage: LongStorage | None = LongStorage(self.size)

    @property
    def shape(self):
        return self._shape

    @property
    def size(self):
        return math.prod(self.shape)

    @classmethod
    def upload(cls, data, *, device="gpu"):
        a = np.asarray(data)
        if a.dtype.kind not in "iu" or (a.size and int(a.max()) >= 2**63):
            raise TypeError("expected integers fitting int64")
        result = cls(a.shape, device=device)
        result._live().transfer(np.ascontiguousarray(a, dtype=int64), True)
        return result

    @classmethod
    def extend(cls, x: IntTensor):
        result = cls(x.shape)
        native.single(GraphOp.CONVERT, x._live(), None, result._live())
        return result

    def _live(self):
        if self._storage is None:
            raise ClosedTensorError("closed int64 tensor")
        return self._storage

    def numpy(self):
        """Download a copy as signed 64-bit integers."""
        host = np.empty(self.shape, dtype=int64)
        self._live().transfer(host, False)
        return host

    def __array__(self, dtype=None, copy=None):
        raise TypeError("download explicitly with .numpy()")

    def _apply(self, op, other, reverse=False, out=None):
        from ..dtypes import _promote, float32, result_type
        from .empty import EmptyTensor

        if isinstance(other, EmptyTensor):
            return other._binary(self, op is truediv)
        if _promote.get() and result_type(self, other) == float32:
            from .pointwise import _binary

            code = (add, sub, mul, truediv).index(op)
            return (
                _binary(code, other, self, out)
                if reverse
                else _binary(code, self, other, out)
            )
        if op is truediv:
            raise TypeError("integer division is not supported")
        if isinstance(other, IntTensor):
            other = LongTensor.extend(other)
        elif not isinstance(other, LongTensor):
            other = LongTensor.upload([index(other)])
        a, b = (other, self) if reverse else (self, other)
        shape = broadcast(a.shape, b.shape)
        result = LongTensor(shape) if out is None else out
        if (
            not isinstance(result, LongTensor)
            or result.shape != shape
            or (result._live() is a._live() or result._live() is b._live())
        ):
            raise ShapeError("expected disjoint int64 output")
        program = Expression(
            2, (0, 1, 9 + (add, sub, mul).index(op)), (0, 0, 0)
        )
        program.run(
            (a._live(), b._live()),
            result._live(),
            shape if a.shape != b.shape else None,
            (a.shape, b.shape),
        )
        return result

    def __add__(self, other):
        return self._apply(add, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._apply(sub, other)

    def __rsub__(self, other):
        return self._apply(sub, other, True)

    def __mul__(self, other):
        return self._apply(mul, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._apply(truediv, other)

    def __rtruediv__(self, other):
        return self._apply(truediv, other, True)

    @property
    def ndim(self):
        return len(self.shape)

    def reshape(self, shape):
        """Share storage under a positive shape of equal size."""
        dims = dimensions(shape)
        if math.prod(dims) != self.size:
            raise ShapeError("reshape changes element count")
        result = object.__new__(LongTensor)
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
        """Sum modulo 2⁶⁴ on Metal, optionally into disjoint storage."""
        if axis is None:
            shape = (1,) * len(self.shape) if keepdims else (1,)
            dims = self.size, 1
        else:
            _, shape, dims = reduction(self.shape, axis, keepdims)
        result = LongTensor(shape) if out is None else out
        if (
            not isinstance(result, LongTensor)
            or result.shape != shape
            or result._live() is self._live()
        ):
            raise ShapeError("expected disjoint int64 sum output")
        native.single(
            GraphOp.INTEGER_SUM, self._live(), None, result._live(), left=dims
        )
        return result

    def close(self):
        """Release this reference to resident storage."""
        self._storage = None

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

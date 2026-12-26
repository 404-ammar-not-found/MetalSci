"""Contiguous integer storage is isolated from float-only layout and graph entry points."""
import math
import operator
import numpy as np

from .._capi.buffers import IntStorage
from .._validation import dimensions
from ..dtypes import int32
from ..errors import BackendError, ClosedTensorError, ShapeError
from .specs import POINTWISE


def _scalar(value):
    n = operator.index(value)
    if not -(1 << 31) <= n < 1 << 31:
        raise OverflowError('integer outside int32 range')
    return n


class IntTensor:
    """GPU int32 arithmetic with modular overflow. Use tensor(..., dtype=int32)."""
    __slots__ = ('_shape', '_storage')
    dtype = int32
    device = 'gpu'

    def __init__(self, shape, *, device='gpu') -> None:
        if hasattr(self, '_storage'):
            raise RuntimeError('cannot rebind storage')
        if device != 'gpu':
            raise BackendError('expected GPU storage')
        self._shape = dimensions(shape)
        if self.size >= 2**32:
            raise ShapeError('int32 indexing limit')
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
        if host.dtype.kind not in 'iu' or (host.size and (int(host.min()) < -2**31 or int(host.max()) >= 2**31)):
            raise TypeError('expected integers fitting int32')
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
            raise ClosedTensorError('closed integer tensor')
        return self._storage

    def numpy(self):
        """Copy to a new host array without float conversion."""
        host = np.empty(self.shape, dtype=int32)
        self._live().transfer(host, False)
        return host

    def _apply(self, op, other=None, out=None, first=False):
        if op not in (0, 1, 2, 4, 5, 6, 7):
            raise TypeError('unsupported int32 operation')
        lhs = self._live()
        rhs = None
        scalar = 0
        if isinstance(other, IntTensor):
            if other.shape != self.shape:
                raise ShapeError('int32 operands require matching shapes')
            rhs = other._live()
        elif op < 6:
            scalar = _scalar(other)
        if out is None:
            out = IntTensor(self.shape)
        if not isinstance(out, IntTensor) or out.shape != self.shape or out is self or out is other:
            raise ShapeError('expected disjoint int32 destination of matching shape')
        lhs.apply(op, rhs, out._live(), scalar, first)
        return out

    def __add__(self, other):
        return self._apply(POINTWISE['add'].opcode, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._apply(POINTWISE['sub'].opcode, other)

    def __rsub__(self, other):
        return self._apply(POINTWISE['sub'].opcode, other, first=True)

    def __mul__(self, other):
        return self._apply(POINTWISE['mul'].opcode, other)

    __rmul__ = __mul__

    def __neg__(self):
        return self._apply(POINTWISE['neg'].opcode)

    def __abs__(self):
        return self._apply(POINTWISE['abs'].opcode)

    def __array__(self, dtype=None, copy=None):
        raise TypeError('download explicitly with .numpy()')

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Release this reference to integer storage."""
        self._storage = None

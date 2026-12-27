"""Explicit low-precision storage and opt-in float32 computation."""
from __future__ import annotations

import numpy as np

from .._capi import tensor as native
from .._capi.buffers import PackedStorage
from ..dtypes import PackedDType, float32
from ..errors import ClosedTensorError
from .integer import IntTensor
from .long import LongTensor
from .tensor import Tensor


class PackedTensor:
    """Resident 16-bit storage. Use astype to pack; operations widen on the GPU."""
    device = 'gpu'
    __slots__ = ('_shape', '_dtype', '_storage')

    def __init__(self, source: Tensor, dtype: PackedDType):
        if not isinstance(source, Tensor) or not isinstance(dtype, PackedDType):
            raise TypeError('expected float32 Tensor and packed dtype')
        self._shape = source.shape
        self._dtype = dtype
        self._storage: PackedStorage | None = PackedStorage(source.size, dtype is PackedDType.bfloat16)
        native.single(25, source._buffer(), None, self._storage)

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @classmethod
    def _empty_half(cls, shape, size, dtype=PackedDType.float16):
        result = object.__new__(cls)
        result._shape = shape
        result._dtype = dtype
        result._storage = PackedStorage(size, dtype is PackedDType.bfloat16)
        return result

    def _live(self):
        if self._storage is None:
            raise ClosedTensorError('closed packed tensor')
        return self._storage

    def float(self) -> Tensor:
        """Widen the stored values to resident float32."""
        storage = self._storage
        if storage is None:
            raise ClosedTensorError('closed packed tensor')
        result = Tensor(self.shape)
        native.single(25, storage, None, result._buffer())
        return result

    def sum(self, axis, *, keepdims=False, parallel=False, out=None):
        """Accumulate widened values in float32, returning a resident Tensor."""
        return self.float().sum(axis, keepdims=keepdims, parallel=parallel, out=out)

    def numpy(self):
        """Download widened float32 values, including for bfloat16."""
        return self.float().numpy()

    def __array__(self, dtype=None, copy=None):
        raise TypeError('download explicitly with .numpy()')

    def close(self):
        """Release packed storage."""
        self._storage = None

    def __enter__(self):
        if self._storage is None:
            raise ClosedTensorError('closed packed tensor')
        return self

    def __exit__(self, *exc):
        self.close()

    def __add__(self, other):
        return self.float() + _wide(other)

    __radd__ = __add__

    def __mul__(self, other):
        return self.float() * _wide(other)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self.float() - _wide(other)

    def __rsub__(self, other):
        return _wide(other) - self.float()

    def __rtruediv__(self, other):
        return _wide(other) / self.float()

    def __truediv__(self, other):
        return self.float() / _wide(other)

    def __matmul__(self, other):
        return self.float() @ _wide(other)


def _wide(x):
    return x.float() if isinstance(x, PackedTensor) else x


def astype(x: Tensor | IntTensor | LongTensor | PackedTensor, dtype):
    """Cast to ms.float16, ms.bfloat16 or ms.float32 without a host transfer."""
    if isinstance(x, PackedTensor):
        x = x.float()
    if isinstance(x, (IntTensor, LongTensor)):
        result = Tensor(x.shape)
        native.single(25, x._live(), None, result._buffer())
        x = result
    if not isinstance(x, Tensor):
        raise TypeError('expected resident numeric tensor')
    if isinstance(dtype, PackedDType):
        return PackedTensor(x, dtype)
    if dtype is None or np.dtype(dtype) != float32:
        raise TypeError('expected ms.float16, ms.bfloat16 or ms.float32')
    return x.reshape(x.shape)


def promote(*inputs: Tensor | IntTensor | LongTensor | PackedTensor) -> tuple[Tensor, ...]:
    """Explicitly promote operands to float32. Integers beyond 2**24 can round."""
    return tuple(astype(x, float32) for x in inputs)

"""Zero-sized layouts have no Metal allocation or launch."""

from __future__ import annotations

import math
from operator import index

import numpy as np

from .._validation import shape_tuple
from ..dtypes import (
    PackedDType,
    float32,
    int32,
    int64,
    require_storage,
    result_type,
)
from ..errors import ClosedTensorError, ShapeError


def _filled(shape, dtype, value, out):
    from .._capi.tensor import fill
    from .creation import full
    from .tensor import Tensor

    if out is None:
        return full(shape, value, dtype=dtype)
    if not isinstance(out, Tensor) or dtype != float32 or out.shape != shape:
        raise ShapeError("expected matching float32 destination")
    fill(out._buffer(), value)
    return out


class EmptyTensor:
    """Explicit zero-element layout; ordinary factories retain positive extents by default."""

    device = "gpu"
    size = 0
    __slots__ = ("_shape", "_dtype", "_closed")

    def __init__(self, shape, dtype=float32):
        dims = shape_tuple(shape)
        if (
            not 1 <= len(dims) <= 16
            or min(dims) != 0
            or math.prod(max(1, d) for d in dims) >= 2**32
        ):
            raise ShapeError(
                "expected a bounded shape with at least one zero dimension"
            )
        if not isinstance(dtype, PackedDType):
            dtype = (
                np.dtype(dtype)
                if np.dtype(dtype) in (int32, int64)
                else require_storage(dtype)
            )
        self._shape, self._dtype, self._closed = dims, dtype, False

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def ndim(self):
        return len(self.shape)

    def _check(self):
        if self._closed:
            raise ClosedTensorError("closed empty tensor")

    def numpy(self):
        """Create an independent empty host array, widening packed storage."""
        self._check()
        return np.empty(
            self.shape,
            dtype=self.dtype if self.dtype in (int32, int64) else float32,
        )

    def __array__(self, dtype=None, copy=None):
        raise TypeError("download explicitly with .numpy()")

    def reshape(self, *shape):
        """Return another empty layout; one unambiguous dimension may be inferred."""
        self._check()
        dims = shape_tuple(shape[0] if len(shape) == 1 else shape)
        if dims.count(-1) == 1 and all(d == -1 or d > 0 for d in dims):
            dims = tuple(0 if d == -1 else d for d in dims)
        return EmptyTensor(dims, self.dtype)

    def ravel(self):
        """Return a one-dimensional empty layout."""
        return self.reshape(0)

    def permute(self, *axes):
        """Reorder dimensions without allocating storage."""
        order = tuple(index(i) for i in axes)
        if any(not -self.ndim <= i < self.ndim for i in order) or sorted(
            i % self.ndim for i in order
        ) != list(range(self.ndim)):
            raise ShapeError("invalid permutation")
        return self.reshape(tuple(self.shape[i] for i in order))

    def _compare(self, other, op):
        from .mask import compare

        return compare(self, other, op)

    def __lt__(self, other):
        return self._compare(other, "<")

    def __le__(self, other):
        return self._compare(other, "<=")

    def __gt__(self, other):
        return self._compare(other, ">")

    def __ge__(self, other):
        return self._compare(other, ">=")

    def __getitem__(self, key):
        self._check()
        from .mask import BoolTensor

        if isinstance(key, BoolTensor):
            if self.shape != key.shape:
                raise ShapeError("mask must match the input shape")
            key._check()
            return self.ravel()
        # A zero-byte NumPy layout supplies the basic slice shape, never data.
        keys = key if isinstance(key, tuple) else (key,)
        if any(
            isinstance(k, (bool, np.bool_))
            or not (
                isinstance(k, (int, np.integer, slice))
                or k is None
                or k is Ellipsis
            )
            for k in keys
        ):
            raise TypeError("expected basic indexing")
        return self.reshape(self.numpy()[key].shape)

    def _destination(self, out):
        if out is None:
            return self
        if (
            not isinstance(out, EmptyTensor)
            or out.shape != self.shape
            or out.dtype != self.dtype
        ):
            raise ShapeError("expected matching empty output")
        out._check()
        return out

    def _binary(self, other, divide=False):
        self._check()
        if isinstance(other, EmptyTensor):
            other._check()
        elif getattr(other, "device", None) == "gpu":
            if hasattr(other, "_live"):
                other._live()
            elif hasattr(other, "_buffer"):
                other._buffer()
            else:
                raise TypeError("expected a dense numeric operand")
        dtype = result_type(self, other)
        if divide and dtype != float32:
            raise TypeError("integer division is unsupported")
        return EmptyTensor(
            np.broadcast_shapes(self.shape, getattr(other, "shape", ())), dtype
        )

    def __add__(self, other):
        return self._binary(other)

    __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __add__

    def __truediv__(self, other):
        return self._binary(other, True)

    __rtruediv__ = __truediv__

    def __neg__(self):
        return self.reshape(self.shape)

    __abs__ = __neg__

    @property
    def T(self):
        return self.reshape(self.shape[::-1])

    def __matmul__(self, other):
        return self._product(self, other)

    def __rmatmul__(self, other):
        return self._product(other, self)

    @staticmethod
    def _product(a, b, out=None):
        from .tensor import Tensor

        for t in (a, b):
            if not isinstance(t, (Tensor, EmptyTensor)) or t.dtype != float32:
                raise TypeError("expected float32 operands")
            t._check() if isinstance(t, EmptyTensor) else t._buffer()
        if (
            len(a.shape) not in (2, 3)
            or len(a.shape) != len(b.shape)
            or a.shape[:-2] != b.shape[:-2]
            or a.shape[-1] != b.shape[-2]
        ):
            raise ShapeError("incompatible matrix shapes")
        shape = a.shape[:-1] + b.shape[-1:]
        return (
            EmptyTensor(shape)._destination(out)
            if 0 in shape
            else _filled(shape, float32, 0.0, out)
        )

    def mean(self, axis, *, keepdims=False, parallel=False, out=None):
        """Reduce a single axis; a zero-width mean yields NaN."""
        from .specs import reduction

        self._check()
        _, shape, _ = reduction(self.shape, axis, keepdims)
        if 0 in shape:
            return EmptyTensor(shape)._destination(out)
        return _filled(shape, float32, float("nan"), out)

    def std(self, axis, *, ddof=0, keepdims=False, parallel=False, out=None):
        """Return the standard deviation layout or NaN for an empty sample."""
        return self.variance(
            axis, ddof=ddof, keepdims=keepdims, parallel=parallel, out=out
        )

    def variance(
        self, axis, *, ddof=0, keepdims=False, parallel=False, out=None
    ):
        """Return the variance layout or NaN for an empty sample."""
        from .specs import reduction

        _, _, dims = reduction(self.shape, axis, keepdims)
        if not 0 <= index(ddof) < max(1, dims[0]):
            raise ShapeError("invalid ddof")
        return self.mean(axis, keepdims=keepdims, out=out)

    def sum(self, axis=None, *, keepdims=False, parallel=False, out=None):
        """Return the additive identity, widening packed inputs like other sums."""
        self._check()
        dtype = self.dtype if self.dtype in (int32, int64) else float32
        if axis is None:
            if dtype == float32 and not keepdims and out is None:
                return 0.0
            shape = (1,) * self.ndim if keepdims else (1,)
        else:
            i = index(axis)
            if not -self.ndim <= i < self.ndim:
                raise ShapeError("invalid reduction axis")
            i %= self.ndim
            shape = self.shape[:i] + ((1,) if keepdims else ()) + self.shape[
                i + 1 :
            ] or (1,)
        return (
            EmptyTensor(shape, dtype)._destination(out)
            if 0 in shape
            else _filled(shape, dtype, 0, out)
        )

    def close(self):
        """Invalidate this layout without affecting derived layouts."""
        self._closed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()

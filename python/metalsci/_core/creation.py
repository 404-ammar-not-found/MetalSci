"""Explicit uploads and GPU-native tensor factories."""
from __future__ import annotations

from typing import SupportsIndex
from numpy.typing import ArrayLike

from .._capi import tensor as native
from .._validation import Scalar, Shape, real_array, scalar
from .tensor import Tensor
from ..dtypes import float32


def tensor(data: ArrayLike, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Copy real host data to a new GPU allocation, rounding to float32."""
    a = real_array(data, allow_bool=True)
    result = Tensor(a.shape, device=device, dtype=dtype)
    result._buffer().upload(a)
    return result


def empty(shape: Shape, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Allocate an uninitialized float32 output with no host upload."""
    return Tensor(shape, device=device, dtype=dtype)


def full(shape: Shape, value: Scalar, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Fill on the GPU without uploading a host array."""
    value = scalar(value)
    result = empty(shape, device=device, dtype=dtype)
    native.fill(result._buffer(), value)
    return result


def zeros(shape: Shape, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Allocate a zero-filled GPU tensor."""
    return full(shape, 0.0, device=device, dtype=dtype)


def ones(shape: Shape, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Allocate a GPU tensor of ones."""
    return full(shape, 1.0, device=device, dtype=dtype)


def eye(n: SupportsIndex, m: SupportsIndex | None = None, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Create a rectangular identity matrix on the GPU."""
    result = empty((n, n if m is None else m), device=device, dtype=dtype)
    native.fill(result._buffer(), 1.0, result.shape[1])
    return result

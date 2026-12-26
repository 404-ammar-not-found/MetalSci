"""Explicit uploads and GPU-native tensor factories."""
from __future__ import annotations

from typing import SupportsIndex, overload
from numpy.typing import ArrayLike

from .._capi import tensor as native
from .._validation import Scalar, Shape, real_array, scalar
from .tensor import Tensor
from ..dtypes import float32, int32
from .integer import IntTensor
import numpy as np


@overload
def tensor(data: ArrayLike, *, device: str = "gpu", dtype: type[np.int32] | np.dtype[np.int32]) -> IntTensor: ...
@overload
def tensor(data: ArrayLike, *, device: str = "gpu", dtype: type[np.float32] | np.dtype[np.float32] = float32) -> Tensor: ...
@overload
def tensor(data: ArrayLike, *, device: str = "gpu", dtype: str) -> Tensor | IntTensor: ...
def tensor(data: ArrayLike, *, device: str = "gpu", dtype=float32) -> Tensor | IntTensor:
    """Upload real data as float32, or exact in-range integers with dtype=int32."""
    if np.dtype(dtype) == int32:
        return IntTensor.upload(data, device=device)
    a = real_array(data, allow_bool=True)
    result = Tensor(a.shape, device=device, dtype=dtype)
    result._buffer().upload(a)
    return result


@overload
def empty(shape: Shape, *, device: str = "gpu", dtype: type[np.int32] | np.dtype[np.int32]) -> IntTensor: ...
@overload
def empty(shape: Shape, *, device: str = "gpu", dtype: type[np.float32] | np.dtype[np.float32] = float32) -> Tensor: ...
@overload
def empty(shape: Shape, *, device: str = "gpu", dtype: str) -> Tensor | IntTensor: ...
def empty(shape: Shape, *, device: str = "gpu", dtype=float32) -> Tensor | IntTensor:
    """Allocate uninitialized float32 or int32 GPU storage."""
    if np.dtype(dtype) == int32:
        return IntTensor(shape, device=device)
    return Tensor(shape, device=device, dtype=dtype)


@overload
def full(shape: Shape, value: Scalar, *, device: str = "gpu", dtype: type[np.int32] | np.dtype[np.int32]) -> IntTensor: ...
@overload
def full(shape: Shape, value: Scalar, *, device: str = "gpu", dtype: type[np.float32] | np.dtype[np.float32] = float32) -> Tensor: ...
@overload
def full(shape: Shape, value: Scalar, *, device: str = "gpu", dtype: str) -> Tensor | IntTensor: ...
def full(shape: Shape, value: Scalar, *, device: str = "gpu", dtype=float32) -> Tensor | IntTensor:
    """Fill on the GPU without uploading a host array."""
    if np.dtype(dtype) == int32:
        return IntTensor.filled(shape, value, device=device)
    value = scalar(value)
    result = empty(shape, device=device, dtype=dtype)
    assert isinstance(result, Tensor)
    native.fill(result._buffer(), value)
    return result


@overload
def zeros(shape: Shape, *, device: str = "gpu", dtype: type[np.int32] | np.dtype[np.int32]) -> IntTensor: ...
@overload
def zeros(shape: Shape, *, device: str = "gpu", dtype: type[np.float32] | np.dtype[np.float32] = float32) -> Tensor: ...
@overload
def zeros(shape: Shape, *, device: str = "gpu", dtype: str) -> Tensor | IntTensor: ...
def zeros(shape: Shape, *, device: str = "gpu", dtype=float32) -> Tensor | IntTensor:
    """Allocate a zero-filled GPU tensor."""
    return full(shape, 0, device=device, dtype=dtype)


@overload
def ones(shape: Shape, *, device: str = "gpu", dtype: type[np.int32] | np.dtype[np.int32]) -> IntTensor: ...
@overload
def ones(shape: Shape, *, device: str = "gpu", dtype: type[np.float32] | np.dtype[np.float32] = float32) -> Tensor: ...
@overload
def ones(shape: Shape, *, device: str = "gpu", dtype: str) -> Tensor | IntTensor: ...
def ones(shape: Shape, *, device: str = "gpu", dtype=float32) -> Tensor | IntTensor:
    """Allocate a GPU tensor of ones."""
    return full(shape, 1, device=device, dtype=dtype)


def eye(n: SupportsIndex, m: SupportsIndex | None = None, *, device: str = "gpu", dtype=float32) -> Tensor:
    """Create a rectangular identity matrix on the GPU."""
    if np.dtype(dtype) == int32:
        raise TypeError('eye requires float32')
    result = empty((n, n if m is None else m), device=device, dtype=dtype)
    assert isinstance(result, Tensor)
    native.fill(result._buffer(), 1.0, result.shape[1])
    return result

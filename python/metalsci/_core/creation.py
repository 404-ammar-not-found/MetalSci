"""Explicit uploads and GPU-native tensor factories."""

from __future__ import annotations

from typing import Literal, SupportsIndex, overload
import math
from .empty import EmptyTensor
from ..errors import BackendError, ShapeError
from .._validation import dimensions, shape_tuple
from numpy.typing import ArrayLike

from .._capi import tensor as native
from .._validation import Scalar, Shape, real_array, scalar
from .tensor import Tensor
from ..dtypes import float32, int32
from .integer import IntTensor
from .long import LongTensor
from operator import index
from .packed import PackedTensor
from ..dtypes import PackedDType
import numpy as np


def randn(*shape: int, seed: int | None = None) -> Tensor:
    """Generate float32 normal samples with a local NumPy generator and upload once."""
    return tensor(
        np.random.default_rng(seed).standard_normal(
            dimensions(shape), dtype=np.float32
        )
    )


@overload
def tensor(
    data: ArrayLike,
    *,
    device: str = "gpu",
    dtype: type[np.int64] | np.dtype[np.int64],
) -> LongTensor: ...
@overload
def tensor(
    data: ArrayLike, *, device: str = "gpu", dtype: PackedDType
) -> PackedTensor: ...
@overload
def tensor(
    data: ArrayLike,
    *,
    device: str = "gpu",
    dtype: type[np.int32] | np.dtype[np.int32],
) -> IntTensor: ...
@overload
def tensor(
    data: ArrayLike,
    *,
    device: str = "gpu",
    dtype: type[np.float32] | np.dtype[np.float32] = float32,
) -> Tensor: ...
@overload
def tensor(
    data: ArrayLike, *, device: str = "gpu", dtype: str
) -> Tensor | IntTensor: ...
def tensor(
    data: ArrayLike, *, device: str = "gpu", dtype=float32
) -> Tensor | IntTensor | LongTensor | PackedTensor:
    """Upload float32, int32 or int64, or pack through float32 with ms.float16 or ms.bfloat16."""
    if isinstance(dtype, PackedDType):
        return PackedTensor(tensor(data, device=device), dtype)
    if dtype is not int and np.dtype(dtype) == np.int64:
        return LongTensor.upload(data, device=device)
    if np.dtype(dtype) == int32:
        return IntTensor.upload(data, device=device)
    a = real_array(data, allow_bool=True)
    result = Tensor(a.shape, device=device, dtype=dtype)
    result._buffer().upload(a)
    return result


@overload
def empty(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.int64] | np.dtype[np.int64],
) -> LongTensor: ...
@overload
def empty(
    shape: Shape, *, device: str = "gpu", dtype: PackedDType
) -> PackedTensor: ...
@overload
def empty(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: Literal[True],
) -> Tensor | IntTensor | LongTensor | EmptyTensor | PackedTensor: ...
@overload
def empty(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.int32] | np.dtype[np.int32],
) -> IntTensor: ...
@overload
def empty(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.float32] | np.dtype[np.float32] = float32,
) -> Tensor: ...
@overload
def empty(
    shape: Shape, *, device: str = "gpu", dtype: str
) -> Tensor | IntTensor: ...
def empty(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: bool = False,
) -> Tensor | IntTensor | LongTensor | EmptyTensor | PackedTensor:
    """Allocate dense GPU storage. With allow_zero=True zero extents produce an EmptyTensor."""
    if allow_zero:
        shape = shape_tuple(shape)
        if 0 in shape:
            if device != "gpu":
                raise BackendError("expected GPU storage")
            return EmptyTensor(shape, dtype)
    if isinstance(dtype, PackedDType):
        if device != "gpu":
            raise BackendError("expected GPU storage")
        dims = dimensions(shape)
        if math.prod(dims) >= 2**32:
            raise ShapeError("packed indexing limit")
        return PackedTensor._empty_half(dims, math.prod(dims), dtype)
    if dtype is not int and np.dtype(dtype) == np.int64:
        return LongTensor(shape, device=device)
    if np.dtype(dtype) == int32:
        return IntTensor(shape, device=device)
    return Tensor(shape, device=device, dtype=dtype)


@overload
def full(
    shape: Shape,
    value: Scalar,
    *,
    device: str = "gpu",
    dtype: type[np.int64] | np.dtype[np.int64],
) -> LongTensor: ...
@overload
def full(
    shape: Shape, value: Scalar, *, device: str = "gpu", dtype: PackedDType
) -> PackedTensor: ...
@overload
def full(
    shape: Shape,
    value: Scalar,
    *,
    device: str = "gpu",
    dtype: type[np.int32] | np.dtype[np.int32],
) -> IntTensor: ...
@overload
def full(
    shape: Shape,
    value: Scalar,
    *,
    device: str = "gpu",
    dtype: type[np.float32] | np.dtype[np.float32] = float32,
) -> Tensor: ...
@overload
def full(
    shape: Shape, value: Scalar, *, device: str = "gpu", dtype: str
) -> Tensor | IntTensor: ...
@overload
def full(
    shape: Shape,
    value: Scalar,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: Literal[True],
) -> EmptyTensor | Tensor | IntTensor | LongTensor | PackedTensor: ...
def full(
    shape: Shape,
    value: Scalar,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: bool = False,
) -> EmptyTensor | Tensor | IntTensor | LongTensor | PackedTensor:
    """Fill GPU storage. Int64 uses one host upload. Zero extents require allow_zero=True."""
    if allow_zero:
        shape = shape_tuple(shape)
        if 0 in shape:
            layout = EmptyTensor(shape, dtype)
            if device != "gpu":
                raise BackendError("expected GPU storage")
            if layout.dtype in (int32, np.int64):
                if not isinstance(value, (int, np.integer)):
                    raise TypeError("expected integer fill value")
                info = np.iinfo(layout.dtype)
                if not info.min <= index(value) <= info.max:
                    raise OverflowError("integer outside storage range")
            else:
                scalar(value)
            return layout
    if isinstance(dtype, PackedDType):
        return PackedTensor(full(shape, value, device=device), dtype)
    if dtype is not int and np.dtype(dtype) == np.int64:
        if not isinstance(value, (int, np.integer)):
            raise TypeError("expected int64 fill value")
        return LongTensor.upload(
            np.full(dimensions(shape), index(value), dtype=np.int64),
            device=device,
        )
    if np.dtype(dtype) == int32:
        return IntTensor.filled(shape, value, device=device)
    value = scalar(value)
    result = empty(shape, device=device, dtype=dtype)
    assert isinstance(result, Tensor)
    native.fill(result._buffer(), value)
    return result


@overload
def zeros(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.int64] | np.dtype[np.int64],
) -> LongTensor: ...
@overload
def zeros(
    shape: Shape, *, device: str = "gpu", dtype: PackedDType
) -> PackedTensor: ...
@overload
def zeros(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.int32] | np.dtype[np.int32],
) -> IntTensor: ...
@overload
def zeros(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.float32] | np.dtype[np.float32] = float32,
) -> Tensor: ...
@overload
def zeros(
    shape: Shape, *, device: str = "gpu", dtype: str
) -> Tensor | IntTensor: ...
@overload
def zeros(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: Literal[True],
) -> EmptyTensor | Tensor | IntTensor | LongTensor | PackedTensor: ...
def zeros(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: bool = False,
) -> EmptyTensor | Tensor | IntTensor | LongTensor | PackedTensor:
    """Allocate a zero-filled GPU tensor."""
    if allow_zero:
        return full(shape, 0, device=device, dtype=dtype, allow_zero=True)
    return full(shape, 0, device=device, dtype=dtype)


@overload
def ones(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.int64] | np.dtype[np.int64],
) -> LongTensor: ...
@overload
def ones(
    shape: Shape, *, device: str = "gpu", dtype: PackedDType
) -> PackedTensor: ...
@overload
def ones(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.int32] | np.dtype[np.int32],
) -> IntTensor: ...
@overload
def ones(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype: type[np.float32] | np.dtype[np.float32] = float32,
) -> Tensor: ...
@overload
def ones(
    shape: Shape, *, device: str = "gpu", dtype: str
) -> Tensor | IntTensor: ...
@overload
def ones(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: Literal[True],
) -> EmptyTensor | Tensor | IntTensor | LongTensor | PackedTensor: ...
def ones(
    shape: Shape,
    *,
    device: str = "gpu",
    dtype=float32,
    allow_zero: bool = False,
) -> EmptyTensor | Tensor | IntTensor | LongTensor | PackedTensor:
    """Allocate a GPU tensor of ones."""
    if allow_zero:
        return full(shape, 1, device=device, dtype=dtype, allow_zero=True)
    return full(shape, 1, device=device, dtype=dtype)


def eye(
    n: SupportsIndex,
    m: SupportsIndex | None = None,
    *,
    device: str = "gpu",
    dtype=float32,
) -> Tensor:
    """Create a rectangular identity matrix on the GPU."""
    if isinstance(dtype, PackedDType) or np.dtype(dtype) != float32:
        raise TypeError("eye requires float32")
    result = empty((n, n if m is None else m), device=device, dtype=dtype)
    assert isinstance(result, Tensor)
    native.fill(result._buffer(), 1.0, result.shape[1])
    return result

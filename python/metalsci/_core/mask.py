"""Resident boolean comparison results and explicit selection."""

from __future__ import annotations

from .._capi.buffers import MaskStorage
from .._validation import Scalar, scalar
from ..dtypes import bool_
from ..errors import ClosedTensorError, ShapeError
from .tensor import Tensor, prepare_output
from .empty import EmptyTensor


class BoolTensor:
    """One GPU byte per comparison result. Equality of Tensor objects remains identity."""

    __slots__ = ("_shape", "_storage", "_closed")
    dtype = bool_
    device = "gpu"

    def __init__(self, shape: tuple[int, ...], storage: MaskStorage | None):
        if storage is None and 0 not in shape:
            raise ShapeError("nonempty masks require storage")
        self._closed = False
        self._shape = shape
        self._storage: MaskStorage | None = storage

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def _check(self):
        if self._closed:
            raise ClosedTensorError("closed mask")

    def _live(self) -> MaskStorage:
        if self._storage is None:
            raise ClosedTensorError("closed mask")
        return self._storage

    def numpy(self):
        """Download an independent NumPy bool array."""
        self._check()
        if 0 in self.shape:
            import numpy as np

            return np.empty(self.shape, dtype=bool_)
        return self._live().download(self.shape)

    def __bool__(self):
        raise TypeError(
            "mask truth is ambiguous; use where or download explicitly"
        )

    def __array__(self, dtype=None, copy=None):
        raise TypeError("use numpy() explicitly")

    def close(self) -> None:
        """Release this mask's storage reference."""
        self._closed = True
        self._storage = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()


def _empty_branch(x, shape):
    from ..dtypes import float32

    if isinstance(x, EmptyTensor):
        x._check()
        if x.shape != shape or x.dtype != float32:
            raise ShapeError("expected matching float32 layouts")
    else:
        _branch(x, shape)


def _branch(x, shape):
    if not isinstance(x, Tensor):
        return None, scalar(x)
    if x.shape != shape:
        raise ShapeError("expected matching shapes")
    return x._buffer(), 0.0


def compare(a: Tensor, b: Tensor | Scalar, op: str) -> BoolTensor:
    """Compare float32 elements using <, <=, >, >=, == or != against a tensor or scalar."""
    if isinstance(a, EmptyTensor):
        ("<", "<=", ">", ">=", "==", "!=").index(op)
        _empty_branch(a, a.shape)
        _empty_branch(b, a.shape)
        return BoolTensor(a.shape, None)
    if not isinstance(a, Tensor):
        raise TypeError("expected float32 Tensor")
    code = ("<", "<=", ">", ">=", "==", "!=").index(op)
    lhs = a._buffer()
    rhs, value = _branch(b, a.shape)
    storage = MaskStorage(a.size)
    storage.compare(code, lhs, rhs, value)
    return BoolTensor(a.shape, storage)


def where(
    mask: BoolTensor,
    a: Tensor | Scalar,
    b: Tensor | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Select float32 elements from equal-shaped tensors or scalar branches on device."""
    if not isinstance(mask, BoolTensor):
        raise TypeError("expected resident mask")
    if 0 in mask.shape:
        mask._check()
        _empty_branch(a, mask.shape)
        _empty_branch(b, mask.shape)
        return EmptyTensor(mask.shape)._destination(out)
    storage = mask._live()
    lhs, yes = _branch(a, mask.shape)
    rhs, no = _branch(b, mask.shape)
    result, target = prepare_output(mask.shape, out, lhs, rhs)
    storage.select(lhs, rhs, yes, no, target)
    return result

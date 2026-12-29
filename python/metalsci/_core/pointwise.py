"""Dense and strided eager lowering using the shared resident specifications."""

from __future__ import annotations

from .specs import POINTWISE, broadcast

from .._capi import planning, tensor as native
from .._validation import Scalar, scalar as _scalar
from .tensor import Tensor, prepare_output
from .views import StridedView
from .integer import IntTensor
from .packed import PackedTensor
from ..errors import ShapeError


def _binary(op, a, b, out=None):
    from .empty import EmptyTensor
    from .long import LongTensor

    if isinstance(a, EmptyTensor) or isinstance(b, EmptyTensor):
        result = (
            a._binary(b, op == 3)
            if isinstance(a, EmptyTensor)
            else b._binary(a, op == 3)
        )
        return result._destination(out)
    from ..dtypes import _promote, result_type, float32, complex64

    if _promote.get() and (
        isinstance(a, (IntTensor, LongTensor))
        or isinstance(b, (IntTensor, LongTensor))
    ):
        if result_type(a, b) == float32:
            from .packed import astype

            a = (
                astype(a, float32)
                if isinstance(a, (IntTensor, LongTensor))
                else a
            )
            b = (
                astype(b, float32)
                if isinstance(b, (IntTensor, LongTensor))
                else b
            )
    if isinstance(a, LongTensor) or isinstance(b, LongTensor):
        from operator import add, sub, mul

        if op not in (0, 1, 2):
            raise TypeError("unsupported int64 operation")
        fn = (add, sub, mul)[op]
        return (
            a._apply(fn, b, out=out)
            if isinstance(a, LongTensor)
            else b._apply(fn, a, True, out)
        )
    if (
        getattr(b, "dtype", None) == complex64
        and getattr(b, "device", None) == "gpu"
        and isinstance(a, Tensor)
        and op < 4
        and out is None
    ):
        return b._binary(a, op, True)
    if isinstance(a, PackedTensor):
        a = a.float()
    if isinstance(b, PackedTensor):
        b = b.float()
    if isinstance(a, IntTensor):
        return a._apply(op, b, out)
    if isinstance(b, IntTensor):
        return b._apply(op, a, out, first=True)
    if isinstance(a, StridedView):
        return a._compute(op, b, out=out)
    if isinstance(b, StridedView):
        if isinstance(a, Tensor):
            return a.view()._compute(op, b, out=out)
        return b._compute(op, a, first=True, out=out)
    first = not isinstance(a, Tensor)
    if first:
        a, b = b, a
    if not isinstance(a, Tensor):
        raise TypeError("at least one operand must be a Tensor")
    left = a._buffer()
    if isinstance(b, Tensor):
        if a.shape != b.shape:
            shape = broadcast(a.shape, b.shape)
            right = b._buffer()
            out, target = prepare_output(shape, out, left, right)
            planning.binary(op, a._layout, b._layout, target)
            return out
        right, scalar = b._buffer(), 0.0
    else:
        right, scalar = None, _scalar(b)
    out, target = prepare_output(a.shape, out, left, right)
    native.elementwise(op, left, right, target, scalar, first)
    return out


def _unary(op, a, out):
    import numpy as np
    from .empty import EmptyTensor

    if isinstance(a, EmptyTensor):
        a._check()
        return EmptyTensor(
            a.shape, a.dtype if a.dtype in (np.int32, np.int64) else np.float32
        )._destination(out)
    if isinstance(a, IntTensor):
        return a._apply(op, None, out)
    if isinstance(a, StridedView):
        return a._compute(op, out=out)
    if not isinstance(a, Tensor):
        raise TypeError("expected a Tensor")
    source = a._buffer()
    out, target = prepare_output(a.shape, out, source)
    native.elementwise(op, source, None, target)
    return out


def transpose(a: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Materialize a 2-D transpose using the native NN transpose kernel."""
    from .empty import EmptyTensor

    if isinstance(a, EmptyTensor):
        if a.ndim != 2:
            raise ShapeError("transpose requires a 2-D matrix")
        return a.T._destination(out)
    if not isinstance(a, Tensor):
        raise TypeError("expected a Tensor")
    if a.ndim != 2:
        raise ShapeError("transpose requires a 2-D matrix")
    source = a._buffer()
    out, target = prepare_output(a.shape[::-1], out, source)
    native.transpose(source, target, a.shape[1])
    return out


def add(
    a: Tensor | StridedView | Scalar,
    b: Tensor | StridedView | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Add broadcast-compatible tensors or a tensor and a scalar on the GPU."""
    return _binary(POINTWISE["add"].opcode, a, b, out)


def sub(
    a: Tensor | StridedView | Scalar,
    b: Tensor | StridedView | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Subtract in operand order on the GPU."""
    return _binary(POINTWISE["sub"].opcode, a, b, out)


def mul(
    a: Tensor | StridedView | Scalar,
    b: Tensor | StridedView | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Multiply elementwise on the GPU."""
    return _binary(POINTWISE["mul"].opcode, a, b, out)


def div(
    a: Tensor | StridedView | Scalar,
    b: Tensor | StridedView | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Divide in operand order on the GPU."""
    return _binary(POINTWISE["div"].opcode, a, b, out)


def fmax(
    a: Tensor | StridedView | Scalar,
    b: Tensor | StridedView | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Elementwise maximum, ignoring a single NaN like numpy.fmax."""
    return _binary(POINTWISE["fmax"].opcode, a, b, out)


def fmin(
    a: Tensor | StridedView | Scalar,
    b: Tensor | StridedView | Scalar,
    *,
    out: Tensor | None = None,
) -> Tensor:
    """Elementwise minimum, ignoring a single NaN like numpy.fmin."""
    return _binary(POINTWISE["fmin"].opcode, a, b, out)


def neg(a: Tensor | StridedView, *, out: Tensor | None = None) -> Tensor:
    """Negate a tensor on the GPU."""
    return _unary(POINTWISE["neg"].opcode, a, out)


def abs(a: Tensor | StridedView, *, out: Tensor | None = None) -> Tensor:
    """Compute absolute values on the GPU."""
    return _unary(POINTWISE["abs"].opcode, a, out)


def exp(a: Tensor | StridedView, *, out: Tensor | None = None) -> Tensor:
    """Compute natural exponentials on the GPU."""
    return _unary(POINTWISE["exp"].opcode, a, out)


def sqrt(a: Tensor | StridedView, *, out: Tensor | None = None) -> Tensor:
    """Compute square roots on the GPU."""
    return _unary(POINTWISE["sqrt"].opcode, a, out)

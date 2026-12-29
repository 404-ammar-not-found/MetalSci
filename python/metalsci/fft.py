"""Resident radix-2 transforms with explicit real/imaginary float32 pairs."""

from __future__ import annotations

from operator import index

import numpy as np

from ._capi import tensor as native
from ._capi.science import Transform
from ._core._contracts import GraphOp
from ._core.arrays import stack
from ._core.creation import full, tensor, zeros
from ._core.tensor import Tensor, prepare_output
from ._validation import dimensions
from .dtypes import complex64, spectral
from .errors import ShapeError

__all__ = (
    "fft",
    "ifft",
    "convolve",
    "ComplexTensor",
    "FFTPlan",
    "fftn",
    "ifftn",
)


class ComplexTensor:
    """Logical complex64 array backed by contiguous float32 real/imaginary pairs."""

    dtype = complex64
    precision = spectral

    def __init__(self, pairs: Tensor):
        if (
            not isinstance(pairs, Tensor)
            or pairs.ndim < 2
            or pairs.shape[-1] != 2
        ):
            raise ShapeError("expected resident [...,2] pairs")
        self._pairs = pairs

    @property
    def pairs(self) -> Tensor:
        return self._pairs

    @property
    def shape(self) -> tuple[int, ...]:
        return self.pairs.shape[:-1]

    @staticmethod
    def from_numpy(data) -> ComplexTensor:
        """Upload complex values as explicit real and imaginary components."""
        a = np.asarray(data, dtype=complex64)
        return ComplexTensor(tensor(np.stack((a.real, a.imag), axis=-1)))

    device = "gpu"

    def _binary(self, other, op, reverse=False):
        if isinstance(other, (int, float, complex, np.number)):
            other = ComplexTensor(
                stack(
                    (
                        full(self.shape, float(other.real)),
                        full(self.shape, float(other.imag)),
                    ),
                    -1,
                )
            )
        if isinstance(other, Tensor):
            other = ComplexTensor(stack((other, zeros(other.shape)), -1))
        if not isinstance(other, ComplexTensor):
            raise ShapeError("expected matching complex operands or a scalar")
        from ._core.specs import broadcast

        shape = broadcast(self.shape, other.shape) + (2,)
        a, b = self._expand(shape)._buffer(), other._expand(shape)._buffer()
        out = Tensor(shape)
        native.single(
            GraphOp.COMPLEX_BINARY,
            b if reverse else a,
            a if reverse else b,
            out._buffer(),
            flags=op,
        )
        return ComplexTensor(out)

    def _expand(self, shape):
        if shape == self.pairs.shape:
            return self.pairs
        from math import prod

        dims = (1,) * (len(shape) - self.pairs.ndim) + self.pairs.shape
        strides = tuple(
            0 if n == 1 else prod(dims[i + 1 :]) for i, n in enumerate(dims)
        )
        result = Tensor(shape)
        native.single(
            GraphOp.GATHER,
            self.pairs._buffer(),
            None,
            result._buffer(),
            rank=len(shape),
            left=shape,
            right=strides,
        )
        return result

    @staticmethod
    def product(a, b, *, out=None):
        """Matrix or equal-batch product via real MPS products and resident pair assembly."""

        def parts(x):
            if isinstance(x, Tensor):
                return x, None
            if not isinstance(x, ComplexTensor):
                raise TypeError("expected resident matrices")
            return x.pairs[..., 0].contiguous(), x.pairs[..., 1].contiguous()

        ar, ai = parts(a)
        br, bi = parts(b)
        real = ar @ br
        if ai is None and bi is None:
            raise TypeError("expected a complex matrix")
        if ai is None:
            imag = ar @ bi
        elif bi is None:
            imag = ai @ br
        else:
            real = real - ai @ bi
            imag = ar @ bi + ai @ br
        result = stack((real, imag), -1)
        if out is None:
            return ComplexTensor(result)
        if not isinstance(out, ComplexTensor):
            raise TypeError("expected complex destination")
        _, target = prepare_output(
            result.shape,
            out.pairs,
            *(
                (x.pairs if isinstance(x, ComplexTensor) else x)._buffer()
                for x in (a, b)
            ),
        )
        from ._capi.planning import Expression

        Expression(1, [0], [0]).run([result._buffer()], target)
        return out

    def __matmul__(self, other):
        return self.product(self, other)

    def __add__(self, other):
        return self._binary(other, 0)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, 1)

    def __rsub__(self, other):
        return self._binary(other, 1, True)

    def __mul__(self, other):
        return self._binary(other, 2)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, 3)

    def __rtruediv__(self, other):
        return self._binary(other, 3, True)

    def conj(self):
        """Return the complex conjugate on Metal."""
        return self._binary(self, 4)

    def sum(self, axis=-1, *, keepdims=False):
        """Reduce real and imaginary parts independently with compensation."""
        axis = index(axis)
        if not -len(self.shape) <= axis < len(self.shape):
            raise ShapeError("invalid complex reduction axis")
        from ._core.reductions import sum_axis

        result = sum_axis(
            self.pairs, axis % len(self.shape), keepdims=keepdims
        )
        return ComplexTensor(
            result if result.ndim > 1 else result.reshape(1, 2)
        )

    def numpy(self) -> np.ndarray:
        """Download a complex64 copy."""
        return self.pairs.numpy().view(complex64).reshape(self.shape)


class FFTPlan:
    """Reusable mixed-radix plan. Unselected axes are independent batch dimensions."""

    def __init__(self, shape, axes=None, *, inverse: bool = False):
        self._shape = dimensions(shape)
        rank = len(self.shape)
        selected = (
            tuple(range(rank)) if axes is None else tuple(map(index, axes))
        )
        if rank > 16 or any(not -rank <= a < rank for a in selected):
            raise ShapeError("invalid FFT rank or axis")
        self._axes = tuple(a % rank for a in selected)
        self._plan = Transform(self.shape, self.axes, bool(inverse))

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def axes(self) -> tuple[int, ...]:
        return self._axes

    def execute(
        self, x: Tensor | ComplexTensor, *, out: ComplexTensor | None = None
    ) -> ComplexTensor:
        """Execute selected axes. Ordinary Tensor inputs are always real, even for width two."""
        if not isinstance(x, (Tensor, ComplexTensor)) or x.shape != self.shape:
            raise ShapeError("expected matching real or complex input")
        if out is None:
            out = ComplexTensor(Tensor((*self.shape, 2)))
        if not isinstance(out, ComplexTensor) or out.shape != self.shape:
            raise ShapeError("expected matching complex output")
        source = x.pairs if isinstance(x, ComplexTensor) else x
        if source._buffer() is out.pairs._buffer():
            raise ShapeError("FFT destination must not alias input")
        self._plan.run(source._buffer(), out.pairs._buffer())
        return out


def fftn(x: Tensor | ComplexTensor, axes=None) -> ComplexTensor:
    """Unnormalized mixed-radix transform. Large prime factors use Bluestein convolution."""
    return FFTPlan(x.shape, axes).execute(x)


def ifftn(x: Tensor | ComplexTensor, axes=None) -> ComplexTensor:
    """Inverse transform, normalized by the product of transformed axis lengths."""
    return FFTPlan(x.shape, axes, inverse=True).execute(x)


def _transform(x: Tensor, inverse: bool) -> Tensor:
    n = x.shape[0]
    if x.shape not in ((n,), (n, 2)) or n & (n - 1) or n >= 2**31:
        raise ShapeError(
            "expected a power-of-two vector or [n,2] real/imaginary pairs"
        )
    if n == 1:
        return (
            stack([x, zeros(n)], axis=1)
            if x.ndim == 1
            else x.view().contiguous()
        )
    result = Tensor((n, 2))
    native.fft(x._buffer(), result._buffer(), inverse)
    return result


def fft(x: Tensor) -> Tensor:
    """Unnormalized forward 1-D FFT. Returns [n,2] real/imaginary pairs."""
    return _transform(x, False)


def ifft(x: Tensor) -> Tensor:
    """Inverse 1-D FFT with 1/n normalization. Returns [n,2] pairs."""
    return _transform(x, True)


def convolve(a: Tensor, b: Tensor) -> Tensor:
    """Full linear convolution of real vectors by direct float32 FMA accumulation."""
    if a.ndim != 1 or b.ndim != 1 or a.size + b.size > 2**32:
        raise ShapeError("expected two vectors with uint32 output length")
    out = Tensor(a.size + b.size - 1)
    native.arrays([(14, a._buffer(), b._buffer(), out._buffer(), {})])
    return out

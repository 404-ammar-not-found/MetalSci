"""Contiguous float32 tensors and shared reshape views. No implicit device transfers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ._contracts import GraphOp
from .._capi import DeviceBuffer, reduce_sum_resident
from .pool import allocate
from .._capi.planning import Layout, layout
from ..dtypes import float32, require_storage
from .._validation import Scalar, Shape, dimensions, shape_tuple
from ..errors import BackendError, ClosedTensorError, ShapeError


if TYPE_CHECKING:
    from .views import StridedView


class Tensor:
    """A contiguous GPU float32 tensor. Use tensor(data) or empty(shape).

    Downloads are explicit. Operations are synchronous. Closing the owner drops
    its storage reference; a running native call keeps its own reference alive.
    """

    __slots__ = ("_shape", "_storage", "_layout")
    device = "gpu"
    dtype = float32

    def __init__(self, shape: Shape, *, device: str = "gpu", dtype=float32):
        require_storage(dtype)
        if hasattr(self, "_storage"):
            raise RuntimeError("Tensor storage cannot be rebound")
        if device != "gpu":
            raise BackendError(
                "Tensor storage requires device='gpu'; use NumPy for host arrays"
            )
        dims = dimensions(shape)
        self._storage: DeviceBuffer | None = allocate(math.prod(dims))
        self._layout: Layout | None = layout(self._storage, dims)
        assert self._layout is not None
        self._shape = tuple(self._layout.shape)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def reshape(self, *shape) -> Tensor:
        """Share contiguous storage under a new shape. Infer at most one -1."""
        dims = shape_tuple(shape[0] if len(shape) == 1 else shape)
        view = object.__new__(Tensor)
        view._storage = self._buffer()
        view._layout = (
            self._layout if dims == self.shape else layout(view._storage, dims)
        )
        assert view._layout is not None
        view._shape = tuple(view._layout.shape)
        return view

    def view(self):
        """Create a read-only strided layout sharing this storage."""
        from .views import StridedView

        return StridedView(self)

    def __setitem__(self, key, value):
        from .arrays import assign

        assign(self, key, value)

    def __getitem__(self, key):
        from .arrays import select

        return select(self, key)

    def permute(self, *axes: int):
        """Reorder axes without copying. Call contiguous() for dense consumers."""
        return self.view().permute(*axes)

    def ravel(self) -> Tensor:
        """Return a flat view; closing either tensor leaves the other usable."""
        return self.reshape(self.size)

    @property
    def T(self) -> Tensor:
        """Return a contiguous GPU copy of the 2-D transpose, not a strided view."""
        from .pointwise import transpose

        return transpose(self)

    def _buffer(self) -> DeviceBuffer:
        storage = self._storage
        if storage is None:
            raise ClosedTensorError("Tensor has been closed")
        return storage

    def close(self) -> None:
        """Release this reference; safe to call repeatedly."""
        self._layout = None
        self._storage = None

    def __enter__(self) -> Tensor:
        self._buffer()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        status = ", closed" if self._storage is None else ""
        return (
            f"Tensor(shape={self.shape}, dtype=float32, device='gpu'{status})"
        )

    def __reduce_ex__(self, protocol):
        # Device pointers are process-local. Never pickle or duplicate an owner.
        raise TypeError(
            "cannot serialize GPU storage; download with tensor.numpy() first"
        )

    def __array__(self, dtype=None, copy=None):
        raise TypeError(
            "implicit GPU transfer disabled; use tensor.numpy() to download"
        )

    def numpy(self) -> np.ndarray:
        """Download an independent, shape-preserving NumPy copy."""
        return self._buffer().download(self.shape)

    # NumPy scalar left operands should use the reflected operator, not __array__.
    __array_priority__ = 1000

    def __add__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import add

        return add(self, other)

    def __radd__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import add

        return add(other, self)

    def __sub__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import sub

        return sub(self, other)

    def __rsub__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import sub

        return sub(other, self)

    def __mul__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import mul

        return mul(self, other)

    def __rmul__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import mul

        return mul(other, self)

    def __truediv__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import div

        return div(self, other)

    def __rtruediv__(self, other: Tensor | StridedView | Scalar) -> Tensor:
        from .pointwise import div

        return div(other, self)

    def __lt__(self, other):
        from .mask import compare

        return compare(self, other, "<")

    def __le__(self, other):
        from .mask import compare

        return compare(self, other, "<=")

    def __gt__(self, other):
        from .mask import compare

        return compare(self, other, ">")

    def __ge__(self, other):
        from .mask import compare

        return compare(self, other, ">=")

    def __neg__(self):
        from .pointwise import neg

        return neg(self)

    def __abs__(self):
        from .pointwise import abs

        return abs(self)

    def __matmul__(self, other: Tensor | StridedView) -> Tensor:
        from ..linalg import matmul

        from .empty import EmptyTensor

        if isinstance(other, EmptyTensor):
            return other.__rmatmul__(self)
        return matmul(self, other)

    def simpson(self, axis=-1, *, dx=1.0, keepdims=False, out=None):
        """Composite Simpson quadrature over a resident axis."""
        from .specs import simpson
        from .._capi.tensor import single

        _, shape, dims, step = simpson(self.shape, axis, keepdims, dx)
        source = self._buffer()
        result, target = prepare_output(shape, out, source)
        single(GraphOp.SIMPSON, source, None, target, left=dims, scalar=step)
        return result

    def biquad(self, coefficients, *, out=None):
        """Filter independent rows with a zero-state second-order filter."""
        from .._capi.tensor import single
        from .specs import biquad

        if not isinstance(coefficients, Tensor):
            raise TypeError("expected resident float32 inputs")
        op, dims = biquad(self.shape, coefficients.shape)
        source, taps = self._buffer(), coefficients._buffer()
        result, target = prepare_output(self.shape, out, source, taps)
        single(op, source, taps, target, left=dims)
        return result

    def fir(self, taps: Tensor, *, out: Tensor | None = None) -> Tensor:
        """Apply a causal FIR independently to each last-axis row."""
        from .._capi import tensor as native
        from .specs import fir

        op, dims = fir(
            self.shape, taps.shape if isinstance(taps, Tensor) else None
        )
        source, weights = self._buffer(), taps._buffer()
        result, target = prepare_output(self.shape, out, source, weights)
        native.single(op, source, weights, target, left=dims)
        return result

    def variance(
        self,
        axis: int,
        *,
        ddof: int = 0,
        keepdims: bool = False,
        parallel: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        """Centred two-pass variance along an axis."""
        from .scientific import variance

        return variance(
            self,
            axis,
            ddof=ddof,
            keepdims=keepdims,
            parallel=parallel,
            out=out,
        )

    def std(
        self,
        axis: int,
        *,
        ddof: int = 0,
        keepdims: bool = False,
        parallel: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        """Standard deviation over one axis, with a fused square root."""
        from .scientific import std

        return std(
            self,
            axis,
            ddof=ddof,
            keepdims=keepdims,
            parallel=parallel,
            out=out,
        )

    def mean(
        self,
        axis: int,
        *,
        parallel: bool = False,
        keepdims: bool = False,
        out: Tensor | None = None,
    ) -> Tensor:
        """Compute a compensated float32 mean along one axis on the GPU."""
        from .reductions import mean

        return mean(self, axis, parallel=parallel, keepdims=keepdims, out=out)

    def sum(
        self,
        axis: int | None = None,
        *,
        mode: str = "compensated",
        parallel: bool = False,
        keepdims: bool = False,
        out: Tensor | None = None,
    ) -> float | Tensor:
        """Return a host scalar by default, or a resident compensated single-axis sum."""
        if axis is not None:
            from .reductions import sum_axis

            if mode != "compensated":
                raise ValueError(
                    "axis reductions support only compensated mode"
                )
            return sum_axis(
                self, axis, parallel=parallel, keepdims=keepdims, out=out
            )
        if parallel or keepdims or out is not None:
            raise ValueError("parallel, keepdims and out require an axis")
        buf = self._buffer()
        if mode == "reproducible":
            from ..repro import sum_resident

            return float(sum_resident(buf, buf.nelem))
        if mode not in ("compensated", "tree"):
            raise ValueError(
                "mode must be 'compensated', 'tree' or 'reproducible'"
            )
        return reduce_sum_resident(
            buf, buf.nelem, compensated=mode == "compensated"
        )


def prepare_output(
    shape: tuple[int, ...], out: Tensor | None, *inputs: DeviceBuffer | None
) -> tuple[Tensor, DeviceBuffer]:
    """Allocate or validate a destination and keep its storage alive until completion."""
    if out is None:
        out = Tensor(shape)
    elif not isinstance(out, Tensor):
        raise TypeError("out must be a Tensor")
    elif out.shape != shape:
        raise ShapeError(f"expected out.shape={shape}, got {out.shape}")
    target = out._buffer()
    if any(target is source for source in inputs):
        raise ShapeError(
            "output must not alias an input, including through reshape"
        )
    return out, target

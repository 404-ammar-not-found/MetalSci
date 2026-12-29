"""Explicit copying adapters. No device registration, implicit transfer or tracing."""

from __future__ import annotations

import numpy as np

from ._core.creation import tensor
from ._core.tensor import Tensor
from ._core.integer import IntTensor, IntView
from ._core.long import LongTensor
from ._core.packed import PackedTensor
from ._core.mask import BoolTensor
from ._core.empty import EmptyTensor
from ._core.views import StridedView

__all__ = (
    "from_numpy",
    "to_numpy",
    "from_jax",
    "to_jax",
    "from_mlx",
    "to_mlx",
    "scipy_call",
)


def from_numpy(x: np.ndarray) -> Tensor:
    """Upload a NumPy array, converting real data to float32."""
    if not isinstance(x, np.ndarray):
        raise TypeError("expected a NumPy array")
    return tensor(x)


def to_numpy(
    x: Tensor
    | StridedView
    | IntTensor
    | BoolTensor
    | IntView
    | LongTensor
    | PackedTensor
    | EmptyTensor,
) -> np.ndarray:
    """Download an independent NumPy copy, including for a strided layout."""
    if not isinstance(
        x,
        (
            Tensor,
            StridedView,
            IntTensor,
            BoolTensor,
            IntView,
            LongTensor,
            PackedTensor,
            EmptyTensor,
        ),
    ):
        raise TypeError("expected resident storage")
    return x.numpy()


def from_jax(x) -> Tensor:
    """Copy a concrete JAX array via host memory. Tracers are rejected."""
    import jax

    if isinstance(x, jax.core.Tracer) or not isinstance(x, jax.Array):
        raise TypeError(
            "expected a concrete JAX array; use metalsci.ffi for JIT"
        )
    if x.dtype.kind not in "biuf":
        raise TypeError("expected real numeric data")
    return from_numpy(np.asarray(jax.device_get(x)))


def to_jax(x: Tensor | StridedView, *, device=None):
    """Download and copy to a JAX device; not a differentiable operation."""
    import jax

    return jax.device_put(to_numpy(x), device=device)


def from_mlx(x) -> Tensor:
    """Evaluate a real MLX array, copy through NumPy and upload as float32."""
    import mlx.core as mx

    if not isinstance(x, mx.array):
        raise TypeError("expected an MLX array")
    if mx.issubdtype(x.dtype, mx.complexfloating):
        raise TypeError("expected real numeric data")
    return from_numpy(np.asarray(x.astype(mx.float32)))


def to_mlx(x: Tensor | StridedView):
    """Download a copy and construct a new MLX array."""
    import mlx.core as mx

    return mx.array(to_numpy(x))


def scipy_call(function, *args, **kwargs):
    """Download direct resident arguments for a SciPy callable. Return its host result unchanged."""

    def host(value):
        return (
            to_numpy(value)
            if isinstance(
                value,
                (
                    Tensor,
                    StridedView,
                    IntTensor,
                    BoolTensor,
                    IntView,
                    LongTensor,
                    PackedTensor,
                    EmptyTensor,
                ),
            )
            else value
        )

    return function(
        *(host(a) for a in args), **{k: host(v) for k, v in kwargs.items()}
    )

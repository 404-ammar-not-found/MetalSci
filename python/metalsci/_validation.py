"""Shared input contracts. No dispatch, native imports or device transfers."""

from __future__ import annotations

import math
import operator
import sys
from collections.abc import Callable, Iterable
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike

from .dtypes import weak_scalar
from .errors import ShapeError

Shape = int | np.integer | Iterable[SupportsIndex]
Scalar = int | float | np.integer | np.floating
scalar: Callable[[Scalar], float] = weak_scalar


def shape_tuple(shape: Shape) -> tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (operator.index(shape),)
    return tuple(map(operator.index, shape))


def dimensions(shape: Shape) -> tuple[int, ...]:
    """Bound a single float32 allocation, not the operation's work count."""
    dims = shape_tuple(shape)
    if not dims or min(dims) < 1 or math.prod(dims) > sys.maxsize // 4:
        raise ShapeError(
            f"expected positive dimensions fitting float32 storage, got {dims}"
        )
    return dims


def matrix_product(
    left: tuple[int, ...], right: tuple[int, ...]
) -> tuple[int, int, int]:
    if len(left) != 2 or len(right) != 2 or left[1] != right[0]:
        raise ShapeError(f"expected compatible matrices, got {left} @ {right}")
    return left[0], left[1], right[1]


def real_array(data: ArrayLike, *, allow_bool: bool = False) -> np.ndarray:
    a = np.asarray(data)
    if a.dtype.kind not in ("biuf" if allow_bool else "iuf"):
        raise TypeError(f"expected real numeric arrays, got {a.dtype}")
    return a


def require_finite(a: np.ndarray, name: str) -> None:
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")


def mlp_dimensions(d, h, c, batch, steps) -> tuple[int, ...]:
    dims = dimensions((d, h, c, batch, steps))
    d, h, c, batch, steps = dims
    if max(d * h, h * c, batch * steps * d, batch * h, batch * c) >= 2**32:
        raise ShapeError("MLP dimensions exceed uint32 capacity")
    return dims


def mlp_params(model, *values) -> tuple[np.ndarray, ...]:
    d, h, c = model.in_dim, model.hidden, model.out_dim
    shapes = ((d, h), (h,), (h, c), (c,))
    arrays = tuple(np.ascontiguousarray(v, np.float32) for v in values)
    if tuple(a.shape for a in arrays) != shapes:
        raise ShapeError(f"expected MLP parameters with shapes {shapes}")
    return arrays


def mlp_batch(model, x, y, *, chunk=False):
    x = np.ascontiguousarray(x, np.float32)
    limit = model.max_batch * (model.chunk_steps if chunk else 1)
    if x.ndim != 2 or x.shape[1] != model.in_dim or not 0 < len(x) <= limit:
        raise ShapeError("invalid MLP input batch")
    if y is None and not chunk:
        return x, None
    labels = np.asarray(y)
    if (
        labels.shape != (len(x),)
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= model.out_dim
    ):
        raise ValueError("expected one valid integer class label per row")
    return x, np.ascontiguousarray(labels, np.int32)


def mlp_rows(model, batch, *, train=False, steps=1) -> int:
    if not model._ready or model._X is None or (train and model._y is None):
        raise RuntimeError(
            "set parameters and upload inputs (with labels for training) first"
        )
    rows = len(model._X) if batch is None else operator.index(batch)
    if (
        not 0 < operator.index(steps) <= model.chunk_steps
        or not 0 < rows <= model.max_batch
        or rows * steps > len(model._X)
    ):
        raise ValueError(
            "invalid step count, batch size or insufficient uploaded rows"
        )
    return rows


def check_device(device: str, choices: tuple[str, ...]) -> None:
    if device not in choices:
        raise ValueError(
            f"unknown device {device!r}; expected one of {choices}"
        )

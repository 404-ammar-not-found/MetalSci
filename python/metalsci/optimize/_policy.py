"""Shared fit dimensions for traced adapters and solver selection for host fits."""

import math
import operator
from dataclasses import dataclass
from typing import Literal

import numpy as np


_MAX_FIT_ITERATIONS = 256


@dataclass(frozen=True, slots=True)
class _Loss:
    name: str
    metal_code: int | None = None
    despike: bool = False

    @property
    def robust(self) -> bool:
        return self.name != "linear"


# Metal codes are part of the native contract, not positions in this table.
_LINEAR = _Loss("linear", metal_code=0)
_LOSSES = (
    _LINEAR,
    _Loss("huber", metal_code=1, despike=True),
    _Loss("soft_l1", metal_code=2, despike=True),
    _Loss("cauchy"),
    _Loss("arctan"),
)


def _validate_loss(name, scale, covariance) -> tuple[_Loss, float]:
    if not isinstance(name, str):
        raise ValueError("invalid loss")
    for loss in _LOSSES:
        if loss.name == name:
            break
    else:
        raise ValueError("invalid loss")
    if covariance and loss.robust:
        raise ValueError(
            "ordinary least-squares covariance is not valid for robust losses"
        )
    value = np.asarray(scale)
    if (
        value.ndim
        or value.dtype.kind not in "iuf"
        or not 0 < float(value) < np.inf
    ):
        raise ValueError("f_scale must be a finite positive scalar")
    return loss, float(value)


def _fit_iterations(max_iter):
    limit = operator.index(max_iter)
    if not 1 <= limit <= _MAX_FIT_ITERATIONS:
        raise ValueError(f"max_iter must be in [1, {_MAX_FIT_ITERATIONS}]")
    return limit


def _dimensions(model, x, y, initial, max_iter):
    if model not in ("gaussian", "exponential"):
        raise ValueError("model must be 'gaussian' or 'exponential'")
    n = 4 if model == "gaussian" else 3
    limit = _fit_iterations(max_iter)
    if x.ndim != 1 or x.size < n or y.ndim < 1 or y.shape[-1] != x.size:
        raise ValueError(
            f"x must be [samples] and y [..., samples], with samples >= {n}"
        )
    shape = y.shape[:-1]
    if not initial.ndim or initial.shape[-1] != n:
        raise ValueError(f"initial must have {n} parameters per curve")
    batch = math.prod(shape)
    if batch < 1 or batch * max(x.size, 32) > 2**31 - 1:
        raise ValueError("empty or oversized batch")
    return shape, batch, n, limit


def _select_route(
    model,
    backend,
    precision,
    *,
    weights,
    bounds,
    covariance,
    loss: _Loss,
    f_scale,
    shape,
    max_iter,
    automatic,
) -> Literal["cpu", "metal", "metal_extended", "hybrid", "scipy"]:
    """Choose one execution path, including the Metal kernel variant.

    Only explicit 'auto' opts into measured CPU routing. An omitted backend
    uses the default policy, and forced backends must never fall back.
    """
    custom = callable(model)
    extended = (
        model == "voigt"
        or covariance
        or weights is not None
        or bounds is not None
    )
    advanced = custom or loss.robust
    requested = {"f32": "metal", "f64": "scipy", "refined": "hybrid"}.get(
        precision
    )
    plain = (
        not advanced and not extended and model in ("gaussian", "exponential")
    )
    if backend == "auto" and plain and precision is None:
        from ._cpu import prefer_cpu

        if prefer_cpu(
            model, math.prod(shape[:-1]), shape[-1], max_iter, automatic
        ):
            backend = "cpu"
    if backend in (None, "auto"):
        backend = requested or ("scipy" if advanced else "metal")
    if backend == "cpu":
        if not plain or precision == "refined":
            raise ValueError(
                "cpu supports only plain gaussian and exponential fits in f32 or f64"
            )
        return "cpu"
    if requested and backend != requested:
        raise ValueError("backend and precision disagree")
    if (
        backend == "metal"
        and not custom
        and loss.robust
        and loss.metal_code is not None
    ):
        if (
            not float(np.finfo(np.float32).tiny)
            <= f_scale
            <= float(np.finfo(np.float32).max)
        ):
            raise ValueError("f_scale must be a positive normal float32")
        return "metal_extended"
    if advanced and backend != "scipy":
        raise ValueError('this model or option requires backend="scipy"')
    if backend == "hybrid":
        if not plain:
            raise ValueError(
                "hybrid supports plain gaussian and exponential only"
            )
        return "hybrid"
    if backend == "scipy":
        return "scipy"
    return "metal_extended" if extended else "metal"

"""Resident sampled quadrature and fixed-step and adaptive initial value integration."""

from __future__ import annotations

import math
from collections.abc import Callable
from operator import index

from ._core.scientific import trapezoid
from ._core.tensor import Tensor, prepare_output
from .errors import ShapeError

__all__ = (
    "simpson",
    "trapezoid",
    "trapezoid_grid",
    "rk4",
    "rk4_autonomous",
    "rk23",
)


def simpson(
    y: Tensor,
    axis: int = -1,
    *,
    dx: float = 1.0,
    keepdims: bool = False,
    out: Tensor | None = None,
) -> Tensor:
    """Composite Simpson integration on an odd number of evenly spaced samples."""
    if not isinstance(y, Tensor):
        raise TypeError("expected resident float32 samples")
    return y.simpson(axis, dx=dx, keepdims=keepdims, out=out)


def trapezoid_grid(
    y: Tensor, x: Tensor, *, out: Tensor | None = None
) -> Tensor:
    """Signed composite trapezoidal integral of vector samples in supplied grid order."""
    if y.ndim != 1 or y.shape != x.shape or y.size < 2:
        raise ShapeError("expected matching vectors with at least two samples")
    result, _ = prepare_output((1,), out, y._buffer(), x._buffer())
    widths = x[1:] - x[:-1]
    averages = y[1:] * 0.5 + y[:-1] * 0.5
    return (widths * averages).sum(axis=0, out=result)


def rk4(
    rhs: Callable[[float, Tensor], Tensor],
    initial: Tensor,
    t0: float,
    t1: float,
    *,
    steps: int,
) -> Tensor:
    """Classical fixed-step RK4, returning only the final state. RHS must not mutate its inputs."""
    steps = index(steps)
    if steps <= 0 or not math.isfinite(t0) or not math.isfinite(t1):
        raise ValueError("expected positive step count and finite endpoints")
    dt = (t1 - t0) / steps
    if not math.isfinite(dt):
        raise ValueError("nonfinite step")

    def slope(t, y):
        value = rhs(t, y)
        if not isinstance(value, Tensor) or value.shape != initial.shape:
            raise ShapeError("RHS must return a matching Tensor")
        return value

    y = initial
    for i in range(steps):
        t = t0 + i * dt
        a = slope(t, y)
        b = slope(t + dt / 2, y + a * (dt / 2))
        c = slope(t + dt / 2, y + b * (dt / 2))
        d = slope(t + dt, y + c * dt)
        y = y + (a + (b + c) * 2 + d) * (dt / 6)
    return y


def rk23(
    rhs: Callable[[float, Tensor], Tensor],
    initial: Tensor,
    t0: float,
    t1: float,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    max_steps: int = 10000,
) -> Tensor:
    """Adaptive Bogacki–Shampine final state. One scalar error download per attempted step."""
    from ._core.pointwise import fmax
    from ._dispatch.dense import norm

    if not isinstance(initial, Tensor):
        raise TypeError("expected float32 Tensor")
    max_steps = index(max_steps)
    if (
        not all(map(math.isfinite, (t0, t1, t1 - t0, atol, rtol)))
        or max_steps < 1
        or not 1e-37 <= atol <= 1e37
        or not 0 < rtol < 1
    ):
        raise ValueError(
            "invalid integration interval, tolerances or step budget"
        )

    def slope(t, state):
        value = rhs(t, state)
        if not isinstance(value, Tensor) or value.shape != initial.shape:
            raise ShapeError("RHS must return a matching Tensor")
        return value

    y = initial.reshape(initial.shape)
    if t0 == t1:
        return y
    t, h = t0, (t1 - t0) / 8
    k1 = slope(t, y)
    for _ in range(max_steps):
        end = t1 if abs(h) >= abs(t1 - t) else t + h
        h = end - t
        if not 1e-36 <= abs(h) <= 1e38:
            raise ArithmeticError("step outside usable float32 range")
        k2 = slope(t + h / 2, y + k1 * (h / 2))
        k3 = slope(t + 3 * h / 4, y + k2 * (3 * h / 4))
        trial = y + (k1 * 2 + k2 * 3 + k3 * 4) * (h / 9)
        k4 = slope(end, trial)
        # Difference of third- and second-order increments, before adding y.
        delta = (k1 * (-5) + k2 * 6 + k3 * 8 - k4 * 9) * (h / 72)
        scale = fmax(abs(y), abs(trial)) * rtol + atol
        # Multiplication by zero propagates nonfinite state even when rhs
        # ignores it and the local increment is finite.
        error = float(
            norm(delta / scale + trial * 0.0).numpy()[0]
        ) / math.sqrt(initial.size)
        if not math.isfinite(error):
            raise ArithmeticError("nonfinite integration error")
        if error <= 1:
            if end == t1:
                return trial
            t, y, k1 = end, trial, k4
        h *= min(5.0, max(0.2, 0.9 * max(error, 1e-12) ** (-1 / 3)))
    raise RuntimeError("adaptive integration step budget exhausted")


def rk4_autonomous(
    rhs: Callable, initial: Tensor, t0: float, t1: float, *, steps: int
) -> Tensor:
    """Trace a pure time-independent rhs(y) and run fixed RK4 steps in native batches.

    The RHS must use compile_graph expressions and preserve the full state shape.
    For time-dependent functions or Python callbacks per step, use rk4 instead.
    """
    from ._dispatch.compiler import compile_graph
    from ._dispatch.ir import _Value

    steps = index(steps)
    if not 0 < steps < 2**63 or not math.isfinite(t0) or not math.isfinite(t1):
        raise ValueError(
            "expected positive int64 step count and finite endpoints"
        )
    dt = (t1 - t0) / steps
    if not math.isfinite(dt):
        raise ValueError("nonfinite step")

    def slope(y):
        value = rhs(y)
        if not isinstance(value, _Value) or value.shape != initial.shape:
            raise ShapeError("RHS must return a matching symbolic state")
        return value

    def step(y):
        a = slope(y)
        b = slope(y + a * (dt / 2))
        c = slope(y + b * (dt / 2))
        d = slope(y + c * dt)
        return y + (a + (b + c) * 2 + d) * (dt / 6)

    with (
        Tensor(initial.shape) as state,
        compile_graph(step, state, optimize=False) as graph,
    ):
        return graph._repeat(initial, state, steps)

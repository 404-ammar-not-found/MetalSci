"""Resident sampled quadrature and fixed-step initial value integration."""
from __future__ import annotations

import math
from operator import index
from typing import Callable

from ._core.tensor import Tensor, prepare_output
from ._core.scientific import trapezoid
from .errors import ShapeError

__all__ = ['trapezoid', 'trapezoid_grid', 'rk4', 'rk4_autonomous']


def trapezoid_grid(y: Tensor, x: Tensor, *, out: Tensor | None = None) -> Tensor:
    """Signed composite trapezoidal integral of vector samples in supplied grid order."""
    if y.ndim != 1 or y.shape != x.shape or y.size < 2:
        raise ShapeError('expected matching vectors with at least two samples')
    result, _ = prepare_output((1,), out, y._buffer(), x._buffer())
    widths = x[1:] - x[:-1]
    averages = y[1:]*0.5 + y[:-1]*0.5
    return (widths * averages).sum(axis=0, out=result)


def rk4(rhs: Callable[[float, Tensor], Tensor], initial: Tensor, t0: float, t1: float, *, steps: int) -> Tensor:
    """Classical fixed-step RK4, returning only the final state. RHS must not mutate its inputs."""
    steps = index(steps)
    if steps <= 0 or not math.isfinite(t0) or not math.isfinite(t1):
        raise ValueError('expected positive step count and finite endpoints')
    dt = (t1-t0)/steps
    if not math.isfinite(dt):
        raise ValueError('nonfinite step')

    def slope(t, y):
        value = rhs(t, y)
        if not isinstance(value, Tensor) or value.shape != initial.shape:
            raise ShapeError('RHS must return a matching Tensor')
        return value

    y = initial
    for i in range(steps):
        t = t0 + i*dt
        a = slope(t, y)
        b = slope(t+dt/2, y+a*(dt/2))
        c = slope(t+dt/2, y+b*(dt/2))
        d = slope(t+dt, y+c*dt)
        y = y + (a+(b+c)*2+d)*(dt/6)
    return y


def rk4_autonomous(rhs: Callable, initial: Tensor, t0: float, t1: float, *, steps: int) -> Tensor:
    """Trace a pure time-independent rhs(y) and run fixed RK4 steps in native batches.

    The RHS must use compile_graph expressions and preserve the full state shape.
    For time-dependent functions or Python callbacks per step, use rk4 instead.
    """
    from ._dispatch.compiler import compile_graph
    from ._dispatch.ir import _Value

    steps = index(steps)
    if not 0 < steps < 2**63 or not math.isfinite(t0) or not math.isfinite(t1):
        raise ValueError('expected positive int64 step count and finite endpoints')
    dt = (t1-t0)/steps
    if not math.isfinite(dt):
        raise ValueError('nonfinite step')

    def slope(y):
        value = rhs(y)
        if not isinstance(value, _Value) or value.shape != initial.shape:
            raise ShapeError('RHS must return a matching symbolic state')
        return value

    def step(y):
        a = slope(y)
        b = slope(y+a*(dt/2))
        c = slope(y+b*(dt/2))
        d = slope(y+c*dt)
        return y + (a+(b+c)*2+d)*(dt/6)

    with Tensor(initial.shape) as state, compile_graph(step, state, optimize=False) as graph:
        return graph._repeat(initial, state, steps)

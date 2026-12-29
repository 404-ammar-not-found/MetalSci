"""Resident iterative solvers for traced expressions."""

from collections import deque
from math import isfinite
from operator import index

from .._core.creation import zeros
from .._core.mask import where
from .._core.reductions import sum_axis
from .._core.scientific import squared_sum
from .._core.tensor import Tensor
from .._dispatch.compiler import compile as compile_expression
from .._dispatch.compiler import compile_graph
from .._dispatch.ir import _Value
from .._validation import scalar


def gradient_descent(gradient, initial, *args, learning_rate, steps):
    """Trace gradient(parameters, *args) once, then replay fixed steps entirely on Metal."""
    steps = index(steps)
    rate = scalar(learning_rate)
    if not isinstance(initial, Tensor):
        raise TypeError("expected resident float32 parameters")
    if not 0 < rate < float("inf") or not 1 <= steps < 2**63:
        raise ValueError(
            "expected positive finite learning rate and positive step count"
        )

    def update(parameters, *inputs):
        direction = gradient(parameters, *inputs)
        if (
            not isinstance(direction, _Value)
            or direction.shape != parameters.shape
        ):
            raise ValueError(
                "gradient must return an expression matching the parameter shape"
            )
        return parameters - direction * rate

    with (
        Tensor(initial.shape) as state,
        compile_graph(update, state, *args) as graph,
    ):
        return graph._repeat(initial, state, steps)


def _same_shape(fn):
    def expression(p, *inputs):
        value = fn(p, *inputs)
        if not isinstance(value, _Value) or value.shape != p.shape:
            raise ValueError(
                "expected a traced expression preserving the input shape"
            )
        # A graph needs a writable result even for the identity operator.
        return value * 1 if value.op == "input" else value

    return expression


def conjugate_gradient(
    product, rhs, *args, steps=50, rtol=1e-5, inverse_diagonal=None
):
    """Solve a positive-definite linear system on Metal, independently for each RHS column.

    Supply a positive resident inverse diagonal matching rhs for Jacobi preconditioning.
    The relative tolerance uses the preconditioned residual norm.
    """
    if not isinstance(rhs, Tensor) or rhs.ndim not in (1, 2):
        raise TypeError(
            "expected a resident vector or matrix of right-hand sides"
        )
    steps = index(steps)
    if steps < 1 or not 0 < rtol < 1:
        raise ValueError("expected positive steps and 0 < rtol < 1")
    if inverse_diagonal is not None and (
        not isinstance(inverse_diagonal, Tensor)
        or inverse_diagonal.shape != rhs.shape
    ):
        raise ValueError("expected a resident inverse diagonal matching rhs")

    def precondition(r):
        if inverse_diagonal is None:
            return r, squared_sum(r, 0, parallel=True)
        z = r * inverse_diagonal
        return z, sum_axis(r * z, 0, parallel=True)

    x = zeros(rhs.shape)
    residual = rhs
    direction, norm = precondition(rhs)
    limit = norm * (rtol * rtol)
    with compile_graph(_same_shape(product), direction, *args) as graph:
        for _ in range(steps):
            image = graph.execute(direction, *args)
            active = norm > limit
            curvature = sum_axis(direction * image, 0, parallel=True)
            alpha = where(active, norm / curvature, 0)
            x = x + direction * alpha
            residual = residual - image * alpha
            scaled, updated = precondition(residual)
            beta = where(active, updated / norm, 0)
            direction = scaled + direction * beta
            norm = updated
    return x


def _dot(x, y):
    return (x * y).sum(mode="tree")


def _inverse_hessian(g, pairs):
    direction = g
    alphas = []
    for s, y, rho in reversed(pairs):
        alpha = rho * _dot(s, direction)
        alphas.append(alpha)
        direction = direction - y * alpha
    if pairs:
        _, y, rho = pairs[-1]
        direction = direction / (rho * _dot(y, y))
    for s, y, rho in pairs:
        direction = direction + s * (alphas.pop() - rho * _dot(y, direction))
    return direction


def lbfgs_metal(
    objective, gradient, initial, *args, steps=50, history=8, tol=1e-5
):
    """Minimise a sum of resident losses with Metal L-BFGS and host scalar Armijo decisions."""
    steps, history = index(steps), index(history)
    if not isinstance(initial, Tensor):
        raise TypeError("expected resident float32 parameters")
    if min(steps, history) < 1 or not 0 < tol < float("inf"):
        raise ValueError(
            "expected positive steps, history and finite positive tolerance"
        )
    evaluate = compile_expression(_same_shape(gradient))
    pairs = deque(maxlen=history)
    x = initial
    with compile_graph(objective, initial, *args) as loss:
        value = loss.execute().sum()
        g = evaluate(x, *args)
        for _ in range(steps):
            norm = _dot(g, g)
            if not isfinite(value) or not isfinite(norm):
                raise ValueError("nonfinite objective or gradient")
            if norm <= tol * tol:
                break
            direction = _inverse_hessian(g, pairs)
            slope = _dot(g, direction)
            if not isfinite(slope) or slope <= 0:
                pairs.clear()
                direction, slope = g, norm
            rate = 1.0
            for _ in range(24):
                candidate = x - direction * rate
                trial = loss.execute(candidate, *args).sum()
                if isfinite(trial) and trial <= value - 1e-4 * rate * slope:
                    break
                rate *= 0.5
            else:
                raise RuntimeError("L-BFGS line search failed")
            next_g = evaluate(candidate, *args)
            s, y = candidate - x, next_g - g
            sy = _dot(s, y)
            if not isfinite(sy):
                raise ValueError("nonfinite L-BFGS curvature")
            if sy > 0:
                pairs.append((s, y, 1 / sy))
            x, g, value = candidate, next_g, trial
    return x

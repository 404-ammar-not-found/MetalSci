"""Symbolic expression nodes and iterative topological traversal."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass

from .._core import specs
from .._validation import matrix_product
from ..dtypes import weak_scalar

_dynamic = ContextVar("dynamic_trace", default=False)


@dataclass(frozen=True, slots=True)
class BinaryMap:
    operation: str
    tail: str | None = None
    scalar: float = 0.0
    axis: int | None = None
    mean: bool = False


@dataclass(eq=False, frozen=True)
class _Value:
    _dims: tuple[int, ...]
    op: str = "input"
    args: tuple = ()

    @property
    def shape(self):
        if _dynamic.get():
            raise TypeError(
                "dynamic expressions cannot inspect concrete shapes"
            )
        return self._dims

    def _binary(self, op, other):
        specs.pointwise(op, True)
        if isinstance(other, _Value):
            shape = specs.broadcast(self._dims, other._dims)
        else:
            shape = self._dims
            other = weak_scalar(other)
        return _Value(shape, op, (self, other))

    def __add__(self, other):
        return self._binary("add", other)

    def __sub__(self, other):
        return self._binary("sub", other)

    def __mul__(self, other):
        return self._binary("mul", other)

    def __truediv__(self, other):
        return self._binary("div", other)

    def __abs__(self):
        return _Value(self._dims, "abs", (self,))

    def exp(self):
        return _Value(self._dims, "exp", (self,))

    def sqrt(self):
        return _Value(self._dims, "sqrt", (self,))

    def __neg__(self):
        return _Value(self._dims, "neg", (self,))

    # Keys in compiler maps are identities, never numerical comparisons.
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        raise TypeError("data-dependent comparisons are not traceable")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("symbolic values cannot be converted to NumPy")

    def __bool__(self):
        raise TypeError("data-dependent control flow is not traceable")

    @property
    def T(self):
        if len(self._dims) != 2:
            raise ValueError("expected matrix transpose")
        return _Value(self._dims[::-1], "transpose", (self,))

    def __matmul__(self, other):
        if not isinstance(other, _Value):
            raise TypeError("pass matrix operands as explicit graph inputs")
        if len(self._dims) == len(other._dims) == 3:
            return _Value(
                specs.batch_product(self._dims, other._dims),
                "bmm",
                (self, other),
            )
        m, _, n = matrix_product(self._dims, other._dims)
        return _Value((m, n), "matmul", (self, other))

    def std(self, axis, *, ddof=0, keepdims=False, parallel=False):
        plan = specs.moments(self._dims, axis, ddof, keepdims, True, parallel)
        return _Value(
            plan.shape,
            "std",
            (self, plan.axis, plan.ddof, bool(keepdims), bool(parallel)),
        )

    def variance(self, axis, *, ddof=0, keepdims=False, parallel=False):
        plan = specs.moments(self._dims, axis, ddof, keepdims, False, parallel)
        return _Value(
            plan.shape,
            "variance",
            (self, plan.axis, plan.ddof, bool(keepdims), bool(parallel)),
        )

    def biquad(self, coefficients):
        dims = coefficients._dims if isinstance(coefficients, _Value) else None
        specs.biquad(self._dims, dims, tracing=True)
        return _Value(self._dims, "biquad", (self, coefficients))

    def simpson(self, axis=-1, *, dx=1.0, keepdims=False):
        axis, result, _, step = specs.simpson(self._dims, axis, keepdims, dx)
        return _Value(result, "simpson", (self, axis, step, bool(keepdims)))

    def fir(self, taps):
        specs.fir(
            self._dims,
            taps._dims if isinstance(taps, _Value) else None,
            tracing=True,
        )
        return _Value(self._dims, "fir", (self, taps))

    def _axis(self, axis, mean, keepdims):
        axis, dims, _ = specs.reduction(self._dims, axis, keepdims)
        return _Value(dims, "reduce", (self, axis, mean, bool(keepdims)))

    def sum(self, axis, *, keepdims=False):
        return self._axis(axis, False, keepdims)

    def mean(self, axis, *, keepdims=False):
        return self._axis(axis, True, keepdims)


def specialise(
    root: _Value, old: list[_Value], symbols: list[_Value]
) -> _Value:
    """Reinfer all dimensions and validate constraints before lowering a dynamic trace."""
    values = dict(zip(old, symbols, strict=True))
    for node in _order(root):
        args = tuple(
            values[x] if isinstance(x, _Value) else x for x in node.args
        )
        a = args[0]
        if node.op == "reduce":
            result = a._axis(*args[1:])
        elif node.op in ("std", "variance"):
            result = getattr(a, node.op)(
                args[1], ddof=args[2], keepdims=args[3], parallel=args[4]
            )
        elif node.op == "simpson":
            result = a.simpson(args[1], dx=args[2], keepdims=args[3])
        elif node.op == "biquad":
            result = a.biquad(args[1])
        elif node.op in ("matmul", "bmm"):
            result = a @ args[1]
        elif node.op == "fir":
            result = a.fir(args[1])
        elif node.op == "transpose":
            result = a.T
        elif node.op in ("neg", "abs", "exp", "sqrt"):
            result = _Value(a.shape, node.op, (a,))
        else:
            result = a._binary(node.op, args[1])
        values[node] = result
    return values[root]


def _order(root: _Value) -> list[_Value]:
    order = []
    seen = set()
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node in seen or node.op == "input":
            continue
        if ready:
            seen.add(node)
            order.append(node)
        else:
            stack.append((node, True))
            stack.extend(
                (a, False)
                for a in reversed(node.args)
                if isinstance(a, _Value)
            )
    return order

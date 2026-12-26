"""Symbolic expression nodes and iterative topological traversal."""
from __future__ import annotations

from dataclasses import dataclass

from .._core import specs
from .._validation import matrix_product
from ..dtypes import weak_scalar


@dataclass(eq=False, frozen=True)
class _Value:
    shape: tuple[int, ...]
    op: str = 'input'
    args: tuple = ()

    def _binary(self, op, other):
        specs.pointwise(op, True)
        if isinstance(other, _Value):
            shape = specs.broadcast(self.shape, other.shape)
        else:
            shape = self.shape
            other = weak_scalar(other)
        return _Value(shape, op, (self, other))

    def __add__(self, other):
        return self._binary('add', other)

    def __sub__(self, other):
        return self._binary('sub', other)

    def __mul__(self, other):
        return self._binary('mul', other)

    def __truediv__(self, other):
        return self._binary('div', other)

    def __abs__(self):
        return _Value(self.shape, 'abs', (self,))

    def __neg__(self):
        return _Value(self.shape, 'neg', (self,))

    # Keys in compiler maps are identities, never numerical comparisons.
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        raise TypeError('data-dependent comparisons are not traceable')

    def __array__(self, dtype=None, copy=None):
        raise TypeError('symbolic values cannot be converted to NumPy')

    def __bool__(self):
        raise TypeError('data-dependent control flow is not traceable')

    @property
    def T(self):
        if len(self.shape) != 2:
            raise ValueError('expected matrix transpose')
        return _Value(self.shape[::-1], 'transpose', (self,))

    def __matmul__(self, other):
        if not isinstance(other, _Value):
            raise TypeError('pass matrix operands as explicit graph inputs')
        m, _, n = matrix_product(self.shape, other.shape)
        return _Value((m, n), 'matmul', (self, other))

    def _axis(self, axis, mean, keepdims):
        axis, dims, _ = specs.reduction(self.shape, axis, keepdims)
        return _Value(dims, 'reduce', (self, axis, mean, bool(keepdims)))

    def sum(self, axis, *, keepdims=False):
        return self._axis(axis, False, keepdims)

    def mean(self, axis, *, keepdims=False):
        return self._axis(axis, True, keepdims)


def _order(root: _Value) -> list[_Value]:
    order = []
    seen = set()
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if node in seen or node.op == 'input':
            continue
        if ready:
            seen.add(node)
            order.append(node)
        else:
            stack.append((node, True))
            stack.extend((a, False) for a in reversed(node.args) if isinstance(a, _Value))
    return order

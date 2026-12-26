"""Trace a pure expression, optimise and lower once."""
from typing import Callable

from .._core.tensor import Tensor
from .graph import Graph
from .ir import _Value
from .lowering import lower
from .passes import _optimize


def compile_graph(fn: Callable, *inputs: Tensor, optimize: bool = True, fusion: str = 'auto') -> Graph:
    """Trace arithmetic, matrix .T, @ and single-axis sum/mean. Optimize exact repeats, abs(-x) and single-use squares.

    optimize=False disables both passes. fusion='off' retains only common-subexpression
    elimination; 'force' ignores the traffic threshold but never recomputes shared squares.
    """
    if not inputs or not all(isinstance(t, Tensor) for t in inputs):
        raise TypeError('expected resident Tensor inputs')
    symbols = [_Value(t.shape) for t in inputs]
    root = fn(*symbols)
    if not isinstance(root, _Value) or root.op == 'input':
        raise TypeError('return one computed expression')
    if fusion not in ('off', 'auto', 'force'):
        raise ValueError('fusion must be off, auto or force')
    if optimize:
        root = _optimize(root, fusion)
    return lower(root, symbols, inputs, optimize=optimize and fusion != 'off')

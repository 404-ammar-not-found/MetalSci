"""Static Python lowering rules for the resident graph ABI. No imports of public ops."""
from __future__ import annotations

import math
from dataclasses import dataclass
from operator import index
from types import MappingProxyType

from ..dtypes import Precision
from .._capi import planning
from ._contracts import ROWS
from ..errors import ShapeError

Dims = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Spec:
    name: str
    opcode: int
    arity: int
    kind: str
    precision: Precision = Precision()
    backend: str = 'metal'
    flags: int = 0
    entry: str = 'graph'
    shape_rule: str = 'same'
    alias: str = 'disjoint'
    numerics: str = 'float32'


CONTRACTS = MappingProxyType({
    name: Spec(name, code, arity, kind, Precision(storage, compute, acc), backend, flags, entry,
               shape, alias, numerics)
    for name, code, arity, kind, acc, backend, flags, entry, shape, storage, compute, alias, numerics in ROWS
})
SPECS = MappingProxyType({k: v for k, v in CONTRACTS.items() if v.entry == 'graph'})
POINTWISE = MappingProxyType({k: v for k, v in SPECS.items() if v.kind == 'pointwise'})
MATMUL = SPECS['linalg.matmul']
REDUCE, MEAN, SQUARE = SPECS['sum_axis'], SPECS['mean'], SPECS['squared_sum']
TRI, NORM, INTERP = (CONTRACTS[k] for k in ('linalg.solve_triangular', 'linalg.norm', 'interp'))
DEDICATED = tuple(s for s in CONTRACTS.values() if s.opcode == -1)


def pointwise(name: str, binary: bool) -> Spec:
    spec = POINTWISE.get(name)
    if spec is None or spec.arity != 1 + binary:
        raise ValueError(f'unknown pointwise operation or incorrect operand count: {name}')
    return spec


def broadcast(a: Dims, b: Dims, *, strided: bool = False) -> Dims:
    rank = max(len(a), len(b))
    if rank > 16 and (strided or a != b):
        raise ShapeError('broadcast requires rank <= 16')
    if a == b:
        shape = a
    else:
        return planning.broadcast(a, b)
    if math.prod(shape) >= 2**32:
        raise ShapeError('broadcast requires uint32 element count')
    return shape


def reduction(shape: Dims, axis: int, keepdims: bool) -> tuple[int, Dims, tuple[int, int]]:
    axis = index(axis)
    if not -len(shape) <= axis < len(shape) or math.prod(shape) >= 2**32:
        raise ShapeError(f'invalid axis {axis} or unsupported element count for {shape}')
    axis %= len(shape)
    tail = shape[axis+1:]
    result = shape[:axis] + ((1,) if keepdims else ()) + tail
    return axis, result or (1,), (shape[axis], math.prod(tail))


def simpson(shape, axis, keepdims, dx):
    from .._validation import scalar
    axis, result, dims = reduction(shape, axis, keepdims)
    if dims[0] < 3 or dims[0] % 2 == 0:
        raise ShapeError('expected an odd sample count of at least three')
    step = scalar(dx)
    if not math.isfinite(step) or abs(step) > 3.4028234663852886e38:
        raise ValueError('expected finite float32 spacing')
    return axis, result, dims, step


def moments(shape: Dims, axis: int, ddof: int, keepdims: bool, root: bool, parallel: bool):
    axis, result, dims = reduction(shape, axis, keepdims)
    if not 0 <= index(ddof) < dims[0]:
        raise ShapeError('invalid ddof')
    spec = SPECS['std' if root else 'variance']
    return axis, result, (*dims, index(ddof)), spec.flags | (int(bool(parallel)) << 1)


def batch_product(a: Dims, b: Dims) -> Dims:
    if len(a) != 3 or len(b) != 3 or a[0] != b[0] or a[2] != b[1]:
        raise ShapeError('expected [B,M,K] and [B,K,N] with equal batch sizes')
    result = (a[0], a[1], b[2])
    if max(map(math.prod, (a, b, result))) >= 2**32:
        raise ShapeError('bmm exceeds uint32 indexing')
    return result


def reduction_code(mean: bool, parallel: bool, square: bool) -> tuple[int, int]:
    spec = MEAN if mean else REDUCE
    return (SQUARE if square else spec).opcode, spec.flags | (int(bool(parallel)) << 1)

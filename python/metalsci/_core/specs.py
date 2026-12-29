"""Static Python lowering rules for the resident graph ABI. No imports of public ops."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from operator import index
from types import MappingProxyType

from .._capi import planning
from ..dtypes import Precision
from ..errors import ShapeError
from ._contracts import GraphOp, build_specs

Dims = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Spec:
    name: str
    opcode: int
    arity: int
    kind: str
    precision: Precision = field(default_factory=Precision)
    backend: str = "metal"
    flags: int = 0
    entry: str = "graph"
    shape_rule: str = "same"
    alias: str = "disjoint"
    numerics: str = "float32"


CONTRACTS = MappingProxyType({spec.name: spec for spec in build_specs(Spec)})
SPECS = MappingProxyType(
    {k: v for k, v in CONTRACTS.items() if v.entry == "graph"}
)
POINTWISE = MappingProxyType(
    {k: v for k, v in SPECS.items() if v.kind == "pointwise"}
)
MATMUL = SPECS["linalg.matmul"]
REDUCE, MEAN, SQUARE = SPECS["sum_axis"], SPECS["mean"], SPECS["squared_sum"]
TRI = CONTRACTS["linalg.solve_triangular"]
NORM = CONTRACTS["linalg.norm"]


def pointwise(name: str, binary: bool) -> Spec:
    spec = POINTWISE.get(name)
    if spec is None or spec.arity != 1 + binary:
        raise ValueError(
            f"unknown pointwise operation or incorrect operand count: {name}"
        )
    return spec


def broadcast(a: Dims, b: Dims, *, strided: bool = False) -> Dims:
    rank = max(len(a), len(b))
    if rank > 16 and (strided or a != b):
        raise ShapeError("broadcast requires rank <= 16")
    if a != b:
        return planning.broadcast(a, b)
    if math.prod(a) >= 2**32:
        raise ShapeError("broadcast requires uint32 element count")
    return a


def reduction(
    shape: Dims, axis: int, keepdims: bool
) -> tuple[int, Dims, tuple[int, int]]:
    axis = index(axis)
    if not -len(shape) <= axis < len(shape) or math.prod(shape) >= 2**32:
        raise ShapeError(
            f"invalid axis {axis} or unsupported element count for {shape}"
        )
    axis %= len(shape)
    tail = shape[axis + 1 :]
    result = shape[:axis] + ((1,) if keepdims else ()) + tail
    return axis, result or (1,), (shape[axis], math.prod(tail))


def interpolation(query, values):
    """Float32 indices address at most 2**24 samples. Native order is table first."""
    if values.ndim != 1 or values.size > 2**24:
        raise ShapeError("expected a vector with at most 2**24 samples")
    return SPECS["interp"].opcode, values, query


def biquad(shape, coefficients, *, tracing=False):
    if coefficients != (5,):
        suffix = " as an explicit input" if tracing else ""
        raise ValueError("expected five normalised coefficients" + suffix)
    return GraphOp.BIQUAD, (shape[-1],)


def fir(shape, taps, *, tracing=False):
    if taps is None or len(taps) != 1:
        if tracing:
            raise TypeError(
                "pass a vector of FIR coefficients as a graph argument"
            )
        raise ShapeError("expected a vector of FIR coefficients")
    return SPECS["fir"].opcode, (shape[-1],)


def simpson(shape, axis, keepdims, dx):
    from .._validation import scalar

    axis, result, dims = reduction(shape, axis, keepdims)
    if dims[0] < 3 or dims[0] % 2 == 0:
        raise ShapeError("expected an odd sample count of at least three")
    step = scalar(dx)
    if not math.isfinite(step) or abs(step) > 3.4028234663852886e38:
        raise ValueError("expected finite float32 spacing")
    return axis, result, dims, step


@dataclass(frozen=True, slots=True)
class Moments:
    axis: int
    shape: Dims
    width: int
    inner: int
    ddof: int
    opcode: int
    flags: int

    @property
    def dimensions(self):
        return self.width, self.inner, self.ddof


def moments(
    shape: Dims,
    axis: int,
    ddof: int,
    keepdims: bool,
    root: bool,
    parallel: bool,
) -> Moments:
    axis, result, dims = reduction(shape, axis, keepdims)
    ddof = index(ddof)
    if not 0 <= ddof < dims[0]:
        raise ShapeError("invalid ddof")
    spec = SPECS["std" if root else "variance"]
    return Moments(
        axis,
        result,
        *dims,
        ddof,
        spec.opcode,
        spec.flags | (int(bool(parallel)) << 1),
    )


def matrix_instruction(dims, transpose_a=False, transpose_b=False):
    """MPS takes logical (M, K, N) even when either storage layout is transposed."""
    return dict(left=dims, flags=int(transpose_a) | (int(transpose_b) << 1))


def batch_product(a: Dims, b: Dims) -> Dims:
    if len(a) != 3 or len(b) != 3 or a[0] != b[0] or a[2] != b[1]:
        raise ShapeError("expected [B,M,K] and [B,K,N] with equal batch sizes")
    result = (a[0], a[1], b[2])
    if max(map(math.prod, (a, b, result))) >= 2**32:
        raise ShapeError("bmm exceeds uint32 indexing")
    return result


def reduction_code(
    mean: bool, parallel: bool, square: bool
) -> tuple[int, int]:
    spec = MEAN if mean else REDUCE
    return (SQUARE if square else spec).opcode, spec.flags | (
        int(bool(parallel)) << 1
    )

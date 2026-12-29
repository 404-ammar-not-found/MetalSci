"""Last-consumer scratch planning and frozen graph emission."""

import math
from struct import pack, unpack

from .._core._contracts import GraphOp
from .._capi.planning import slots

from .._core.tensor import Tensor
from .._core.specs import MATMUL, POINTWISE, matrix_instruction, reduction
from ..errors import ShapeError
from .graph import Graph
from .ir import BinaryMap, _Value, _order


def _map_instruction(mapping: BinaryMap, shape):
    # ew_map uses tail 4 for identity and mode bits 0/1 for reduce/mean.
    tail = POINTWISE[mapping.tail].opcode if mapping.tail is not None else 4
    width = inner = 1
    mode = 0
    if mapping.axis is not None:
        _, _, (width, inner) = reduction(shape, mapping.axis, False)
        mode = 3 if mapping.mean else 1
    return dict(
        flags=POINTWISE[mapping.operation].opcode,
        left=(width, inner, tail, mode),
        scalar=mapping.scalar,
    )


def _chain_instruction(steps):
    codes = tuple(POINTWISE[op].opcode for op, _ in steps)
    bits = tuple(unpack("=I", pack("=f", scalar))[0] for _, scalar in steps)
    return dict(left=codes, right=bits, flags=len(steps))


def lower(
    root: _Value,
    symbols: list[_Value],
    inputs: tuple[Tensor, ...],
    *,
    optimize: bool,
) -> Graph:
    order = _order(root)
    if len(order) > 1024 or any(math.prod(v.shape) >= 2**32 for v in order):
        raise ShapeError("graph exceeds node or element limit")
    ids = {v: i for i, v in enumerate(order)}
    rows = []
    for v in order:
        deps = [ids.get(a, -1) for a in v.args if isinstance(a, _Value)]
        rows.append((math.prod(v.shape), *(deps + [-1, -1])[:2]))
    live = dict(zip(symbols, inputs, strict=True))
    graph = Graph()
    positions = {symbol: i for i, symbol in enumerate(symbols)}
    parameters: list[int] = []
    for i, (v, slot) in enumerate(zip(order, slots(rows), strict=True)):
        if slot != i:
            out = live[order[slot]].reshape(v.shape)
        else:
            out = Tensor(v.shape)
            if v is not root:
                graph._scratch_bytes += out.size * 4
                graph._scratch_slots += 1
        parameters.extend(
            positions.get(a, -1) if isinstance(a, _Value) else -1
            for a in (*v.args, None)[:2]
        )
        args = [live[a] if isinstance(a, _Value) else a for a in v.args]
        if v.op == "transpose":
            graph._record(
                GraphOp.GATHER,
                args[0],
                None,
                v.shape,
                out,
                rank=2,
                left=v.shape,
                right=(1, v.shape[0]),
            )
        elif v.op == "matmul_layout":
            a, b, dims, ta, tb = args
            graph._record(
                MATMUL.opcode,
                a,
                b,
                v.shape,
                out,
                **matrix_instruction(dims, ta, tb),
            )
        elif v.op in ("fir", "bmm", "biquad", "matmul"):
            getattr(graph, v.op)(*args, out=out)
        elif v.op == "binary_map":
            a, b, mapping = args
            assert isinstance(mapping, BinaryMap)
            graph._record(
                GraphOp.BINARY_MAP,
                a,
                b,
                v.shape,
                out,
                **_map_instruction(mapping, a.shape),
            )
        elif v.op in ("std", "variance"):
            getattr(graph, v.op)(
                args[0],
                v.args[1],
                ddof=v.args[2],
                keepdims=v.args[3],
                parallel=v.args[4],
                out=out,
            )
        elif v.op == "simpson":
            graph.simpson(
                args[0], v.args[1], dx=v.args[2], keepdims=v.args[3], out=out
            )
        elif v.op == "scalar_chain":
            source, steps = args
            graph._record(
                GraphOp.SCALAR_CHAIN,
                source,
                None,
                v.shape,
                out,
                **_chain_instruction(steps),
            )
        elif v.op in ("reduce", "square_reduce"):
            graph.reduce(
                args[0],
                v.args[1],
                mean=v.args[2],
                keepdims=v.args[3],
                square=v.op == "square_reduce",
                out=out,
            )
        else:
            graph.pointwise(v.op, *args, out=out)
        live[v] = out
    graph._inputs = inputs
    graph._freeze(expression=optimize, parameters=parameters)
    return graph

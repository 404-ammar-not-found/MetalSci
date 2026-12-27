"""Last-consumer scratch planning and frozen graph emission."""
import math
from .._capi.planning import slots

from .._core.tensor import Tensor
from .._core.specs import MATMUL
from ..errors import ShapeError
from .graph import Graph
from .ir import _Value, _order


def lower(root: _Value, symbols: list[_Value], inputs: tuple[Tensor, ...], *, optimize: bool) -> Graph:
    order = _order(root)
    if len(order) > 1024 or any(math.prod(v.shape) >= 2**32 for v in order):
        raise ShapeError('graph exceeds node or element limit')
    ids = {v: i for i, v in enumerate(order)}
    rows = []
    for v in order:
        deps = [ids.get(a, -1) for a in v.args if isinstance(a, _Value)]
        rows.append((math.prod(v.shape), *(deps + [-1, -1])[:2]))
    live = dict(zip(symbols, inputs))
    graph = Graph()
    positions = {symbol: i for i, symbol in enumerate(symbols)}
    parameters: list[int] = []
    for i, (v, slot) in enumerate(zip(order, slots(rows))):
        if slot != i:
            out = live[order[slot]].reshape(v.shape)
        else:
            out = Tensor(v.shape)
            if v is not root:
                graph._scratch_bytes += out.size * 4
                graph._scratch_slots += 1
        parameters.extend(positions.get(a, -1) if isinstance(a, _Value) else -1
                          for a in (*v.args, None)[:2])
        args = [live[a] if isinstance(a, _Value) else a for a in v.args]
        if v.op == 'transpose':
            graph._record(13, args[0], None, v.shape, out, rank=2, left=v.shape,
                          right=(1, v.shape[0]))
        elif v.op == 'matmul_layout':
            a, b, flags, inner = args
            graph._record(MATMUL.opcode, a, b, v.shape, out, flags=flags,
                          left=(v.shape[0], inner, v.shape[1]))
        elif v.op == 'fir':
            graph.fir(*args, out=out)
        elif v.op == 'binary_map':
            graph._record(28, args[0], args[1], v.shape, out, flags=v.args[2],
                          left=v.args[3], scalar=v.args[4])
        elif v.op == 'bmm':
            graph.bmm(*args, out=out)
        elif v.op in ('std', 'variance'):
            getattr(graph, v.op)(args[0], v.args[1], ddof=v.args[2], keepdims=v.args[3], parallel=v.args[4], out=out)
        elif v.op == 'biquad':
            graph.biquad(*args, out=out)
        elif v.op == 'simpson':
            graph.simpson(args[0], v.args[1], dx=v.args[2], keepdims=v.args[3], out=out)
        elif v.op == 'scalar_chain':
            graph._record(24, args[0], None, v.shape, out, left=v.args[1], right=v.args[2],
                          flags=len(v.args[1]))
        elif v.op == 'matmul':
            graph.matmul(*args, out=out)
        elif v.op in ('reduce', 'square_reduce'):
            graph.reduce(args[0], v.args[1], mean=v.args[2], keepdims=v.args[3],
                         square=v.op == 'square_reduce', out=out)
        else:
            graph.pointwise(v.op, *args, out=out)
        live[v] = out
    graph._inputs = inputs
    graph._freeze(expression=optimize, parameters=parameters)
    return graph

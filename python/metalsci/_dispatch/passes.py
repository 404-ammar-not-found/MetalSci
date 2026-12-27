"""Pure rewrites on ordered, immutable expression DAGs."""
import math
from collections import Counter
from struct import pack, unpack

from .._core.specs import POINTWISE, reduction

from .ir import _Value, _order


def _profitable(source: _Value, result: _Value) -> bool:
    return 8 * math.prod(source.shape) >= 1024*1024 and math.prod(result.shape) >= 256


def _intern(root: _Value) -> _Value:
    # Intern exact ordered expressions only. Python float equality would merge
    # +0 and -0. Keys describe values after conversion to the native ABI.
    canonical: dict[_Value, _Value] = {}
    table: dict[tuple, _Value] = {}
    for v in _order(root):
        args = tuple(canonical.get(a, a) if isinstance(a, _Value) else a for a in v.args)
        key = (v.op, v.shape, *(pack('=f', a) if isinstance(a, float) else a for a in args))
        canonical[v] = table.setdefault(key, _Value(v.shape, v.op, args))
    return canonical[root]


def _binary_map(v, args, uses, fusion):
    # A pair of dense leaves fits the existing two parameter slots. Keep
    # broadcast layouts and every shared intermediate as independent nodes.
    source = v.args[0]
    if uses[source] != 1 or not (fusion == 'force' or _profitable(source, v)):
        return None
    width = inner = 1
    mode, tail, scalar = 0, 4, 0.
    if v.op == 'reduce':
        # Serial binary reductions regress on long rows even when they save traffic.
        if fusion != 'force':
            return None
        _, _, (width, inner) = reduction(source.shape, args[1], args[3])
        mode = 3 if args[2] else 1
    elif v.op in ('add', 'sub', 'mul', 'div') and isinstance(args[1], float):
        tail, scalar = POINTWISE[v.op].opcode, args[1]
    else:
        return None
    prev = args[0]
    if mode and prev.op == 'binary_map':
        a, b, code, desc, scalar = prev.args
        if desc[3] == 0:
            return _Value(v.shape, 'binary_map', (a, b, code, (width, inner, desc[2], mode), scalar))
    if prev.op not in ('add', 'sub', 'mul', 'div'):
        return None
    a, b = prev.args
    if not isinstance(b, _Value) or a.shape != b.shape or a is b:
        return None
    return _Value(v.shape, 'binary_map', (a, b, POINTWISE[prev.op].opcode,
                                          (width, inner, tail, mode), scalar))


def _optimize(root: _Value, fusion: str) -> _Value:
    root = _intern(root)
    if fusion == 'off':
        return root
    order = _order(root)
    uses = Counter(a for v in order for a in v.args if isinstance(a, _Value))
    rewritten: dict[_Value, _Value] = {}
    for v in order:
        op, args = v.op, v.args
        # Remove logical temporaries before counting last uses / allocating.
        if op == 'abs' and args[0].op == 'neg' and uses[args[0]] == 1:
            args = args[0].args
        if op == 'matmul':
            flags = sum(1 << i for i, a in enumerate(args) if a.op == 'transpose' and uses[a] == 1)
            if flags:
                op = 'matmul_layout'
                args = (*(a.args[0] if flags & (1 << i) else a for i, a in enumerate(args)),
                        flags, args[0].shape[1])
        if op == 'reduce':
            src = args[0]
            # Removing a square saves a write and a read, but few outputs
            # expose little parallelism. Never recompute a shared intermediate.
            if (src.op == 'mul' and src.args[0] is src.args[1] and uses[src] == 1
                    and (fusion == 'force' or _profitable(src, v))):
                op, args = 'square_reduce', (src.args[0], *args[1:])
        args = tuple(rewritten.get(a, a) if isinstance(a, _Value) else a for a in args)
        if op == v.op and op in ('add', 'sub', 'mul', 'div', 'reduce'):
            mapped = _binary_map(v, args, uses, fusion)
            if mapped is not None:
                rewritten[v] = mapped
                continue
        # Encode an ordered scalar-right chain, never fold constants across a
        # rounding point. Each source has one consumer, so no work is duplicated.
        if (op in ('add', 'sub', 'mul', 'div') and isinstance(args[1], float)
                and uses[v.args[0]] == 1 and (fusion == 'force' or _profitable(v, v))):
            prev = args[0]
            if prev.op == 'scalar_chain' and len(prev.args[1]) < 16:
                base, codes, bits = prev.args
            elif prev.op in ('add', 'sub', 'mul', 'div') and isinstance(prev.args[1], float):
                base = prev.args[0]
                codes = (POINTWISE[prev.op].opcode,)
                bits = (unpack('=I', pack('=f', prev.args[1]))[0],)
            else:
                rewritten[v] = _Value(v.shape, op, args)
                continue
            bits += (unpack('=I', pack('=f', args[1]))[0],)
            args = (base, codes + (POINTWISE[op].opcode,), bits)
            op = 'scalar_chain'
        rewritten[v] = _Value(v.shape, op, args)
    return rewritten[root]

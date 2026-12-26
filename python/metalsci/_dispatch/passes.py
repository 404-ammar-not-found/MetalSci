"""Pure rewrites on ordered, immutable expression DAGs."""
import math
from collections import Counter
from struct import pack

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
        rewritten[v] = _Value(v.shape, op, args)
    return rewritten[root]

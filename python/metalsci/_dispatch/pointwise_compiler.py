"""Shape-independent, typed pointwise programs over dense operands."""

from collections import Counter
from functools import lru_cache, wraps
from math import prod
from operator import index
from struct import pack, unpack

from .._capi.planning import Expression, Stages
from .._core.empty import EmptyTensor
from .._core.integer import IntTensor
from .._core.long import LongTensor
from .._core.packed import PackedTensor, promote
from .._core.specs import broadcast as broadcast_shape
from .._core.specs import reduction as reduction_shape
from .._core.tensor import Tensor
from ..dtypes import (
    PackedDType,
    _promote,
    float32,
    int32,
    int64,
    result_type,
    weak_scalar,
)
from ..errors import ShapeError


class _Operand:
    def __init__(self, op, value=0, children=()):
        self.op, self.value, self.children = op, value, children

    def sum(self, axis=-1, *, keepdims=False):
        return _Reduction(self, index(axis), bool(keepdims))

    def _binary(self, rhs, op, reverse=False):
        if isinstance(rhs, _Reduction):
            raise TypeError("sum must be terminal")
        other = rhs if isinstance(rhs, _Operand) else _Operand(-1, rhs)
        return _Operand(
            op, children=(other, self) if reverse else (self, other)
        )

    def __add__(self, rhs):
        return self._binary(rhs, 9)

    def __radd__(self, lhs):
        return self._binary(lhs, 9, True)

    def __sub__(self, rhs):
        return self._binary(rhs, 10)

    def __rsub__(self, lhs):
        return self._binary(lhs, 10, True)

    def __mul__(self, rhs):
        return self._binary(rhs, 11)

    def __rmul__(self, lhs):
        return self._binary(lhs, 11, True)

    def __truediv__(self, rhs):
        return self._binary(rhs, 12)

    def __rtruediv__(self, lhs):
        return self._binary(lhs, 12, True)

    def __bool__(self):
        raise TypeError("data-dependent control flow is not traceable")

    def __eq__(self, other):
        raise TypeError("symbolic comparison is not supported")

    def __array__(self, dtype=None, copy=None):
        raise TypeError("symbolic NumPy coercion is not supported")


class _Reduction(_Operand):
    def __init__(self, source, axis, keepdims):
        self.source, self.axis, self.keepdims = source, axis, keepdims

    def _binary(self, *args, **kwargs):
        raise TypeError("sum must be terminal")

    def sum(self, *args, **kwargs):
        raise TypeError("sum must be terminal")

    def __bool__(self):
        raise TypeError("symbolic reduction cannot control a branch")


def _partition(root):
    """Topological stages for programs exceeding the instruction or live register limit."""
    seen = set()
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        if not node.children or id(node) in seen:
            continue
        if ready:
            seen.add(id(node))
            yield node
        else:
            stack.append((node, True))
            stack.extend((child, False) for child in reversed(node.children))


def _encode(root, dag: bool):
    # Identify reused computed values by identity; loads need no register.
    seen, shared = set(), set()

    def visit(node):
        if not node.children:
            return
        key = id(node)
        if key in seen:
            shared.add(key)
            return
        seen.add(key)
        for child in node.children:
            visit(child)

    visit(root)
    if shared and not dag:
        raise ValueError(
            "shared intermediates require dag=True or compile_graph"
        )
    slots: dict[int, int] = {}

    def emit(node):
        key = id(node)
        if key in slots:
            yield 14, slots[key]
            return
        for child in node.children:
            yield from emit(child)
        yield (8 if node.op == -1 else node.op), node.value
        if key in shared:
            slots[key] = len(slots)
            yield 13, slots[key]

    return emit(root)


def _program(arity, dtype, instructions):
    codes, bits = [], []
    for op, value in instructions:
        if op in (13, 14):
            word = value
        elif dtype in (int32, int64):
            if op == 12:
                raise TypeError("integer division is not supported")
            word = index(value)
            if not -(2**31) <= word < 2**31:
                raise OverflowError("integer constant outside int32 range")
        else:
            word = unpack("=I", pack("=f", weak_scalar(value)))[0]
        codes.append(op)
        bits.append(word)
    return Expression(arity, codes, bits)


def _stage(node, inline, slots, dtype):
    operands, instructions = [], []

    def emit(child):
        if child.op == -1:
            instructions.append((8, child.value))
        elif id(child) in inline:
            for c in child.children:
                emit(c)
            instructions.append((child.op, 0))
        else:
            source = slots[id(child)] if child.children else -1 - child.op
            if source not in operands:
                operands.append(source)
            instructions.append((operands.index(source), 0))

    emit(node)
    return _program(len(operands), dtype, instructions), operands


def _stages(root, dtype, arity):
    # Inline single-use producers only. A cut leaves one value for a later
    # stage; shared producers are never copied into two instruction streams.
    order = list(_partition(root))
    uses = Counter(id(c) for node in order for c in node.children)
    cuts = {id(root)}
    groups = {}
    for node in reversed(order):
        if id(node) not in cuts:
            continue
        inline = {id(node)}
        leaves = list(node.children)
        for child in leaves:
            if len(inline) == 15:
                break
            external = {
                id(c) for c in leaves if c.op != -1 and id(c) not in inline
            }
            if len(external) >= 8:
                break
            if child.children and uses[id(child)] == 1:
                inline.add(id(child))
                leaves.extend(child.children)
        groups[id(node)] = inline
        cuts.update(
            id(c) for c in leaves if c.children and id(c) not in inline
        )
    stages, slots = [], {}
    for node in order:
        if id(node) not in cuts:
            continue
        stage = _stage(node, groups[id(node)], slots, dtype)
        slots[id(node)] = len(stages)
        stages.append(stage)
    return Stages(arity, stages)


_DENSE = (Tensor, IntTensor, LongTensor, PackedTensor, EmptyTensor)


def _validate_inputs(args, out, dag):
    if (
        not args
        or (len(args) > 8 and not dag)
        or not all(isinstance(x, _DENSE) for x in args)
    ):
        raise TypeError(
            "expected dense resident arguments; use dag=True for more than eight"
        )
    if out is not None:
        if not isinstance(out, _DENSE):
            raise TypeError("expected resident output")
        if not isinstance(out, EmptyTensor):
            target = out._buffer() if isinstance(out, Tensor) else out._live()
            if any(
                (x._buffer() if isinstance(x, Tensor) else x._live()) is target
                for x in args
                if not isinstance(x, EmptyTensor)
            ):
                raise ShapeError("compiled output aliases input")


def _empty_result(args, out, build, broadcast, promote_inputs):
    import numpy as np

    for x in args:
        if isinstance(x, EmptyTensor):
            x._check()
        else:
            x._buffer() if isinstance(x, Tensor) else x._live()
    if not broadcast and any(x.shape != args[0].shape for x in args):
        raise ShapeError("pointwise programs require equal shapes")
    dtype = np.dtype("f") if promote_inputs else args[0].dtype
    if not promote_inputs and any(x.dtype != dtype for x in args):
        if all(x.dtype in (int32, int64) for x in args) or _promote.get():
            dtype = result_type(*args)
        else:
            raise TypeError("use promote_inputs=True for mixed operands")
    _, reduction = build(len(args), dtype)
    empty = EmptyTensor(np.broadcast_shapes(*(x.shape for x in args)), dtype)
    if reduction is None:
        return empty._destination(out)
    return empty.sum(reduction[0], keepdims=reduction[1], out=out)


def _execute(program, args, shape, dtype, reduction, destination):
    if destination is not None and reduction is None:
        out = destination
    elif isinstance(dtype, PackedDType):
        out = PackedTensor._empty_half(shape, prod(shape), dtype)
    elif dtype == int64:
        out = LongTensor(shape)
    elif dtype == int32:
        out = IntTensor(shape)
    else:
        out = Tensor(shape)
    buffers = [
        x._buffer() if isinstance(x, Tensor) else x._live()
        for x in (*args, out)
    ]
    layouts = tuple(x.shape for x in args)
    target = shape if any(s != shape for s in layouts) else None
    if (
        reduction is not None
        and dtype == int32
        and isinstance(program, Expression)
    ):
        _, reduced_shape, dims = reduction_shape(shape, *reduction)
        reduced = (
            IntTensor(reduced_shape) if destination is None else destination
        )
        program.run(
            buffers[:-1], buffers[-1], target, layouts, reduced._live(), dims
        )
        return reduced
    program.run(buffers[:-1], buffers[-1], target, layouts)
    if reduction is not None:
        return out.sum(reduction[0], keepdims=reduction[1], out=destination)
    return out


def compile_pointwise(
    fn=None, *, promote_inputs=False, dag=False, broadcast=False
):
    """Fuse dense arithmetic, reusing the native schedule across shapes.

    A single dispatch takes up to eight inputs. dag=True partitions larger programs
    into ordered native stages. Use out= on calls for a disjoint reusable result.

    Enable dag for shared intermediates and broadcast for trailing axes. A terminal sum
    runs on the resident result. Homogeneous half and bfloat use Metal arithmetic;
    int32 and int64 use modular arithmetic without division.
    Set promote_inputs=True to explicitly widen mixed numeric inputs before float32 arithmetic.
    """
    if fn is None:
        return lambda function: compile_pointwise(
            function,
            promote_inputs=promote_inputs,
            dag=dag,
            broadcast=broadcast,
        )

    @lru_cache(maxsize=24)
    def build(arity, dtype):
        result = fn(*(_Operand(i) for i in range(arity)))
        reduction = None
        if isinstance(result, _Reduction):
            reduction = result.axis, result.keepdims
            result = result.source
        if not isinstance(result, _Operand):
            raise TypeError("return a pointwise expression")
        length = sum(1 for _ in _partition(result))
        if length > 15 and not dag:
            raise ValueError(
                "pointwise expression exceeds 32 instructions; use dag=True"
            )
        if arity > 8 and not length:
            raise ValueError("expected a computed result")
        if dag and (length > 15 or arity > 8):
            return _stages(result, dtype, arity), reduction
        try:
            return _program(arity, dtype, _encode(result, dag)), reduction
        except ValueError:
            if not dag:
                raise
            return _stages(result, dtype, arity), reduction

    @wraps(fn)
    def call(*args, out=None):
        _validate_inputs(args, out, dag)
        if any(isinstance(x, EmptyTensor) for x in args):
            return _empty_result(args, out, build, broadcast, promote_inputs)
        shape = args[0].shape
        if broadcast:
            for arg in args[1:]:
                shape = broadcast_shape(shape, arg.shape)
        if any(x.shape != shape for x in args) and not broadcast:
            raise ShapeError("pointwise programs require equal shapes")
        if promote_inputs:
            args = promote(*args)
        elif any(x.dtype != args[0].dtype for x in args):
            if all(isinstance(x, (IntTensor, LongTensor)) for x in args):
                args = tuple(
                    LongTensor.extend(x) if isinstance(x, IntTensor) else x
                    for x in args
                )
            elif _promote.get() and result_type(*args) == float32:
                args = promote(*args)
        dtype = args[0].dtype
        if any(x.dtype != dtype for x in args):
            raise TypeError("use promote_inputs=True for mixed operands")
        program, reduction = build(len(args), dtype)
        if out is not None:
            expected = (
                shape
                if reduction is None
                else reduction_shape(shape, *reduction)[1]
            )
            expected_type = (
                float32
                if reduction and isinstance(dtype, PackedDType)
                else dtype
            )
            if not isinstance(
                out, (Tensor, IntTensor, LongTensor, PackedTensor)
            ) or (out.shape != expected or out.dtype != expected_type):
                raise ShapeError("invalid compiled destination")
        return _execute(program, args, shape, dtype, reduction, out)

    call.cache_clear = build.cache_clear
    call.cache_info = build.cache_info
    return call

"""Owning native layouts and immutable execution plans."""

import ctypes as ct
import weakref
from functools import lru_cache

from ..errors import ExecutionError, ShapeError
from ._runtime import _bind, native_error
from .pool import accelerator
from .tensor import Node

_p, _i, _long = ct.c_void_p, ct.c_int, ct.c_int64
_dims = ct.POINTER(_long)
_create = _bind("metal_tensor_create", _p, _p, _i, _dims, _dims, _dims, _i)
_drop = _bind("metal_tensor_free", None, _p)
_shape = _bind("metal_broadcast_shape", _i, _i, _dims, _i, _dims, _dims)
_binary = _bind("metal_tensor_binary", _i, _i, _p, _p, _p)
_assign = _bind("metal_assign_slots", _i, _i, _dims, ct.POINTER(_i))
_plan = _bind(
    "metal_plan_parameters", _p, ct.POINTER(Node), _i, _i, ct.POINTER(_i)
)
_size = _bind("metal_plan_size", _i, _p)
_rebind = _bind("metal_plan_apply", _p, _p, ct.POINTER(_p), _i)
_submit = _bind("metal_plan_submit", _p, _p, _p)
_wait = _bind("metal_event_wait", _i, _p)
_release = _bind("metal_event_free", None, _p)
_free = _bind("metal_plan_free", None, _p)
_run = _bind("metal_plan_run", _i, _p, _p, _p, _long)
workspace_stat = _bind("metal_workspace_stat", ct.c_uint64, _i)


def layout(storage, shape, strides=(), offset=0):
    if accelerator:
        try:
            return accelerator._layout(storage.handle, shape, strides, offset)
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            raise ShapeError(
                f"cannot reshape or address storage with {shape}"
            ) from exc
    return Layout(storage, shape, strides or None, offset)


class _NativeOwner:
    __slots__ = ()

    def __reduce__(self):
        raise TypeError("native resources cannot be copied or serialized")


_words = ct.POINTER(ct.c_uint32)
_expr_new = _bind("metal_expression_new", _p, _i, _i, _words, _words)
_expr_run = _bind("metal_expression_run", _i, _p, _i, ct.POINTER(_p), _p)
_expr_sum = _bind(
    "metal_expression_sum",
    _i,
    _p,
    _i,
    ct.POINTER(_p),
    _p,
    _i,
    _dims,
    _p,
    _long,
    _long,
)
_expr_free = _bind("metal_expression_free", None, _p)


_dynamic_new = _bind("metal_dynamic_plan", _p, _i, _i, _i, _i)
_dynamic_run = _bind("metal_dynamic_run", _i, _p, _p, _p, _p, _dims, _long)
_dynamic_free = _bind("metal_dynamic_free", None, _p)


class DynamicPlan(_NativeOwner):
    def __init__(self, rank, product, axis, mean):
        self.rank = rank
        self.handle = _dynamic_new(rank, product, axis, mean)
        if not self.handle:
            raise ShapeError(native_error("invalid dynamic topology"))
        weakref.finalize(self, _dynamic_free, self.handle)

    def run(self, a, b, out, shape, k):
        if len(shape) != self.rank:
            raise ShapeError("dynamic rank mismatch")
        dims = (_long * self.rank)(*shape)
        if _dynamic_run(
            self.handle,
            a.handle,
            b.handle if b is not None else None,
            out.handle,
            dims,
            k,
        ):
            raise ExecutionError("dynamic execution failed")


_stages_new = _bind(
    "metal_stages_new", _p, _i, _i, ct.POINTER(_p), ct.POINTER(_i)
)
_stages_run = _bind(
    "metal_stages_run", _i, _p, _i, ct.POINTER(_p), _p, _i, _dims
)
_stages_free = _bind("metal_stages_free", None, _p)


def _broadcast_layouts(shape, layouts, arity):
    if not shape:
        return 0, None
    rank = len(shape)
    if len(layouts) != arity or any(len(layout) > rank for layout in layouts):
        raise ShapeError("invalid expression layouts")
    dims = list(shape)
    for layout in layouts:
        dims.extend((1,) * (rank - len(layout)) + layout)
    return rank, (_long * len(dims))(*dims)


class Stages(_NativeOwner):
    def __init__(self, arity, stages):
        count = len(stages)
        programs = (_p * count)(*(p.handle for p, _ in stages))
        ids = []
        for _, operands in stages:
            if not 1 <= len(operands) <= 8:
                raise ValueError("invalid stage operand count")
            ids.extend(operands)
            ids.extend([-(2**31)] * (8 - len(operands)))
        self.handle = _stages_new(
            arity, count, programs, (_i * len(ids))(*ids)
        )
        if not self.handle:
            raise ValueError(native_error("invalid DAG schedule"))
        weakref.finalize(self, _stages_free, self.handle)

    def run(self, args, out, shape, layouts):
        buffers = (_p * len(args))(*(x.handle for x in args))
        rank, dims = _broadcast_layouts(shape, layouts, len(args))
        if _stages_run(
            self.handle, len(args), buffers, out.handle, rank, dims
        ):
            raise ExecutionError("native DAG failed")


class Expression(_NativeOwner):
    def __init__(self, arity, codes, bits):
        if len(codes) != len(bits):
            raise ValueError("expected one word per instruction")
        words = ct.c_uint32 * len(codes)
        self.handle = _expr_new(arity, len(codes), words(*codes), words(*bits))
        if not self.handle:
            raise ValueError(native_error("invalid expression program"))
        weakref.finalize(self, _expr_free, self.handle)

    def run(
        self, args, out, shape=None, layouts=(), reduced=None, axis_dims=(0, 0)
    ):
        buffers = (_p * len(args))(*(x.handle for x in args))
        if shape is not None or reduced is not None:
            rank, dims = _broadcast_layouts(shape, layouts, len(args))
            status = _expr_sum(
                self.handle,
                len(args),
                buffers,
                out.handle,
                rank,
                dims,
                reduced.handle if reduced else None,
                *axis_dims,
            )
        else:
            status = _expr_run(self.handle, len(args), buffers, out.handle)
        if status:
            raise ExecutionError(native_error("expression execution failed"))


class Layout(_NativeOwner):
    __slots__ = ("handle", "shape", "strides", "offset", "__weakref__")

    def __init__(self, storage, shape, strides=None, offset=0):
        n = len(shape)
        if any(
            not -(1 << 63) <= d < 1 << 63
            for d in (*shape, *(strides or ()), offset)
        ):
            raise ShapeError("layout exceeds int64 range")
        dims = (_long * n)(*shape)
        steps = (_long * n)(*(strides or ()))
        start = _long(offset)
        self.handle = _create(
            storage.handle,
            n,
            dims,
            steps,
            ct.byref(start),
            strides is not None,
        )
        if not self.handle:
            raise ShapeError(
                native_error(f"cannot reshape or address storage with {shape}")
            )
        weakref.finalize(self, _drop, self.handle)
        self.shape, self.strides, self.offset = (
            tuple(dims),
            tuple(steps),
            start.value,
        )


@lru_cache(512)
def broadcast(a, b):
    dims = (_long * max(len(a), len(b)))()
    if _shape(
        len(a), (_long * len(a))(*a), len(b), (_long * len(b))(*b), dims
    ):
        raise ShapeError(
            f"cannot broadcast {a} with {b}: rank <= 16 and uint32 count required"
        )
    return tuple(dims)


def binary(op, a, b, out):
    if a is None or b is None:
        raise ExecutionError("closed layout")
    if _binary(op, a.handle, b.handle, out.handle):
        raise ExecutionError("native iterator failed")


def slots(rows):
    n = len(rows)
    result = (_i * n)()
    if _assign(
        n, (_long * (3 * n))(*(i for row in rows for i in row)), result
    ):
        raise ShapeError("invalid execution order")
    return list(result)


class Completion(_NativeOwner):
    def __init__(self, plan, after):
        self.handle = _submit(plan.handle, after.handle if after else None)
        if not self.handle:
            raise ExecutionError(native_error("graph submission failed"))
        weakref.finalize(self, _release, self.handle)

    def wait(self):
        if _wait(self.handle):
            raise ExecutionError("asynchronous graph or dependency failed")


class Plan(_NativeOwner):
    def bind(self, inputs):
        plan = Plan.__new__(Plan)
        handles = (_p * len(inputs))(*(x.handle for x in inputs))
        plan.handle = _rebind(self.handle, handles, len(inputs))
        if not plan.handle:
            raise ShapeError(
                native_error("invalid binding or alias of a graph destination")
            )
        weakref.finalize(plan, _free, plan.handle)
        return plan

    @property
    def count(self):
        return _size(self.handle)

    def __init__(self, nodes, expression=False, parameters=None):
        slots = (
            None
            if parameters is None
            else (_i * (2 * len(nodes)))(*parameters)
        )
        self.handle = _plan(
            (Node * len(nodes))(*nodes), len(nodes), expression, slots
        )
        if not self.handle:
            raise ExecutionError(native_error("native graph creation failed"))
        weakref.finalize(self, _free, self.handle)

    def run(self, initial=None, state=None, steps=1):
        if _run(
            self.handle,
            initial and initial.handle,
            state and state.handle,
            steps,
        ):
            raise ExecutionError("native graph failed")

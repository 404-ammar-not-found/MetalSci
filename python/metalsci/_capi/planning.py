"""Owning native layouts and immutable execution plans."""
import ctypes as ct
from functools import lru_cache

from ..errors import ShapeError, ExecutionError
from ._runtime import _bind
from .tensor import Node
from .pool import accelerator

_p, _i, _long = ct.c_void_p, ct.c_int, ct.c_int64
_dims = ct.POINTER(_long)
_create = _bind('metal_tensor_create', _p, _p, _i, _dims, _dims, _dims, _i)
_drop = _bind('metal_tensor_free', None, _p)
_shape = _bind('metal_broadcast_shape', _i, _i, _dims, _i, _dims, _dims)
_binary = _bind('metal_tensor_binary', _i, _i, _p, _p, _p)
_assign = _bind('metal_assign_slots', _i, _i, _dims, ct.POINTER(_i))
_plan = _bind('metal_plan_parameters', _p, ct.POINTER(Node), _i, _i, ct.POINTER(_i))
_size = _bind('metal_plan_size', _i, _p)
_rebind = _bind('metal_plan_apply', _p, _p, ct.POINTER(_p), _i)
_submit = _bind('metal_plan_submit', _p, _p, _p)
_wait = _bind('metal_event_wait', _i, _p)
_release = _bind('metal_event_free', None, _p)
_free = _bind('metal_plan_free', None, _p)
_run = _bind('metal_plan_run', _i, _p, _p, _p, _long)
workspace_stat = _bind('metal_workspace_stat', ct.c_uint64, _i)


def layout(storage, shape, strides=(), offset=0):
    if accelerator:
        try:
            return accelerator._layout(storage.handle, shape, strides, offset)
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            raise ShapeError(f'cannot reshape or address storage with {shape}') from exc
    return Layout(storage, shape, strides or None, offset)


class _NativeOwner:
    __slots__ = ()

    def __reduce__(self):
        raise TypeError('native resources cannot be copied or serialized')


class Layout(_NativeOwner):
    __slots__ = ('handle', 'shape', 'strides', 'offset')

    def __init__(self, storage, shape, strides=None, offset=0):
        n = len(shape)
        if any(not -(1 << 63) <= d < 1 << 63 for d in (*shape, *(strides or ()), offset)):
            raise ShapeError('layout exceeds int64 range')
        dims = (_long*n)(*shape)
        steps = (_long*n)(*(strides or ()))
        start = _long(offset)
        self.handle = _create(storage.handle, n, dims, steps, ct.byref(start), strides is not None)
        if not self.handle:
            raise ShapeError(f'cannot reshape or address storage with {shape}')
        self.shape, self.strides, self.offset = tuple(dims), tuple(steps), start.value

    def __del__(self, drop=_drop):
        if getattr(self, 'handle', None):
            drop(self.handle)


@lru_cache(512)
def broadcast(a, b):
    dims = (_long*max(len(a), len(b)))()
    if _shape(len(a), (_long*len(a))(*a), len(b), (_long*len(b))(*b), dims):
        raise ShapeError(f'cannot broadcast {a} with {b}: rank <= 16 and uint32 count required')
    return tuple(dims)


def binary(op, a, b, out):
    if a is None or b is None:
        raise ExecutionError('closed layout')
    if _binary(op, a.handle, b.handle, out.handle):
        raise ExecutionError('native iterator failed')


def slots(rows):
    n = len(rows)
    result = (_i*n)()
    if _assign(n, (_long*(3*n))(*(i for row in rows for i in row)), result):
        raise ShapeError('invalid execution order')
    return list(result)


class Completion(_NativeOwner):
    def __init__(self, plan, after):
        self.handle = _submit(plan.handle, after.handle if after else None)
        if not self.handle:
            raise ExecutionError('graph submission failed')

    def wait(self):
        if _wait(self.handle):
            raise ExecutionError('asynchronous graph or dependency failed')

    def __del__(self, release=_release):
        if getattr(self, 'handle', None):
            release(self.handle)


class Plan(_NativeOwner):
    def bind(self, inputs):
        plan = Plan.__new__(Plan)
        handles = (_p*len(inputs))(*(x.handle for x in inputs))
        plan.handle = _rebind(self.handle, handles, len(inputs))
        if not plan.handle:
            raise ShapeError('invalid binding or alias of a graph destination')
        return plan

    @property
    def count(self):
        return _size(self.handle)

    def __init__(self, nodes, expression=False, parameters=None):
        slots = None if parameters is None else (_i*(2*len(nodes)))(*parameters)
        self.handle = _plan((Node*len(nodes))(*nodes), len(nodes), expression, slots)
        if not self.handle:
            raise ExecutionError('native graph creation failed')

    def run(self, initial=None, state=None, steps=1):
        if _run(self.handle, initial and initial.handle, state and state.handle, steps):
            raise ExecutionError('native graph failed')

    def __del__(self, free=_free):
        if getattr(self, 'handle', None):
            free(self.handle)

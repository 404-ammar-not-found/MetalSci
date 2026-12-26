"""Ordered dataflow over explicit resident destinations; no global tracing state."""
from __future__ import annotations

import math
from threading import Lock

from .._core import specs
from .._capi.planning import Completion, Plan
from .._capi.buffers import DeviceBuffer

from .._capi import tensor as native
from .._core.tensor import Tensor, prepare_output
from .._validation import Scalar, matrix_product, scalar
from ..errors import ClosedTensorError, ShapeError


class Event:
    """A submitted graph. Wait before reading or reusing its output."""

    def __init__(self, completion: Completion, output: Tensor):
        self._completion = completion
        self._output = output
        self._waited = False

    def wait(self) -> Tensor:
        """Wait for dependencies and GPU completion; propagate failures."""
        try:
            self._completion.wait()
        finally:
            self._waited = True
        return self._output


class Graph:
    """Record ordered writes to existing tensors. Replay synchronously or submit an Event."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._tensors: list[Tensor] = []
        self._nodes: list[native.Node] = []
        self._compiled: Plan | None = None
        self._count = 0
        self._inputs: tuple[Tensor, ...] = ()
        self._pending: Event | None = None
        self._closed = False
        self._scratch_bytes = 0
        self._scratch_slots = 0

    @property
    def scratch_bytes(self) -> int:
        return self._scratch_bytes

    def explain(self) -> dict[str, int]:
        """Logical plan counts, not hardware counters or MPS internal dispatches."""
        with self._lock:
            if self._closed:
                raise ClosedTensorError('closed graph')
            return dict(nodes=self.node_count, parameters=len(self._inputs),
                        scratch_bytes=self._scratch_bytes, scratch_slots=self._scratch_slots,
                        submissions=int(bool(self.node_count)))

    def _freeze(self, expression: bool = False) -> None:
        pins = [t._buffer() for t in self._tensors]
        self._compiled = Plan(self._nodes, expression)
        self._count = self._compiled.count
        self._nodes.clear()
        del pins
        self._tensors = list(dict.fromkeys(self._tensors[:-1])) + self._tensors[-1:]

    def _record(self, op: int, a: Tensor, b: Tensor | None, shape: tuple[int, ...],
                out: Tensor, **params) -> Tensor:
        with self._lock:
            if self._closed or self._compiled is not None:
                raise RuntimeError('graph closed or already executed')
            if len(self._nodes) >= 1024 or math.prod(shape) >= 2**32:
                raise ShapeError('graph limited to 1024 nodes and uint32 element counts')
            if not isinstance(out, Tensor):
                raise TypeError('graph requires explicit Tensor destinations')
            left, right = a._buffer(), b._buffer() if b is not None else None
            _, target = prepare_output(shape, out, left, right)
            self._nodes.append(native.node(op, left, right, target, **params))
            self._tensors.extend((a, out) if b is None else (a, b, out))
            return out

    def matmul(self, a: Tensor, b: Tensor, *, out: Tensor) -> Tensor:
        """Record a two-dimensional MPS product."""
        dims = matrix_product(a.shape, b.shape)
        return self._record(specs.MATMUL.opcode, a, b, (dims[0], dims[2]), out, left=dims)

    def pointwise(self, name: str, a: Tensor, b: Tensor | Scalar | None = None, *, out: Tensor) -> Tensor:
        """Record unary, scalar-right or broadcast binary arithmetic."""
        op = specs.pointwise(name, b is not None).opcode
        if not isinstance(b, Tensor):
            return self._record(op, a, None, a.shape, out, scalar=0 if b is None else scalar(b))
        if a.shape == b.shape:
            return self._record(op, a, b, a.shape, out)
        shape = specs.broadcast(a.shape, b.shape)
        rank = len(shape)
        return self._record(op, a, b, shape, out, rank=rank,
                            left=(1,)*(rank-a.ndim)+a.shape, right=(1,)*(rank-b.ndim)+b.shape)

    def reduce(self, a: Tensor, axis: int, *, out: Tensor, mean: bool = False,
               square: bool = False, parallel: bool = False, keepdims: bool = False) -> Tensor:
        """Record compensated sum or mean, optionally fusing a square or changing reduction order."""
        _, shape, dims = specs.reduction(a.shape, axis, keepdims)
        op, flags = specs.reduction_code(mean, parallel, square)
        return self._record(op, a, None, shape, out, left=dims, flags=flags)

    def variance(self, x: Tensor, axis: int, *, out: Tensor, ddof: int = 0,
                 keepdims: bool = False) -> Tensor:
        """Record a two-pass compensated variance with no full-size intermediate."""
        from operator import index
        _, shape, dims = specs.reduction(x.shape, axis, keepdims)
        if not 0 <= index(ddof) < dims[0]:
            raise ShapeError('invalid ddof')
        return self._record(specs.SPECS['variance'].opcode, x, None, shape, out, left=(*dims, index(ddof)))

    def trapezoid(self, x: Tensor, axis: int = -1, *, out: Tensor, dx: float = 1.,
                  keepdims: bool = False) -> Tensor:
        """Record uniform-grid quadrature."""
        _, shape, dims = specs.reduction(x.shape, axis, keepdims)
        if dims[0] < 2:
            raise ShapeError('need at least two samples')
        return self._record(specs.SPECS['trapezoid'].opcode, x, None, shape, out, left=dims, scalar=scalar(dx))

    def interp(self, q: Tensor, values: Tensor, *, out: Tensor) -> Tensor:
        """Record clamped linear interpolation at fractional sample indices."""
        if values.ndim != 1 or values.size > 2**24:
            raise ShapeError('expected a vector with at most 2**24 samples')
        return self._record(specs.INTERP.opcode, values, q, q.shape, out)

    @property
    def node_count(self) -> int:
        return self._count or len(self._nodes)

    def _prepare(self, inputs: tuple[Tensor, ...]) -> Plan:
        if self._closed:
            raise ClosedTensorError('closed graph')
        if not self.node_count:
            raise ValueError('empty graph')
        if self._pending and not self._pending._waited:
            raise RuntimeError('wait for the previous submission before replay')
        self._pending = None
        for t in self._tensors:
            t._buffer()
        if self._compiled is None:
            self._freeze()
        assert self._compiled is not None
        if not inputs:
            return self._compiled
        if len(inputs) != len(self._inputs):
            raise ShapeError('expected all compiled graph inputs')
        replacements: dict[DeviceBuffer, DeviceBuffer] = {}
        for old, new in zip(self._inputs, inputs):
            if not isinstance(new, Tensor) or old.shape != new.shape:
                raise ShapeError('expected matching resident input shapes')
            src, dst = old._buffer(), new._buffer()
            if replacements.setdefault(src, dst) is not dst:
                raise ShapeError('shared input bindings must agree')
        return self._compiled.bind(replacements)

    def execute(self, *inputs: Tensor) -> Tensor:
        """Run synchronously. Optionally substitute all compiled inputs for this call."""
        with self._lock:
            self._prepare(inputs).run()
            return self._tensors[-1]

    def submit(self, *inputs: Tensor, after: Event | None = None) -> Event:
        """Enqueue without waiting. Use distinct graphs for concurrent submissions."""
        if after is not None and not isinstance(after, Event):
            raise TypeError('expected an Event dependency')
        with self._lock:
            plan = self._prepare(inputs)
            completion = Completion(plan, after._completion if after else None)
            self._pending = Event(completion, self._tensors[-1])
            return self._pending

    def _repeat(self, initial: Tensor, state: Tensor, steps: int) -> Tensor:
        """Internal recurrence for freshly compiled, single-state expressions only."""
        with self._lock:
            if self._closed or self._compiled is None:
                raise ClosedTensorError('expected a frozen graph')
            result = self._tensors[-1]
            if initial.shape != state.shape or result.shape != state.shape:
                raise ShapeError('recurrence must preserve shape')
            pins = [t._buffer() for t in self._tensors]
            self._compiled.run(initial._buffer(), state._buffer(), steps)
            del pins
            return result

    def close(self) -> None:
        """Release references without closing caller-owned tensors."""
        with self._lock:
            self._closed = True
            self._inputs = ()
            self._pending = None
            self._count = 0
            self._compiled = None
            self._scratch_bytes = 0
            self._nodes.clear()
            self._tensors.clear()

    def __enter__(self) -> Graph:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

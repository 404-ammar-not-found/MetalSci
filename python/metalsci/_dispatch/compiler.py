"""Trace a pure expression, optimise and lower once."""

from collections import OrderedDict
from collections.abc import Callable
from functools import update_wrapper
from operator import index
from threading import RLock
from typing import Literal

import numpy as np

from .._capi.planning import DynamicPlan
from .._capi.tensor import copy
from .._core.specs import batch_product, reduction
from .._core.tensor import Tensor, prepare_output
from .._validation import matrix_product
from .graph import Graph
from .ir import _dynamic, _Value, specialise
from .lowering import lower
from .passes import _optimize
from .timing import compare_schedules


def compile_graph(
    fn: Callable, *inputs: Tensor, optimize: bool = True, fusion: str = "auto"
) -> Graph:
    """Trace arithmetic, matrix .T, matrix or batched @ and single-axis sum/mean/std.

    Optimise exact repeats, abs(-x), scalar chains and single-use squares.

    optimize=False disables both passes. fusion='off' retains only common-subexpression
    elimination; 'force' ignores the traffic threshold for single-use square
    reductions and scalar-right chains without duplicating shared operations.
    """
    if not inputs or not all(isinstance(t, Tensor) for t in inputs):
        raise TypeError("expected resident Tensor inputs")
    symbols = [_Value(t.shape) for t in inputs]
    root = fn(*symbols)
    if not isinstance(root, _Value) or root.op == "input":
        raise TypeError("return one computed expression")
    if fusion not in ("off", "auto", "force"):
        raise ValueError("fusion must be off, auto or force")
    if optimize:
        root = _optimize(root, fusion)
    return lower(root, symbols, inputs, optimize=optimize and fusion != "off")


def _tune(root, symbols, inputs) -> Graph:
    """Measure completed execution. Reject candidates that change even one output bit."""
    baseline = lower(_optimize(root, "off"), symbols, inputs, optimize=False)
    candidate = None
    try:
        candidate = lower(
            _optimize(root, "force"), symbols, inputs, optimize=True
        )
        if baseline.explain()["nodes"] <= candidate.explain()["nodes"]:
            candidate.close()
            return baseline
        ref = baseline.execute(*inputs).numpy().view(np.uint32)
        actual = candidate.execute(*inputs).numpy().view(np.uint32)
        if not np.array_equal(actual, ref):
            candidate.close()
            return baseline
        plans = (baseline, candidate)
        choose, _, _ = compare_schedules(
            lambda fused: plans[int(fused)].execute(*inputs), "fused", 11
        )
        winner = int(choose)
        plans[1 - winner].close()
        return plans[winner]
    except Exception:
        baseline.close()
        if candidate is not None:
            candidate.close()
        raise


class CompiledFunction:
    """Per-function LRU of resident graphs. Each call returns an independent GPU copy."""

    def __init__(
        self,
        fn: Callable,
        maxsize: int,
        fusion: str,
        dynamic: bool | Literal["ranks"],
    ):
        update_wrapper(self, fn, updated=())
        self._fn = fn
        self._dynamic = dynamic
        self._traces: OrderedDict[
            tuple[int, ...], tuple[list[_Value], _Value]
        ] = OrderedDict()
        self._maxsize = index(maxsize)
        if self._maxsize < 1:
            raise ValueError("maxsize must be positive")
        self._fusion = fusion
        self._lock = RLock()
        self._plans: OrderedDict[tuple, Graph] = OrderedDict()
        self._hits = self._misses = 0

    def _build(self, inputs: tuple[Tensor, ...]) -> Graph:
        if not self._dynamic and self._fusion != "measure":
            return compile_graph(self._fn, *inputs, fusion=self._fusion)
        symbols = [_Value(t.shape) for t in inputs]
        ranks = tuple(t.ndim for t in inputs)
        if (
            self._dynamic is True
            and self._traces
            and ranks not in self._traces
        ):
            raise ValueError("dynamic trace requires fixed argument ranks")
        if not self._dynamic or ranks not in self._traces:
            token = _dynamic.set(bool(self._dynamic))
            try:
                root = self._fn(*symbols)
            finally:
                _dynamic.reset(token)
            if not isinstance(root, _Value) or root.op == "input":
                raise TypeError("return one computed expression")
            if self._dynamic:
                self._traces[ranks] = symbols, root
                if len(self._traces) > self._maxsize:
                    self._traces.popitem(last=False)
        else:
            old, template = self._traces[ranks]
            self._traces.move_to_end(ranks)
            root = specialise(template, old, symbols)
        if self._fusion == "measure":
            return _tune(root, symbols, inputs)
        return lower(
            _optimize(root, self._fusion),
            symbols,
            inputs,
            optimize=self._fusion != "off",
        )

    def __call__(self, *inputs: Tensor, out: Tensor | None = None) -> Tensor:
        if not inputs or not all(isinstance(t, Tensor) for t in inputs):
            raise TypeError("expected resident Tensor inputs")
        key = tuple(t.shape for t in inputs)
        # A graph owns one writable set of temporaries. Keep replay and the
        # snapshot together, including when native calls release the GIL.
        with self._lock:
            graph = self._plans.get(key)
            if graph is None:
                graph = self._build(inputs)
                self._plans[key] = graph
                self._misses += 1
                if len(self._plans) > self._maxsize:
                    self._plans.popitem(last=False)[1].close()
            else:
                self._hits += 1
                self._plans.move_to_end(key)
            value = graph.execute(*inputs)
            result, target = prepare_output(
                value.shape, out, *(t._buffer() for t in inputs)
            )
            copy(value._buffer(), target)
            return result

    def cache_info(self) -> dict[str, int]:
        """Report trace misses, replay hits and cached shape count."""
        with self._lock:
            return dict(
                hits=self._hits,
                misses=self._misses,
                size=len(self._plans),
                maxsize=self._maxsize,
            )

    def cache_clear(self) -> None:
        """Release cached plans, including their example storage and scratch."""
        with self._lock:
            for graph in self._plans.values():
                graph.close()
            self._plans.clear()
            self._traces.clear()
            self._hits = self._misses = 0


class MatrixReductionPlan:
    """One native topology across shapes for dense float32 products and/or axis reductions."""

    def __init__(
        self,
        rank: int,
        *,
        product: bool = True,
        operation: str | None = None,
        axis: int = -1,
        keepdims: bool = False,
    ):
        rank = index(rank)
        if not 1 <= rank <= 16 or (product and rank not in (2, 3)):
            raise ValueError("invalid rank for this topology")
        if operation not in (None, "sum", "mean") or (
            not product and operation is None
        ):
            raise ValueError("expected a product, sum or mean")
        self._axis = (
            reduction((1,) * rank, axis, keepdims)[0] if operation else -1
        )
        self._rank, self._product, self._keep = rank, product, keepdims
        self._plan = DynamicPlan(
            rank, product, self._axis, operation == "mean"
        )

    def __call__(self, a: Tensor, b: Tensor | None = None) -> Tensor:
        if (
            not isinstance(a, Tensor)
            or a.ndim != self._rank
            or self._product != (b is not None)
        ):
            raise ValueError("input rank or arity mismatch")
        source, right, shape = a._buffer(), None, a.shape
        if b is not None:
            if not isinstance(b, Tensor):
                raise TypeError("expected dense float32 matrices")
            right = b._buffer()
            if self._rank == 3:
                shape = batch_product(a.shape, b.shape)
            else:
                m, _, n = matrix_product(a.shape, b.shape)
                shape = (m, n)
        result = Tensor(
            reduction(shape, self._axis, self._keep)[1]
            if self._axis >= 0
            else shape
        )
        self._plan.run(source, right, result._buffer(), shape, a.shape[-1])
        return result


def compile(
    fn: Callable | None = None,
    *,
    maxsize: int = 4,
    fusion: str = "auto",
    dynamic: bool | Literal["ranks"] = False,
):
    """Cache float32 plans by shape. Dynamic mode reuses one trace across sizes at fixed ranks.

    With dynamic='ranks' cache one trace for each argument-rank signature.
    Clear the cache if captured constants change. Dynamic traces cannot inspect input shapes.
    Explicit fusion='measure' times two plans and downloads both outputs once on a cache miss.
    """
    if type(dynamic) is not bool and dynamic != "ranks":
        raise ValueError("dynamic must be False, True or 'ranks'")
    if fusion not in ("off", "auto", "force", "measure"):
        raise ValueError("fusion must be off, auto, force or measure")

    def decorate(function: Callable) -> CompiledFunction:
        return CompiledFunction(function, maxsize, fusion, dynamic)

    return decorate if fn is None else decorate(fn)

"""Synchronous pair scoring and row selection."""

import weakref
from ctypes import POINTER, byref, c_double, c_int, c_void_p

from ..errors import ExecutionError, ShapeError
from ._runtime import _bind, native_error
from .planning import _NativeOwner

_spatial = _bind("metal_l2_search", c_int, *([c_int] * 5 + [c_void_p] * 5))
_train = _bind("metal_train_ivf", c_int, *([c_int] * 4 + [c_void_p] * 4))
_ivf = _bind("metal_ivf", c_int, *([c_int] * 6 + [c_void_p] * 7))
_create = _bind(
    "metal_search_create",
    c_int,
    *([c_int] * 5 + [c_void_p] * 2),
    POINTER(c_void_p),
)
_replay = _bind(
    "metal_search_run", c_int, *([c_void_p] * 4), POINTER(c_double), c_int
)
_free = _bind("metal_search_free", None, c_void_p)


class Search(_NativeOwner):
    def __init__(self, metric, rows, count, width, k, database, norms):
        self._handle = c_void_p()
        status = _create(
            metric,
            rows,
            count,
            width,
            k,
            database.handle,
            norms.handle if norms is not None else None,
            byref(self._handle),
        )
        if self._handle:
            weakref.finalize(self, _free, self._handle.value)
        _check(status)

    def run(self, queries, values, indices, profile, split):
        times = (c_double * 5)() if profile else None
        _check(
            _replay(
                self._handle,
                queries.handle,
                values.handle,
                indices.handle,
                times,
                split,
            )
        )
        if times is not None:
            keys = (
                "gpu_ms",
                "norms_ms",
                "product_ms",
                "selection_ms",
                "merge_ms",
            )
            return {
                key: value * 1000
                for key, value in zip(keys, times, strict=True)
                if split or key == "gpu_ms"
            }
        return None


def train_ivf(n, width, lists, steps, data, centers, offsets, order):
    _check(
        _train(
            n,
            width,
            lists,
            steps,
            data.handle,
            centers.handle,
            offsets.handle,
            order.handle,
        )
    )


def search_lists(
    rows,
    count,
    width,
    lists,
    probes,
    k,
    q,
    db,
    offsets,
    order,
    selected,
    out,
    ids,
):
    status = _ivf(
        rows,
        count,
        width,
        lists,
        probes,
        k,
        q.handle,
        db.handle,
        offsets.handle,
        order.handle,
        selected.handle,
        out.handle,
        ids.handle,
    )
    _check(status)


def run(
    metric, rows, count, width, k, queries, database, values, indices, norms
):
    status = _spatial(
        metric,
        rows,
        count,
        width,
        k,
        queries.handle,
        database.handle if database is not None else None,
        norms.handle if norms is not None else None,
        values.handle,
        indices.handle if indices is not None else None,
    )
    _check(status)


def _check(status):
    if status == 2:
        raise ShapeError(native_error("invalid spatial buffers"))
    if status == 3:
        raise ValueError(native_error("nonfinite score or zero cosine norm"))
    if status:
        raise ExecutionError(native_error("Metal spatial operation failed"))

"""Synchronous pair scoring and row selection."""

from ctypes import c_int, c_void_p

from ..errors import ExecutionError, ShapeError
from ._runtime import _bind

_spatial = _bind("metal_spatial", c_int, *([c_int] * 5 + [c_void_p] * 4))
_train = _bind("metal_train_ivf", c_int, *([c_int] * 4 + [c_void_p] * 4))
_ivf = _bind("metal_ivf", c_int, *([c_int] * 6 + [c_void_p] * 7))


def train_ivf(n, width, lists, steps, data, centers, offsets, order):
    _check(
        _train(n, width, lists, steps, data.handle, centers.handle, offsets.handle, order.handle)
    )


def search_lists(rows, count, width, lists, probes, k, q, db, offsets, order, selected, out, ids):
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


def run(metric, rows, count, width, k, queries, database, values, indices):
    status = _spatial(
        metric,
        rows,
        count,
        width,
        k,
        queries.handle,
        database.handle if database is not None else None,
        values.handle,
        indices.handle if indices is not None else None,
    )
    _check(status)


def _check(status):
    if status == 2:
        raise ShapeError("invalid spatial buffers")
    if status == 3:
        raise ValueError("nonfinite score or zero cosine norm")
    if status:
        raise ExecutionError("Metal spatial operation failed")

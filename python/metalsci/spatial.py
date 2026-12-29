"""Dense float32 pair scores and stable last-axis selection on Metal."""

from math import prod
from operator import index
from types import MappingProxyType

from ._capi import spatial
from ._core.creation import tensor
from ._core.integer import IntTensor
from ._core.tensor import Tensor
from .errors import ShapeError

__all__ = ("cdist", "topk")

_METRICS = MappingProxyType(
    {"sqeuclidean": 0, "euclidean": 1, "cosine": 2, "inner_product": 3}
)


def _matrix(x):
    data = x if isinstance(x, Tensor) else tensor(x)
    if data.ndim != 2:
        raise ShapeError("expected a nonempty matrix of row vectors")
    return data


def _metric(name):
    if name not in _METRICS:
        raise ValueError(f"expected one of {tuple(_METRICS)}")
    return _METRICS[name]


def _check_search(rows, count, width, k):
    if (
        rows < 1
        or max(rows, count, width) >= 2**31
        or max(rows * width, count * width) >= 2**32
    ):
        raise ShapeError("invalid spatial dimensions or indexing limits")
    if k is not None and not 1 <= k <= min(count, 32):
        raise ShapeError("k must be between 1 and min(32, candidate count)")
    if rows * (count if k is None else k) >= 2**32:
        raise ShapeError("spatial output exceeds indexing limits")


def _scores(q, db, metric, k=None, norms=None):
    rows = prod(q.shape[:-1])
    if db is None:
        count, width = q.shape[-1], 1
    else:
        count, width = db.shape
        if width != q.shape[1]:
            raise ShapeError("feature counts differ")
    _check_search(rows, count, width, k)
    if db is None and q.size >= 2**32:
        raise ShapeError("spatial input exceeds indexing limits")
    shape = (*q.shape[:-1], count if k is None else k)
    values = Tensor(shape)
    ids = IntTensor(shape) if k is not None else None
    spatial.run(
        metric,
        rows,
        count,
        width,
        k or 0,
        q._buffer(),
        db._buffer() if db is not None else None,
        values._buffer(),
        ids._live() if ids is not None else None,
        norms._buffer() if norms is not None else None,
    )
    if ids is None:
        return values
    return values, ids


def cdist(x, y, metric="euclidean"):
    """Return all row pairs as a resident matrix, or NumPy for two host inputs.

    Metrics: euclidean, sqeuclidean, cosine (distance), inner_product (similarity).
    """
    result = _scores(_matrix(x), _matrix(y), _metric(metric))
    return (
        result
        if isinstance(x, Tensor) or isinstance(y, Tensor)
        else result.numpy()
    )


def topk(x, k, *, largest=True):
    """Return sorted values and int32 indices on the last axis, lower index first on ties."""
    k = index(k)
    data = x if isinstance(x, Tensor) else tensor(x)
    values, ids = _scores(data, None, 5 if largest else 4, k)
    return (
        (values, ids)
        if isinstance(x, Tensor)
        else (values.numpy(), ids.numpy())
    )

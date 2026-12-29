"""Exact and inverted-file search and uniform nearest-neighbour prediction."""

from operator import index
from threading import Lock
from time import perf_counter_ns

import numpy as np

from ._capi.spatial import Search, search_lists, train_ivf
from ._capi.tensor import copy
from ._core.arrays import take
from ._core.creation import tensor
from ._core.integer import IntTensor
from ._core.scientific import squared_sum
from ._core.tensor import Tensor
from ._validation import real_array, require_finite
from .errors import ShapeError
from .spatial import _check_search, _matrix, _metric, _scores

__all__ = (
    "IVFIndex",
    "FlatIndex",
    "SearchPlan",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
)


class FlatIndex:
    """Snapshot a matrix on Metal. Row numbers are permanent vector IDs."""

    def __init__(self, vectors, *, metric="euclidean"):
        self._metric = _metric(metric)
        data = _matrix(vectors)
        if isinstance(vectors, Tensor):
            self._vectors = Tensor(data.shape)
            copy(data._buffer(), self._vectors._buffer())
        else:
            self._vectors = data
        self._norms = None
        if (
            self._metric < 2
            and data.shape[0] >= 4096
            and 128 <= data.shape[1] <= 2048
            and data.shape[1] % 4 == 0
        ):
            self._norms = squared_sum(self._vectors, 1, parallel=True)

    def search(self, queries, k=1):
        """Return best scores and row IDs, resident for Tensor queries, NumPy otherwise.

        Lower distances win, except inner_product which maximises similarity.
        Ties prefer lower IDs. Search exhaustively with bounded scratch storage.
        """
        values, ids = _scores(
            _matrix(queries),
            self._vectors,
            self._metric,
            index(k),
            self._norms,
        )
        if isinstance(queries, Tensor):
            return values, ids
        return values.numpy(), ids.numpy()

    def plan(self, rows, k=1):
        """Prepare persistent Metal storage and pipelines for exactly rows queries per call."""
        return SearchPlan(self, rows, k)


class SearchPlan:
    """Fixed-shape exact search. Calls sharing a plan are serialized."""

    def __init__(self, database, rows, k=1):
        if not isinstance(database, FlatIndex):
            raise TypeError("expected a FlatIndex")
        rows, k = index(rows), index(k)
        count, width = database._vectors.shape
        _check_search(rows, count, width, k)
        self._native = Search(
            database._metric,
            rows,
            count,
            width,
            k,
            database._vectors._buffer(),
            database._norms._buffer() if database._norms is not None else None,
        )
        self._queries = Tensor((rows, width))
        self._values = Tensor((rows, k))
        self._ids = IntTensor((rows, k))
        self._lock = Lock()

    def search(self, queries, *, out=None):
        """Replay with NumPy or resident queries. For Tensor inputs, out may be a Tensor/IntTensor pair."""
        with self._lock:
            return self._run(queries, out, False, False)

    def profile(self, queries, *, out=None, split=False):
        """Return ((scores, ids), milliseconds). Split mode times separate command buffers per stage."""
        with self._lock:
            return self._run(queries, out, True, bool(split))

    def _run(self, queries, out, profile, split):
        start = perf_counter_ns() if profile else 0
        resident = isinstance(queries, Tensor)
        if not resident:
            queries = real_array(queries, allow_bool=True)
        if queries.shape != self._queries.shape:
            raise ShapeError(
                f"expected queries of shape {self._queries.shape}"
            )
        if resident:
            shape = self._values.shape
            values, ids = (
                (Tensor(shape), IntTensor(shape)) if out is None else out
            )
            if (
                not isinstance(values, Tensor)
                or not isinstance(ids, IntTensor)
                or values.shape != shape
                or ids.shape != shape
            ):
                raise ShapeError(
                    f"expected float32 and int32 outputs of shape {shape}"
                )
        else:
            if out is not None:
                raise TypeError("out requires resident queries")
            self._queries._buffer().upload(queries)
            queries = self._queries
            values, ids = self._values, self._ids
        ready = perf_counter_ns() if profile else 0
        times = self._native.run(
            queries._buffer(), values._buffer(), ids._live(), profile, split
        )
        done = perf_counter_ns() if profile else 0
        result = (values, ids) if resident else (values.numpy(), ids.numpy())
        if not profile:
            return result
        end = perf_counter_ns()
        times.update(
            prepare_ms=(ready - start) / 1e6,
            native_ms=(done - ready) / 1e6,
            download_ms=(end - done) / 1e6 if not resident else 0.0,
            total_ms=(end - start) / 1e6,
        )
        return result, times


class IVFIndex:
    """Inverted-file Euclidean search. Train coarse lists once, probe selected lists on Metal."""

    def __init__(self, vectors, *, n_lists=32, seed=0, max_iter=20):
        data = _matrix(vectors)
        n, width = data.shape
        lists, steps = index(n_lists), index(max_iter)
        if (
            not 1 <= lists <= n <= 2**24
            or data.size >= 2**32
            or width >= 2**31
        ):
            raise ShapeError(
                "expected 1 <= n_lists <= rows <= 2**24 and uint32 storage"
            )
        if not 1 <= steps < 2**31:
            raise ValueError("expected a positive int32 max_iter")
        seeds = np.random.default_rng(seed).choice(n, lists, replace=False)
        centers = take(data, tensor(seeds, dtype=np.int32))
        offsets, self._order = IntTensor((lists + 1,)), IntTensor((n,))
        train_ivf(
            n,
            width,
            lists,
            steps,
            data._buffer(),
            centers._buffer(),
            offsets._live(),
            self._order._live(),
        )
        self._vectors = take(data, self._order)
        counts = np.diff(offsets.numpy())
        if not counts.all():
            centers = take(
                centers, tensor(np.flatnonzero(counts), dtype=np.int32)
            )
            counts = counts[counts > 0]
            offsets = tensor(np.r_[0, counts.cumsum()], dtype=np.int32)
        self._offsets = offsets
        self._centers = centers
        self._guaranteed = np.sort(counts).cumsum()

    def search(self, queries, k=1, *, n_probe=1):
        """Scan at least n_probe nonempty lists; raise the probe count if needed for k results."""
        k, probes = index(k), index(n_probe)
        count, width = self._vectors.shape
        lists = len(self._guaranteed)
        if not 1 <= k <= min(32, count) or not 1 <= probes <= min(32, lists):
            raise ValueError(
                "k and n_probe must be 1..32 within the row and nonempty list counts"
            )
        probes = max(probes, int(self._guaranteed.searchsorted(k)) + 1)
        q = _matrix(queries)
        rows = q.shape[0]
        if rows * k >= 2**32:
            raise ShapeError("IVF output exceeds indexing limits")
        _, selected = _scores(q, self._centers, _metric("euclidean"), probes)
        values, ids = Tensor((rows, k)), IntTensor((rows, k))
        search_lists(
            rows,
            count,
            width,
            lists,
            probes,
            k,
            q._buffer(),
            self._vectors._buffer(),
            self._offsets._live(),
            self._order._live(),
            selected._live(),
            values._buffer(),
            ids._live(),
        )
        return (
            (values, ids)
            if isinstance(queries, Tensor)
            else (values.numpy(), ids.numpy())
        )


class _Neighbors:
    def __init__(self, n_neighbors, metric) -> None:
        self._k = index(n_neighbors)
        self._metric = metric
        self._index: FlatIndex | None = None

    def _fit(self, x, targets):
        data = x if isinstance(x, Tensor) else real_array(x)
        if (
            data.ndim != 2
            or targets.ndim != 1
            or len(targets) != data.shape[0]
        ):
            raise ShapeError("expected one target per training row")
        if not 1 <= self._k <= min(32, len(targets)):
            raise ShapeError(
                "n_neighbors must be between 1 and min(32, training rows)"
            )
        fitted = FlatIndex(data, metric=self._metric)
        self._targets = targets.copy()
        self._index = fitted
        return self

    def _neighbors(self, x):
        if self._index is None:
            raise RuntimeError("fit before prediction")
        _, ids = self._index.search(_matrix(x), self._k)
        return self._targets[ids.numpy()]


class KNeighborsClassifier(_Neighbors):
    """Metal nearest-neighbour search with uniform host voting."""

    def __init__(self, n_neighbors=5, *, metric="euclidean"):
        super().__init__(n_neighbors, metric)

    def fit(self, x, y):
        """Store training vectors and numeric or string class labels."""
        labels = np.asarray(y)
        if labels.dtype.kind not in "biufUS":
            raise TypeError("expected numeric or string labels")
        if labels.dtype.kind == "f":
            require_finite(labels, "labels")
        return self._fit(x, labels)

    def predict(self, x):
        """Return one label per query. The smallest label wins a tied vote."""
        ordered = np.sort(self._neighbors(x), axis=1)
        best = ordered[:, 0].copy()
        votes = np.ones(len(best), dtype=int)
        run = votes.copy()
        for i in range(1, self._k):
            run = np.where(ordered[:, i] == ordered[:, i - 1], run + 1, 1)
            wins = run > votes
            best[wins] = ordered[wins, i]
            votes[wins] = run[wins]
        return best


class KNeighborsRegressor(_Neighbors):
    """Metal nearest-neighbour search with uniform host averaging."""

    def __init__(self, n_neighbors=5, *, metric="euclidean"):
        super().__init__(n_neighbors, metric)

    def fit(self, x, y):
        """Store training vectors and finite scalar regression targets."""
        targets = real_array(y)
        require_finite(targets, "targets")
        return self._fit(x, targets)

    def predict(self, x):
        """Return the float64 mean of the nearest targets for each query."""
        return self._neighbors(x).mean(axis=1, dtype=np.float64)

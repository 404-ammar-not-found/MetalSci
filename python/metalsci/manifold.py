"""Optional graph and density estimators using Metal distances and host solvers."""

from operator import index

import numpy as np
from scipy.sparse import csr_matrix
from sklearn import cluster, manifold, mixture
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import sort_graph_by_row_values
from sklearn.utils.validation import check_is_fitted, validate_data

from ._capi import learning
from ._core.creation import tensor
from ._core.integer import IntTensor
from ._core.tensor import Tensor
from ._validation import real_array, require_finite
from .neighbors import FlatIndex
from .spatial import _metric, _scores, cdist

__all__ = (
    "radius_graph",
    "ApproximateIndex",
    "DBSCAN",
    "HDBSCAN",
    "GaussianMixture",
    "LocalOutlierFactor",
    "umap",
    "umap_metal",
    "tsne",
)


def radius_graph(x, radius, *, queries=None, block_size=512):
    """Return a CSR distance graph including self and explicit zero-distance edges."""
    data = real_array(x)
    q = data if queries is None else real_array(queries)
    block_size = index(block_size)
    if block_size < 1 or not np.isfinite(radius) or radius < 0:
        raise ValueError(
            "expected positive block size and finite nonnegative radius"
        )
    if (
        q.ndim != 2
        or data.ndim != 2
        or not len(q)
        or q.shape[1] != data.shape[1]
    ):
        raise ValueError("expected compatible nonempty matrices")
    db = tensor(data)
    offsets = [0]
    columns, values = [], []
    for start in range(0, len(q), block_size):
        distances = cdist(q[start : start + block_size], db).numpy()
        rows, ids = np.nonzero(distances <= radius)
        counts = np.bincount(rows, minlength=len(distances))
        offsets.extend(offsets[-1] + counts.cumsum())
        columns.append(ids)
        values.append(distances[rows, ids])
    graph = csr_matrix(
        (np.concatenate(values), np.concatenate(columns), offsets),
        shape=(len(q), len(data)),
    )
    return sort_graph_by_row_values(graph, warn_when_not_sorted=False)


class ApproximateIndex:
    """CPU NN-descent index for large datasets; query quality depends on search effort."""

    def __init__(self, vectors, *, n_neighbors=30, random_state=None):
        from pynndescent import NNDescent

        x = real_array(vectors)
        n_neighbors = index(n_neighbors)
        if x.ndim != 2 or not x.shape[1] or not 2 <= n_neighbors < len(x):
            raise ValueError("expected 2 <= n_neighbors < number of rows")
        require_finite(x, "vectors")
        self._index = NNDescent(
            x.copy(),
            n_neighbors=n_neighbors,
            random_state=random_state,
            n_jobs=1,
        )
        self._shape = x.shape

    def search(self, queries, k=1, *, epsilon=0.1):
        """Return approximate Euclidean distances and IDs in nearest-first order."""
        q = real_array(queries)
        k = index(k)
        if (
            q.ndim != 2
            or not len(q)
            or q.shape[1] != self._shape[1]
            or not 1 <= k <= self._shape[0]
        ):
            raise ValueError("expected compatible queries and valid k")
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("expected finite nonnegative epsilon")
        require_finite(q, "queries")
        ids, distances = self._index.query(q, k=k, epsilon=epsilon)
        return distances, ids


class DBSCAN(ClusterMixin, BaseEstimator):
    """Density clustering from a blocked Metal radius graph and host expansion."""

    def __init__(self, eps=0.5, *, min_samples=5, block_size=512):
        self.eps = eps
        self.min_samples = min_samples
        self.block_size = block_size

    def fit(self, X, y=None, sample_weight=None):
        """Set labels_ and core_sample_indices_; noise has label -1."""
        x = validate_data(self, X)
        graph = radius_graph(x, self.eps, block_size=self.block_size)
        model = cluster.DBSCAN(
            eps=self.eps, min_samples=self.min_samples, metric="precomputed"
        )
        model.fit(graph, sample_weight=sample_weight)
        self.labels_ = model.labels_
        self.core_sample_indices_ = model.core_sample_indices_
        self.components_ = x[self.core_sample_indices_]
        return self

    def fit_metal(self, X, y=None):
        """Unweighted Metal DBSCAN with bounded sparse rows and exact dense-row rescans."""
        x = validate_data(self, X)
        n, minimum = len(x), index(self.min_samples)
        if not 1 <= minimum < 2**31 or not 0 < self.eps < np.inf:
            raise ValueError(
                "expected positive min_samples and finite positive eps"
            )
        rows = tensor(x)
        roots, labels = IntTensor((n,)), IntTensor((n,))
        learning.density(
            n,
            x.shape[1],
            self.eps,
            minimum,
            rows._buffer(),
            roots._live(),
            labels._live(),
        )
        self.core_sample_indices_ = np.flatnonzero(roots.numpy() >= 0)
        self.components_ = x[self.core_sample_indices_]
        self.labels_ = labels.numpy()
        assigned = self.labels_ >= 0
        self.labels_[assigned] = np.unique(
            self.labels_[assigned], return_inverse=True
        )[1]
        return self


def _tree_order(edges):
    from heapq import heappop, heappush

    # Match the traversal expected by sklearn before its unstable distance sort.
    adjacent = [[] for _ in range(len(edges) + 1)]
    for slot, (i, j, weight) in enumerate(edges):
        adjacent[i].append((weight, j, slot))
        adjacent[j].append((weight, i, slot))
    queue = []
    seen = {0}
    order = []
    i = 0
    while len(order) < len(edges):
        for edge in adjacent[i]:
            if edge[1] not in seen:
                heappush(queue, edge)
        _, i, slot = heappop(queue)
        seen.add(i)
        order.append(slot)
    return edges[order]


class HDBSCAN(ClusterMixin, BaseEstimator):
    """Hierarchical density clustering with dense host linkage or a linear-storage Metal tree."""

    def __init__(
        self,
        min_cluster_size=5,
        *,
        min_samples=None,
        cluster_selection_method="eom",
    ):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_method = cluster_selection_method

    def fit(self, X, y=None):
        """Set labels_ and probabilities_ using a host mutual-reachability hierarchy."""
        x = validate_data(self, X)
        model = cluster.HDBSCAN(metric="precomputed", **self.get_params())
        model.fit(cdist(x, x).astype(float))
        self.labels_, self.probabilities_ = model.labels_, model.probabilities_
        return self

    def fit_metal(self, X, y=None):
        """Build a Borůvka mutual-reachability MST on Metal; condense and select clusters on CPU."""
        from sklearn.cluster._hdbscan.hdbscan import (
            MST_edge_dtype,
            _process_mst,
            tree_to_labels,
        )

        x = validate_data(self, X, ensure_min_samples=2)
        n, minimum = len(x), index(self.min_cluster_size)
        k = minimum if self.min_samples is None else index(self.min_samples)
        if not 1 <= k <= min(n, 32) or not 2 <= minimum <= n:
            raise ValueError(
                "expected min_samples in 1..min(rows,32) and min_cluster_size in 2..rows"
            )
        if self.cluster_selection_method not in ("eom", "leaf"):
            raise ValueError("expected eom or leaf cluster selection")
        rows = tensor(x)
        nearest, _ = _scores(rows, rows, _metric("euclidean"), k)
        pairs, weights = IntTensor((n - 1, 2)), Tensor((n - 1,))
        learning.mst(
            n,
            x.shape[1],
            k,
            rows._buffer(),
            nearest._buffer(),
            pairs._live(),
            weights._buffer(),
        )
        edges = np.empty(n - 1, dtype=MST_edge_dtype)
        edges["current_node"], edges["next_node"] = pairs.numpy().T
        edges["distance"] = weights.numpy()
        self.labels_, self.probabilities_ = tree_to_labels(
            _process_mst(_tree_order(edges)),
            minimum,
            self.cluster_selection_method,
        )
        return self


class GaussianMixture(mixture.GaussianMixture):
    """Host EM with Metal posterior prediction for spherical components."""

    def predict(self, X):
        """Assign by maximum posterior, using Metal distances for spherical covariances."""
        check_is_fitted(self)
        if self.covariance_type != "spherical":
            return super().predict(X)
        x = validate_data(self, X, reset=False)
        d = cdist(x, self.means_, "sqeuclidean")
        score = np.log(self.weights_) - 0.5 * (
            d / self.covariances_ + x.shape[1] * np.log(self.covariances_)
        )
        return score.argmax(axis=1)


class LocalOutlierFactor(BaseEstimator):
    """Training-set LOF from Metal nearest neighbours and host density ratios."""

    def __init__(self, n_neighbors=20, *, contamination="auto"):
        self.n_neighbors = n_neighbors
        self.contamination = contamination

    def fit(self, X, y=None):
        """Set negative_outlier_factor_ and offset_ from the training neighbourhoods."""
        x = validate_data(self, X)
        k = index(self.n_neighbors)
        if not 1 <= k <= min(31, len(x) - 1):
            raise ValueError("expected 1 <= n_neighbors <= min(31, rows-1)")
        distances, ids = _other_neighbors(x, k)
        distances = distances.astype(float)
        reach = np.maximum(distances, distances[ids, -1])
        density = 1 / (reach.mean(axis=1) + 1e-10)
        self.negative_outlier_factor_ = -(
            density[ids] / density[:, None]
        ).mean(axis=1)
        if self.contamination == "auto":
            self.offset_ = -1.5
        elif 0 < self.contamination <= 0.5:
            self.offset_ = np.quantile(
                self.negative_outlier_factor_, self.contamination
            )
        else:
            raise ValueError("expected contamination in (0, 0.5] or 'auto'")
        return self

    def fit_predict(self, X, y=None):
        """Return -1 for outliers and 1 for inliers."""
        self.fit(X)
        return np.where(self.negative_outlier_factor_ < self.offset_, -1, 1)


def _other_neighbors(data, k):
    distances, ids = FlatIndex(data).search(data, k + 1)
    keep = ids != np.arange(len(data))[:, None]
    # If duplicate ties displaced self, drop the last candidate instead.
    keep[:, -1] = ~keep[:, :-1].all(axis=1)
    shape = (len(data), k)
    return distances[keep].reshape(shape), ids[keep].reshape(shape)


def _neighborhood(x, n_neighbors):
    data = real_array(x)
    n_neighbors = index(n_neighbors)
    if data.ndim != 2 or not 2 <= n_neighbors <= min(32, len(data) - 1):
        raise ValueError("expected 2 <= n_neighbors <= min(32, rows-1)")
    distances, ids = _other_neighbors(data, n_neighbors - 1)
    ids = np.column_stack((np.arange(len(data), dtype=ids.dtype), ids))
    distances = np.pad(distances, ((0, 0), (1, 0)))
    return data, ids, distances


def umap_metal(
    x,
    *,
    n_neighbors=15,
    n_epochs=200,
    min_dist=0.1,
    spread=1.0,
    negative_sample_rate=5,
    learning_rate=0.25,
    random_state=None,
):
    """Two-dimensional UMAP with synchronous Metal updates on a host-built fuzzy graph."""
    from umap.umap_ import find_ab_params, fuzzy_simplicial_set

    epochs, negatives = index(n_epochs), index(negative_sample_rate)
    if (
        not 0 <= min_dist <= spread
        or not 0 < spread < np.inf
        or not 0 < learning_rate < np.inf
    ):
        raise ValueError(
            "expected 0 <= min_dist <= spread and positive finite spread and rate"
        )
    if epochs < 1 or negatives < 1:
        raise ValueError("expected positive epoch and negative sample counts")
    data, ids, distances = _neighborhood(x, n_neighbors)
    rng = np.random.RandomState(random_state)
    graph, _, _ = fuzzy_simplicial_set(
        data,
        ids.shape[1],
        rng,
        "euclidean",
        knn_indices=ids,
        knn_dists=distances,
    )
    graph = graph.tocsr()
    graph.eliminate_zeros()
    if not graph.nnz:
        raise ValueError("empty UMAP graph")
    graph.data /= graph.data.max()
    a, b = find_ab_params(spread, min_dist)
    xy = rng.uniform(-10, 10, (len(data), 2)).astype(np.float32)
    learning.layout(
        graph, xy, epochs, negatives, a, b, learning_rate, rng.randint(2**32)
    )
    require_finite(xy, "UMAP coordinates")
    return xy


def umap(x, *, n_neighbors=15, n_components=2, random_state=None, **options):
    """Fit a UMAP embedding using exact Metal neighbours and host layout optimisation."""
    import inspect

    from umap import UMAP

    # umap-learn 0.6 warns that its default layout will change. Keep the
    # current embeddings unless the caller chooses otherwise.
    if "compatibility_layout" in inspect.signature(UMAP).parameters:
        options.setdefault("compatibility_layout", True)
    data, ids, distances = _neighborhood(x, n_neighbors)
    model = UMAP(
        n_neighbors=ids.shape[1],
        n_components=n_components,
        random_state=random_state,
        precomputed_knn=(ids, distances, None),
        force_approximation_algorithm=True,
        metric="euclidean",
        n_jobs=1,
        **options,
    )
    import warnings

    # The model is discarded, so umap's note that transform() needs an
    # NNDescent index does not apply to callers.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"precomputed_knn\[2\]", UserWarning)
        return model.fit_transform(data)


def tsne(x, *, n_components=2, perplexity=30, random_state=None, **options):
    """Fit host t-SNE on a dense Metal Euclidean distance matrix."""
    model = manifold.TSNE(
        metric="precomputed",
        init="random",
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
        **options,
    )
    return model.fit_transform(cdist(x, x))

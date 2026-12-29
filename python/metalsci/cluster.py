"""Full-batch Lloyd k-means and host-driven e-means clustering."""

from __future__ import annotations

from dataclasses import dataclass
import math
from operator import index

import numpy as np
from numpy.typing import ArrayLike

from ._capi import cluster
from ._core.indexing import histogram, segment_sum
from ._core.packed import astype
from ._validation import check_device, real_array, require_finite
from .spatial import _matrix, _metric, _scores, cdist
from .errors import ShapeError

__all__ = ("emeans", "EMeansResult", "kmeans", "KMeansResult")


@dataclass(frozen=True)
class KMeansResult:
    """Host centroids, final nearest labels, squared error and Lloyd update count."""

    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    iterations: int


def _seed_centers(data, rows, k, seed):
    rng = np.random.default_rng(seed)
    centers = np.empty((k, data.shape[1]), dtype=np.float32)
    nearest = np.full(len(data), np.inf)
    chosen = rng.integers(len(data))
    for i in range(k):
        centers[i] = data[chosen]
        if i + 1 == k:
            break
        distances = cdist(rows, centers[i : i + 1], "sqeuclidean")
        np.minimum(nearest, distances.numpy().ravel(), out=nearest)
        total = nearest.sum()
        if not total:
            centers[i + 1 :] = centers[i]
            break
        chosen = rng.choice(len(data), p=nearest / total)
    return centers


def kmeans(
    x: ArrayLike,
    k: int,
    *,
    initial=None,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> KMeansResult:
    """Full-batch Lloyd iterations with k-means++ seeds or explicit initial centers.

    Metal assigns rows and sums each group. Empty clusters retain their centers.
    Stop when the largest center displacement is at most tol, or after max_iter updates.
    """
    data = real_array(x).astype(np.float32, copy=False)
    k, max_iter = index(k), index(max_iter)
    if data.ndim != 2 or not data.shape[1] or not 1 <= k <= len(data) <= 2**24:
        raise ShapeError("expected a matrix with 1 <= k <= rows <= 2**24")
    if max_iter < 1 or not math.isfinite(tol) or tol < 0:
        raise ValueError(
            "expected positive max_iter and finite nonnegative tol"
        )
    require_finite(data, "x")
    rows = _matrix(data)
    if initial is None:
        centers = _seed_centers(data, rows, k, seed)
    else:
        centers = real_array(initial).astype(np.float32, copy=True)
        if centers.shape != (k, data.shape[1]):
            raise ShapeError("expected initial centers of shape (k, features)")
        require_finite(centers, "initial")

    metric = _metric("sqeuclidean")
    for iteration in range(1, max_iter + 1):
        _, ids = _scores(rows, _matrix(centers), metric, 1)
        labels = astype(ids.reshape((len(data),)), np.float32)
        counts = histogram(labels, k, tiled=True).numpy()
        sums = segment_sum(rows, labels, k, tiled=True).numpy()
        old = centers.copy()
        np.divide(
            sums, counts[:, None], out=centers, where=counts[:, None] > 0
        )
        shift = np.subtract(centers, old, dtype=np.float64)
        if np.linalg.norm(shift, axis=1).max() <= tol:
            break
    distances, ids = _scores(rows, _matrix(centers), metric, 1)
    inertia = float(distances.numpy().sum(dtype=np.float64))
    return KMeansResult(centers, ids.numpy().ravel(), inertia, iteration)


@dataclass(frozen=True)
class EMeansResult:
    """Host centroids, nearest labels, total squared distance and training settings."""

    centers: np.ndarray
    labels: np.ndarray
    inertia: float
    batch_size: int
    peak_step: float
    revivals: int


def _revive(sums, counts, threshold, rng):
    dead = np.flatnonzero(counts < threshold * counts.mean())
    live = np.flatnonzero(counts >= threshold * counts.mean())
    # For tiny batches there can be more dead slots than distinct donors.
    # Defer the excess until the next check rather than splitting a donor twice.
    size = min(len(dead), len(live))
    if not size:
        return 0
    dead = dead[:size]
    weights = counts[live]
    donors = rng.choice(live, size, replace=False, p=weights / weights.sum())
    offset = np.where(np.arange(sums.shape[1]) % 2, -1.0, 1.0) / 1024
    half = sums[donors] * 0.5
    sums[dead] = half * (1 + offset)
    sums[donors] = half * (1 - offset)
    counts[donors] *= 0.5
    counts[dead] = counts[donors]
    return size


def emeans(
    x: ArrayLike,
    k: int,
    *,
    epochs: int = 10,
    batch_size: int | None = None,
    peak_step: float | None = None,
    threshold: float = 0.1,
    seed: int | None = 0,
    device: str = "cpu",
    gpu_shuffle: bool | str = False,
) -> EMeansResult:
    """Cluster finite host rows by shuffled EMA updates and last-epoch means.

    device='metal' explicitly stages each assignment batch through float32 GPU
    buffers. Counts, sums and finalization use host float64 on both paths.
    device='resident' uses GPU float32 EMA, including donor selection, and
    accepts gpu_shuffle=True for device-side Fisher-Yates instead of NumPy.
    'parallel' uses a deterministic bijection, not uniform Fisher-Yates. Near ties and revivals can differ.
    Returned labels are refreshed against the finalized centers.
    """
    check_device(device, ("cpu", "metal", "resident"))
    if not isinstance(gpu_shuffle, bool) and gpu_shuffle != "parallel":
        raise ValueError("gpu_shuffle must be False, True or 'parallel'")
    if gpu_shuffle and device != "resident":
        raise ValueError("gpu_shuffle requires resident training")
    data = real_array(x).astype(np.float64, copy=False)
    k, epochs = index(k), index(epochs)
    if data.ndim != 2 or not data.size or not 1 <= k <= len(data):
        raise ShapeError(
            "expected nonempty [samples, features] and 1 <= k <= samples"
        )
    require_finite(data, "x")
    if not 1 <= epochs < 2**63 or not 0 <= threshold < 1:
        raise ValueError("expected positive epochs and 0 <= threshold < 1")
    n = len(data)
    if batch_size is None:
        scale = 0.035 if n <= 2_000_000 else 0.0044
        knee = scale * k**0.13 * n**0.88 * epochs**0.81
        batch_size = 2 ** max(0, round(math.log2(knee)))
    batch = min(n, index(batch_size))
    if batch < 1:
        raise ValueError("expected positive batch_size")
    if peak_step is None:
        peak_step = min(
            1.0, 0.824 * k**-0.46 * batch**0.90 * n**-0.45 * epochs**-0.11
        )
    if not 0 < peak_step <= 1:
        raise ValueError("expected 0 < peak_step <= 1")
    if device == "metal" and k > 2**24:
        raise ShapeError("Metal labels require k <= 2**24")
    # Uniform scaling preserves assignments while bounding squared distances.
    scale = np.max(np.abs(data)) or 1.0
    data = np.ascontiguousarray(data / scale)
    rng = np.random.default_rng(seed)
    centers = data[rng.choice(n, k, replace=False)]
    if device == "resident":
        centers, labels, revived = cluster.resident(
            data,
            centers,
            batch,
            epochs,
            peak_step,
            threshold,
            rng,
            gpu_shuffle,
        )
        inertia = 0.0
        for start in range(0, n, batch):
            diff = (
                data[start : start + batch]
                - centers[labels[start : start + batch]]
            )
            inertia += float(np.sum(diff * diff))
        return EMeansResult(
            centers * scale,
            labels,
            inertia * scale * scale,
            batch,
            peak_step,
            revived,
        )
    counts = np.full(k, 1e-10)
    sums = centers * counts[:, None]
    labels = np.empty(n, dtype=np.intp)
    revivals = 0

    def revive():
        nonlocal revivals
        revivals += _revive(sums, counts, threshold, rng)

    for iteration in range(epochs):
        inertia = cluster.epoch(
            data,
            rng.permutation(n),
            batch,
            iteration,
            epochs,
            peak_step,
            centers,
            sums,
            counts,
            labels,
            device == "metal",
            threshold,
            revive,
            scale,
        )
    return EMeansResult(
        centers * scale, labels, inertia, batch, peak_step, revivals
    )

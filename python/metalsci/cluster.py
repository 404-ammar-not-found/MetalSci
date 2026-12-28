"""Host-driven e-means clustering (arXiv:2611.09501v1, Algorithm 1)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from operator import index

import numpy as np
from numpy.typing import ArrayLike

from ._capi import cluster
from ._validation import check_device, real_array, require_finite
from .errors import ShapeError

__all__ = ["emeans", "EMeansResult"]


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
        raise ShapeError("expected nonempty [samples, features] and 1 <= k <= samples")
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
        peak_step = min(1.0, 0.824 * k**-0.46 * batch**0.90 * n**-0.45 * epochs**-0.11)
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
            data, centers, batch, epochs, peak_step, threshold, rng, gpu_shuffle
        )
        inertia = 0.0
        for start in range(0, n, batch):
            diff = data[start : start + batch] - centers[labels[start : start + batch]]
            inertia += float(np.sum(diff * diff))
        return EMeansResult(
            centers * scale, labels, inertia * scale * scale, batch, peak_step, revived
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
    return EMeansResult(centers * scale, labels, inertia, batch, peak_step, revivals)

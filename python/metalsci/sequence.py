"""Log-space hidden Markov inference and dynamic time warping."""

from operator import index

import numpy as np

from ._validation import real_array, require_finite
from .spatial import cdist

__all__ = ("forward_backward", "viterbi", "dtw")


def _hmm(initial, transition, likelihoods):
    p, a, b = (
        real_array(x).astype(float) for x in (initial, transition, likelihoods)
    )
    if p.ndim != 1 or not p.size or a.shape != (p.size, p.size):
        raise ValueError(
            "expected initial (states,) and transition (states, states)"
        )
    if b.ndim != 2 or not len(b) or b.shape[1] != p.size:
        raise ValueError("expected likelihoods (steps, states)")
    for x in (p, a, b):
        require_finite(x, "HMM inputs")
        if np.any(x < 0):
            raise ValueError("negative probability or likelihood")
    if not np.isclose(p.sum(), 1) or not np.allclose(a.sum(axis=1), 1):
        raise ValueError("initial and transition rows must sum to one")
    with np.errstate(divide="ignore"):
        return np.log(p), np.log(a), np.log(b)


def forward_backward(initial, transition, likelihoods):
    """Return log evidence and smoothed state probabilities from per-step emission likelihoods."""
    p, a, b = _hmm(initial, transition, likelihoods)
    logsum = np.logaddexp.reduce
    alpha = np.empty_like(b)
    alpha[0] = p + b[0]
    for t in range(1, len(b)):
        alpha[t] = b[t] + logsum(alpha[t - 1, :, None] + a, axis=0)
    evidence = logsum(alpha[-1])
    if not np.isfinite(evidence):
        raise ValueError("impossible observation sequence")
    beta = np.zeros_like(p)
    for t in range(len(b) - 1, 0, -1):
        beta = logsum(a + b[t] + beta, axis=1)
        alpha[t - 1] += beta
    return float(evidence), np.exp(alpha - evidence)


def viterbi(initial, transition, likelihoods):
    """Return the log joint probability and most probable hidden-state path."""
    p, a, b = _hmm(initial, transition, likelihoods)
    previous = np.empty(b.shape, dtype=np.intp)
    score = p + b[0]
    for t in range(1, len(b)):
        paths = score[:, None] + a
        previous[t] = paths.argmax(axis=0)
        score = paths.max(axis=0) + b[t]
    if not np.isfinite(score.max()):
        raise ValueError("impossible observation sequence")
    path = np.empty(len(b), dtype=np.intp)
    path[-1] = score.argmax()
    for t in range(len(b) - 1, 0, -1):
        path[t - 1] = previous[t, path[t]]
    return float(score.max()), path


def dtw(x, y, *, window=None):
    """Root accumulated squared Euclidean cost. Metal computes costs, host aligns diagonals."""
    a, b = real_array(x), real_array(y)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected vectors or matrices of observations")
    n, m = len(a), len(b)
    radius = max(n, m) if window is None else index(window)
    if radius < abs(n - m):
        raise ValueError("window too narrow to reach final pair")
    cost = cdist(a, b, "sqeuclidean")
    table = np.full((n + 1, m + 1), np.inf)
    table[0, 0] = 0
    for diagonal in range(2, n + m + 1):
        start = max(1, diagonal - m, (diagonal - radius + 1) // 2)
        stop = min(n, diagonal - 1, (diagonal + radius) // 2)
        i = np.arange(start, stop + 1)
        j = diagonal - i
        best = np.minimum(table[i - 1, j], table[i, j - 1])
        table[i, j] = cost[i - 1, j - 1] + np.minimum(
            best, table[i - 1, j - 1]
        )
    return float(np.sqrt(table[n, m]))

"""Shared result contract for native, SciPy and MLX fitters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FitResult:
    """Per-curve arrays in the input backend. Only use rows with converged=True.

    rss is unweighted. objective is twice SciPy cost (weighted, loss-adjusted).
    iterations counts accepted and rejected
    proposals. status: 0 converged, 1 iteration limit, 2 invalid input/arithmetic,
    3 flat data or rank loss, 4 stalled. Failed rows may retain initial parameters.
    """

    params: Any
    rss: Any
    status: Any
    iterations: Any
    backend: str = "metal"
    covariance: Any = None
    objective: Any = None

    @property
    def stderr(self):
        if self.covariance is None:
            return None
        return np.sqrt(np.diagonal(self.covariance, axis1=-2, axis2=-1))

    @property
    def converged(self):
        return self.status == 0

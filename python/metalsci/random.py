"""Explicit NumPy generator streams with one host upload per sample array."""

from operator import index

import numpy as np

from ._core.creation import tensor
from ._validation import dimensions
from .dtypes import float32, int32

__all__ = ["Generator"]


class Generator:
    """Independent seeded PCG64 stream; does not change NumPy global state."""

    def __init__(self, seed: int | None = None):
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def normal(self, shape, *, loc=0.0, scale=1.0, dtype=float32):
        """Upload independent Gaussian samples, optionally packed."""
        return tensor(self._rng.normal(loc, scale, dimensions(shape)), dtype=dtype)

    def uniform(self, shape, *, low=0.0, high=1.0, dtype=float32):
        """Sample uniformly before storage rounding, which can include high."""
        return tensor(self._rng.uniform(low, high, dimensions(shape)), dtype=dtype)

    def integers(self, shape, low, high):
        """Upload int32 samples from [low, high)."""
        data = self._rng.integers(index(low), index(high), dimensions(shape), dtype=np.int32)
        return tensor(data, dtype=int32)

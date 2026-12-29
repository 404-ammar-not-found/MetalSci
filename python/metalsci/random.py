"""Independent host PCG64 and resident Metal Philox streams."""

from math import prod
from operator import index

import numpy as np

from ._capi.learning import draw
from ._core.creation import tensor
from ._core.tensor import Tensor
from ._validation import dimensions
from .dtypes import float32, int32

__all__ = ("Generator", "MetalGenerator")


class MetalGenerator:
    """Counter-based float32 draws on Metal. Each call consumes one stream, regardless of shape."""

    def __init__(self, seed=None):
        self._seed = (
            int(np.random.SeedSequence().generate_state(1)[0])
            if seed is None
            else index(seed)
        )
        if not 0 <= self._seed < 2**32:
            raise ValueError("expected a uint32 seed")
        self._stream = 0

    def _next(self):
        if self._stream >= 2**32:
            raise OverflowError("random stream exhausted")
        self._stream += 1
        return self._seed, self._stream - 1

    def _draw(self, shape, normal):
        shape = dimensions(shape)
        if prod(shape) >= 2**32:
            raise ValueError("draw exceeds uint32 indexing")
        out = Tensor(shape)
        draw(out._buffer(), *self._next(), normal)
        return out

    def normal(self, shape):
        """Draw standard normal samples using Box-Muller."""
        return self._draw(shape, True)

    def uniform(self, shape):
        """Draw samples in the open interval (0, 1)."""
        return self._draw(shape, False)


class Generator:
    """Independent seeded PCG64 stream; does not change NumPy global state."""

    def __init__(self, seed: int | None = None):
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def normal(self, shape, *, loc=0.0, scale=1.0, dtype=float32):
        """Upload independent Gaussian samples, optionally packed."""
        return tensor(
            self._rng.normal(loc, scale, dimensions(shape)), dtype=dtype
        )

    def uniform(self, shape, *, low=0.0, high=1.0, dtype=float32):
        """Sample uniformly before storage rounding, which can include high."""
        return tensor(
            self._rng.uniform(low, high, dimensions(shape)), dtype=dtype
        )

    def integers(self, shape, low, high):
        """Upload int32 samples from [low, high)."""
        data = self._rng.integers(
            index(low), index(high), dimensions(shape), dtype=np.int32
        )
        return tensor(data, dtype=int32)

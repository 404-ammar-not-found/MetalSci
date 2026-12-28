"""Real float32 elementwise special functions."""

from ._capi import tensor as native
from ._core.tensor import Tensor

__all__ = ["expit", "erf"]


def _apply(x: Tensor, op: int) -> Tensor:
    result = Tensor(x.shape)
    native.arrays([(16, x._buffer(), None, result._buffer(), dict(flags=op))])
    return result


def expit(x: Tensor) -> Tensor:
    """Stable logistic sigmoid on the GPU."""
    return _apply(x, 0)


def erf(x: Tensor) -> Tensor:
    """Approximate error function (A&S 7.1.26), optimized for absolute not relative error."""
    return _apply(x, 1)

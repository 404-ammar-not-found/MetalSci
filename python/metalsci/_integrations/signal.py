"""Signal backend selection and explicit NumPy/MLX conversion boundaries."""

import numpy as np

from .._validation import real_array


def _resident(a):
    return type(a).__module__ == "mlx.core"


def _run(op, device, *inputs, keep=False):
    resident = any(map(_resident, inputs))
    if device not in ("auto", "cpu", "metal"):
        raise ValueError("device must be 'auto', 'cpu' or 'metal'")
    if resident and device == "cpu":
        raise ValueError(
            "convert MLX inputs to NumPy explicitly for CPU execution"
        )
    gpu = resident or device == "metal"
    if gpu:
        import mlx.core as mx

        if not mx.metal.is_available() or not mx.is_available(mx.gpu):
            raise RuntimeError("Metal GPU unavailable")

    def prepare(a):
        if gpu and isinstance(a, mx.array):
            if not (
                mx.issubdtype(a.dtype, mx.floating)
                or mx.issubdtype(a.dtype, mx.integer)
            ):
                raise TypeError("expected real numeric data")
            return a.astype(mx.float32)
        a = real_array(a)
        return (
            mx.array(a.astype(np.float32, copy=False))
            if gpu
            else a.astype(np.float64, copy=False)
        )

    def apply(xp):
        y, *args = map(prepare, inputs)
        if not y.ndim or not y.size:
            raise ValueError("expected nonempty y[..., samples]")
        return op(xp, y, *args)

    if not gpu:
        return apply(np)
    with mx.stream(mx.gpu):
        result = apply(mx)
        if resident or keep:
            return result
        if isinstance(result, tuple):
            return tuple(map(np.asarray, result))
        return np.asarray(result)

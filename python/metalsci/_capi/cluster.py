"""One synchronous native call per epoch; RNG callbacks preserve NumPy draw order."""

from ctypes import (
    CFUNCTYPE,
    POINTER,
    byref,
    c_double,
    c_int,
    c_int64,
    c_uint32,
    c_void_p,
)
from functools import cache

import numpy as np

from ..errors import ExecutionError
from ._runtime import _bind, native_error

_Revival = CFUNCTYPE(c_int)


_shuffle = CFUNCTYPE(c_int, POINTER(c_uint32))


def resident(
    data, centers, batch, epochs, peak, threshold, rng, gpu_shuffle=False
):
    n, d = data.shape
    k = len(centers)
    if (
        n > 2**24
        or n * d >= 2**32
        or epochs * ((n + batch - 1) // batch) * k >= 2**32
    ):
        raise ValueError("resident training exceeds indexing limits")
    train = _bind(
        "metal_ema_train_ex",
        c_int,
        *([c_void_p] * 4),
        *([c_uint32] * 5),
        c_double,
        c_double,
        c_uint32,
        _shuffle,
        c_int,
    )
    x = np.ascontiguousarray(data, dtype=np.float32)
    c = np.ascontiguousarray(centers, dtype=np.float32)
    labels = np.empty(n, dtype=np.uint32)
    revivals = c_uint32()
    errors = []

    @_shuffle
    def shuffle(ptr):
        try:
            np.ctypeslib.as_array(ptr, shape=(n,))[:] = rng.permutation(n)
            return 0
        except BaseException as exc:
            errors.append(exc)
            return 1

    seed = (
        int(rng.bit_generator.random_raw() & 0xFFFFFFFF)
        if threshold or gpu_shuffle
        else 0
    )
    rc = train(
        x.ctypes.data,
        c.ctypes.data,
        labels.ctypes.data,
        byref(revivals),
        n,
        d,
        k,
        batch,
        epochs,
        peak,
        threshold,
        seed,
        _shuffle() if gpu_shuffle else shuffle,
        gpu_shuffle == "parallel",
    )
    if errors:
        raise errors[0]
    if rc:
        raise ExecutionError(native_error("resident e-means failed"))
    return c.astype(np.float64), labels.astype(np.intp), revivals.value


@cache
def _epoch():
    return _bind(
        "metal_emeans_epoch",
        c_int,
        c_void_p,
        c_void_p,
        *([c_int64] * 6),
        c_double,
        *([c_void_p] * 4),
        c_int,
        c_double,
        _Revival,
        c_double,
        POINTER(c_double),
    )


def epoch(
    data,
    order,
    batch,
    iteration,
    epochs,
    peak,
    centers,
    sums,
    counts,
    labels,
    gpu,
    threshold,
    revive,
    scale,
):
    errors = []

    @_Revival
    def callback():
        try:
            revive()
            return 0
        except BaseException as exc:
            errors.append(exc)
            return 1

    inertia = c_double()
    rc = _epoch()(
        data.ctypes.data,
        order.ctypes.data,
        *data.shape,
        len(centers),
        batch,
        iteration,
        epochs,
        peak,
        centers.ctypes.data,
        sums.ctypes.data,
        counts.ctypes.data,
        labels.ctypes.data,
        gpu,
        threshold,
        callback,
        scale,
        inertia,
    )
    if errors:
        raise errors[0]
    if rc:
        raise ExecutionError(native_error(f"e-means epoch failed (rc={rc})"))
    return inertia.value

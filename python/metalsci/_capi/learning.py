"""Synchronous graph clustering, stochastic layout and sampling operations."""

from ctypes import c_float, c_int, c_uint32, c_void_p

import numpy as np

from ..errors import ExecutionError, ShapeError
from ._runtime import _bind, _c_f32, _f32, _i32, _ptr, _ptr_i32, native_error

_fit = _bind(
    "metal_ridge_fit", c_int, *([c_int] * 5 + [c_float] + [c_void_p] * 3)
)
_ridge = _bind("metal_ridge_cg", c_int, c_int, c_int, c_int, *([c_void_p] * 4))
_draw = _bind("metal_draw", c_int, c_void_p, c_uint32, c_uint32, c_int)
_resample = _bind(
    "metal_resample",
    c_int,
    c_int,
    c_int,
    *([c_void_p] * 5),
    c_uint32,
    c_uint32,
)
_density = _bind(
    "metal_density",
    c_int,
    c_int,
    c_int,
    c_float,
    c_int,
    c_void_p,
    c_void_p,
    c_void_p,
)
_mst = _bind("metal_mst", c_int, c_int, c_int, c_int, *([c_void_p] * 4))
_layout = _bind(
    "metal_layout_umap",
    c_int,
    *([c_int] * 4 + [c_float] * 3),
    c_uint32,
    _i32,
    _i32,
    _f32,
    _f32,
)


def _check(status, operation):
    if status == 2:
        raise ShapeError(native_error(f"invalid {operation} arguments"))
    if status == 4:
        raise ValueError(native_error("nonfinite spatial score"))
    if status == 3:
        raise ValueError(
            native_error(
                "expected log weights with finite maximum and no NaNs"
            )
        )
    if status:
        raise ExecutionError(native_error(f"Metal {operation} failed"))


def ridge_fit(batch, rows, features, outputs, bias, alpha, x, y, weights):
    status = _fit(
        batch,
        rows,
        features,
        outputs,
        bias,
        alpha,
        x.handle,
        y.handle,
        weights.handle,
    )
    if status == 3:
        raise np.linalg.LinAlgError(
            native_error("non-positive-definite or nonfinite ridge system")
        )
    _check(status, "ridge fit")


def ridge_cg(width, outputs, steps, gram, rhs, penalty, result):
    _check(
        _ridge(
            width,
            outputs,
            steps,
            gram.handle,
            rhs.handle,
            penalty.handle,
            result.handle,
        ),
        "ridge CG",
    )


def draw(out, seed, stream, normal):
    _check(_draw(out.handle, seed, stream, normal), "random sampling")


def resample(
    n, width, logw, proposed, particles, mean, covariance, seed, stream
):
    _check(
        _resample(
            n,
            width,
            logw.handle,
            proposed.handle,
            particles.handle,
            mean.handle,
            covariance.handle,
            seed,
            stream,
        ),
        "particle resampling",
    )


def density(n, width, eps, minimum, data, roots, labels):
    _check(
        _density(
            n, width, eps, minimum, data.handle, roots.handle, labels.handle
        ),
        "density clustering",
    )


def mst(n, width, k, data, nearest, edges, weights):
    _check(
        _mst(
            n,
            width,
            k,
            data.handle,
            nearest.handle,
            edges.handle,
            weights.handle,
        ),
        "reachability tree",
    )


def layout(graph, xy, epochs, negatives, a, b, rate, seed):
    if max(len(xy), graph.nnz, epochs, negatives) >= 2**31:
        raise ShapeError("UMAP exceeds int32 limits")
    offsets = np.ascontiguousarray(graph.indptr, dtype=np.int32)
    ids = np.ascontiguousarray(graph.indices, dtype=np.int32)
    weights = _c_f32(graph.data)
    _check(
        _layout(
            len(xy),
            graph.nnz,
            epochs,
            negatives,
            a,
            b,
            rate,
            seed,
            _ptr_i32(offsets),
            _ptr_i32(ids),
            _ptr(weights),
            _ptr(xy),
        ),
        "UMAP layout",
    )

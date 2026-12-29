"""Dense SPD solves with optional mixed-precision refinement on Metal.

The GPU path factors in f32 and computes residuals on two-limb inputs. The
precision name is a target, not a guarantee of IEEE binary64 GPU arithmetic.
"""

from __future__ import annotations

import ctypes as ct
import operator
from dataclasses import dataclass
from functools import cache

import numpy as np

from . import routing
from ._capi._runtime import _bind, native_error
from ._refine_batch import batched_solve
from .oracles import bwd_err

__all__ = ("RefineInfo", "solve", "batched_solve")


@dataclass(frozen=True)
class RefineInfo:
    iters: int
    converged: bool
    final_bwd_err: float
    device: str
    factor_ms: float | None = None


@cache
def _native():
    ptr = ct.POINTER(ct.c_double)
    iptr = ct.POINTER(ct.c_int)
    return _bind(
        "metal_refine_solve_spd",
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ct.c_int64,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        iptr,
        iptr,
        ptr,
        ptr,
    )


def _metal(a, b, steps, reproducible, groups, tg):
    x = np.empty_like(b)
    iters, ok = ct.c_int(), ct.c_int()
    error, ms = ct.c_double(), ct.c_double()
    pointers = [v.ctypes.data_as(ct.POINTER(ct.c_double)) for v in (a, b, x)]
    rc = _native()(
        *pointers,
        b.size,
        steps,
        reproducible,
        groups,
        tg,
        ct.byref(iters),
        ct.byref(ok),
        ct.byref(error),
        ct.byref(ms),
    )
    if rc == 4:
        return None, RefineInfo(0, False, np.inf, "gpu", ms.value)
    if rc == 2:
        raise ValueError(
            native_error(
                "invalid Metal refinement arguments or f32 exponent range"
            )
        )
    if rc:
        raise RuntimeError(
            native_error(
                "Metal unavailable"
                if rc == 3
                else f"Metal refinement failed ({rc})"
            )
        )
    return x, RefineInfo(
        iters.value, bool(ok.value) or not steps, error.value, "gpu", ms.value
    )


def _cpu(a, b, single):
    dtype = np.float32 if single else np.float64
    try:
        from scipy.linalg.lapack import dposv, dpotrs, sposv
    except ImportError:
        # NumPy does not expose POSV. Validate positive definiteness explicitly.
        np.linalg.cholesky(a.astype(dtype, copy=False))
        x = np.linalg.solve(
            a.astype(dtype, copy=False), b.astype(dtype, copy=False)
        )
        return x, bwd_err(a, x, b), 0
    # Symmetry makes a.T a Fortran-contiguous view of the same system. The
    # upper-triangle LAPACK path matches scipy.linalg.solve(assume_a='pos').
    factor, x, status = (sposv if single else dposv)(a.T, b, lower=False)
    if status:
        raise np.linalg.LinAlgError(
            native_error("matrix is not positive definite")
        )
    # Even a successful POSV may accumulate a measurable residual on long
    # rows of like-signed terms. Reuse the factor for one correction if needed.
    err = bwd_err(a, x, b)
    if not single and err > 1e-13:
        delta, status = dpotrs(factor, b - a @ x, lower=False)
        if status:
            raise np.linalg.LinAlgError(
                native_error("LAPACK correction failed")
            )
        x += delta
        return x, bwd_err(a, x, b), 1
    return x, err, 0


def _normalize(v):
    # A and b may have very different magnitudes. Independent binary scalings
    # preserve the system after undoing the exponent difference on x.
    exp = int(np.frexp(max(abs(v.min()), abs(v.max())))[1])
    scaled = np.ldexp(v, -exp)
    if np.any((v != 0) & (np.abs(scaled) < np.finfo(np.float32).tiny)):
        raise ValueError("input dynamic range exceeds normalized f32 range")
    return scaled, exp


def solve(
    A,
    b,
    precision="f64",
    assume="spd",
    return_info=False,
    device="auto",
    *,
    max_iter=10,
    reproducible=False,
    groups=0,
    tg=256,
):
    """Solve A x = b for a real symmetric positive definite A and vector b.

    ``device='gpu'`` uses f32 Cholesky and Accelerate triangular solves on
    shared memory. ``precision='f32'`` skips corrections. The CPU path uses
    LAPACK in the requested precision. ``reproducible=True`` selects the exact
    Metal residual (including for auto); groups and tg control its launch.
    ``METALSCI_DEVICE`` takes precedence over the requested device.

    Returns a float64 vector, optionally paired with RefineInfo. A failed
    factorization returns (None, info) in diagnostic mode. Without diagnostics,
    non-SPD input or failure to converge raises LinAlgError. The backward-error
    check does not imply small forward error for ill-conditioned problems.
    """
    if precision not in ("f32", "f64") or assume != "spd":
        raise ValueError("expected precision='f32' or 'f64' and assume='spd'")
    max_iter, groups, tg = map(operator.index, (max_iter, groups, tg))
    if not (
        1 <= max_iter <= 1000 and 0 <= groups <= 2**31 - 1 and 1 <= tg <= 1024
    ):
        raise ValueError("invalid iteration count or launch dimensions")
    if np.iscomplexobj(A) or np.iscomplexobj(b):
        raise ValueError("expected real A and b")
    a, rhs = (np.asarray(v, dtype=np.float64, order="C") for v in (A, b))
    if a.ndim != 2 or not a.size or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a nonempty square matrix")
    if rhs.ndim == 2:
        raise NotImplementedError(
            "multiple right-hand sides are not supported"
        )
    if (
        rhs.shape != (len(a),)
        or not np.isfinite(a).all()
        or not np.isfinite(rhs).all()
    ):
        raise ValueError("expected finite inputs and b of shape (n,)")
    if not np.array_equal(a, a.T) and not np.allclose(
        a, a.T, rtol=1e-14, atol=0
    ):
        raise ValueError("A must be symmetric")
    arm = routing.resolve(
        device, lambda: reproducible or routing.prefer_gpu_refine(len(a))
    )
    single = precision == "f32"
    if reproducible and (single or arm != "gpu"):
        raise ValueError(
            "reproducible residual requires GPU refinement in f64 mode"
        )
    shift = 0
    if arm == "gpu" or single:
        a, ae = _normalize(a)
        rhs, be = _normalize(rhs)
        shift = be - ae
    if arm == "gpu":
        x, info = _metal(
            a, rhs, 0 if single else max_iter, reproducible, groups, tg
        )
    else:
        try:
            x, err, iters = _cpu(a, rhs, single)
        except np.linalg.LinAlgError:
            if not return_info:
                raise
            return None, RefineInfo(0, False, np.inf, "cpu")
        info = RefineInfo(
            iters, bool(err <= (1e-5 if single else 1e-13)), err, "cpu"
        )
    if x is not None:
        with np.errstate(over="ignore", under="ignore"):
            result = np.ldexp(np.asarray(x, dtype=np.float64), shift)
        if not np.isfinite(result).all() or np.any((x != 0) & (result == 0)):
            raise ValueError("solution outside representable range")
        x = result
    if not return_info and not info.converged:
        raise np.linalg.LinAlgError(
            "Cholesky failed" if x is None else "refinement did not converge"
        )
    return (x, info) if return_info else x

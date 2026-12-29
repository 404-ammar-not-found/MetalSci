"""Owned handles for FFT plans and immutable sparse structures."""

import weakref
from ctypes import POINTER, byref, c_double, c_float, c_int, c_int64, c_void_p

from ..errors import ExecutionError, ShapeError
from ._runtime import _bind, native_error

_p, _i = c_void_p, c_int
_create = _bind("metal_fftn_create", _p, _i, _p, _i, _p, _i)
_run = _bind("metal_fftn_run", _i, _p, _p, _p)
_free = _bind("metal_fftn_free", None, _p)
_csr = _bind("metal_csr_create", _p, _i, _i, _i, _p, _p, _p)
_drop = _bind("metal_csr_free", None, _p)
_mul = _bind("metal_csr_scheduled", _i, _p, _p, _p, _i)
_metrics = _bind(
    "metal_csr_cg_metrics", _i, _p, _p, _p, _i, c_float, _i, POINTER(c_double)
)
_cg = _bind("metal_csr_cg", _i, _p, _p, _p, _i, c_float, _i)


_lu = _bind("metal_lu", _i, _i, _i, _p, _p, _p, _p)
_ilu = _bind("metal_csr_ilu0", _i, _p, _p)


def pivoted(n, panel, a, packed, perm, inverse):
    status = _lu(
        n,
        panel,
        a.handle,
        packed.handle,
        perm.handle,
        inverse.handle if inverse else None,
    )
    if status == 3:
        raise ArithmeticError(native_error("singular or nonfinite LU"))
    if status:
        raise ExecutionError(native_error("LU execution failed"))


_factor = _bind("metal_small_factors", _i, _i, _i, _p, _p, _p)


def small_factors(symmetric, n, a, first, second):
    status = _factor(symmetric, n, a.handle, first.handle, second.handle)
    if status == 3:
        raise ArithmeticError(
            native_error("nonfinite or unconverged factorisation")
        )
    if status:
        raise ExecutionError(native_error("small factorisation failed"))


_dense = _bind(
    "metal_factor_dense", _i, _i, _i, _i, c_float, _p, _p, _p, _p, _p
)


def factor_dense(mode, m, n, cutoff, *buffers):
    status = _dense(
        mode,
        m,
        n,
        cutoff,
        *(x.handle if x is not None else None for x in buffers),
    )
    if status == 3:
        raise ArithmeticError(
            native_error("nonfinite or unconverged factorisation")
        )
    if status:
        raise ExecutionError(native_error("dense factorisation failed"))


class _Owner:
    def __reduce__(self):
        raise TypeError("native resources cannot be copied or serialized")


class Transform(_Owner):
    def __init__(self, shape, axes, inverse):
        self.handle = _create(
            len(shape),
            (c_int64 * len(shape))(*shape),
            len(axes),
            (_i * len(axes))(*axes),
            inverse,
        )
        if not self.handle:
            raise ShapeError(native_error("invalid FFT shape or axes"))
        weakref.finalize(self, _free, self.handle)

    def run(self, x, out):
        if _run(self.handle, x.handle, out.handle):
            raise ExecutionError("FFT execution failed")


class Sparse(_Owner):
    def __init__(self, shape, ptr, col, data):
        self.handle = _csr(
            *shape,
            data.size,
            ptr.ctypes.data,
            col.ctypes.data,
            data.ctypes.data,
        )
        if not self.handle:
            raise ShapeError(
                native_error("invalid CSR structure or allocation failure")
            )
        weakref.finalize(self, _drop, self.handle)

    def ilu0(self, out):
        status = _ilu(self.handle, out.handle)
        if status == 3:
            raise ArithmeticError(
                native_error("missing, nonfinite or zero ILU pivot")
            )
        if status:
            raise ShapeError(
                native_error(
                    "ILU requires strictly increasing columns per row"
                )
            )

    def multiply(self, x, out, schedule):
        if _mul(self.handle, x.handle, out.handle, schedule):
            raise ExecutionError("sparse product failed")

    def metrics(self, rhs, out, steps, tol, jacobi):
        residual = c_double()
        status = _metrics(
            self.handle,
            rhs.handle,
            out.handle,
            steps,
            tol,
            jacobi,
            byref(residual),
        )
        if status < -1:
            raise ExecutionError(
                native_error("CG breakdown or invalid diagonal")
            )
        return status, residual.value

    def solve(self, rhs, out, steps, tol, jacobi):
        status = _cg(self.handle, rhs.handle, out.handle, steps, tol, jacobi)
        if status == -1:
            raise ExecutionError(native_error("CG did not converge"))
        if status < 0:
            raise ExecutionError(
                native_error("CG breakdown or invalid diagonal")
            )
        return status

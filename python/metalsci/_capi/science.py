"""Owned handles for FFT plans and immutable sparse structures."""
from ctypes import byref, c_double, POINTER, c_float, c_int, c_int64, c_void_p

from ..errors import ExecutionError, ShapeError
from ._runtime import _bind

_p, _i = c_void_p, c_int
_create = _bind('metal_fftn_create', _p, _i, _p, _i, _p, _i)
_run = _bind('metal_fftn_run', _i, _p, _p, _p)
_free = _bind('metal_fftn_free', None, _p)
_csr = _bind('metal_csr_create', _p, _i, _i, _i, _p, _p, _p)
_drop = _bind('metal_csr_free', None, _p)
_mul = _bind('metal_csr_scheduled', _i, _p, _p, _p, _i)
_metrics = _bind('metal_csr_cg_metrics', _i, _p, _p, _p, _i, c_float, _i, POINTER(c_double))
_cg = _bind('metal_csr_cg', _i, _p, _p, _p, _i, c_float, _i)


class _Owner:
    def __reduce__(self):
        raise TypeError('native resources cannot be copied or serialized')


class Transform(_Owner):
    def __init__(self, shape, axes, inverse):
        self.handle = _create(len(shape), (c_int64*len(shape))(*shape),
                              len(axes), (_i*len(axes))(*axes), inverse)
        if not self.handle:
            raise ShapeError('invalid FFT shape or axes')

    def run(self, x, out):
        if _run(self.handle, x.handle, out.handle):
            raise ExecutionError('FFT execution failed')

    def __del__(self, drop=_free):
        if getattr(self, 'handle', None):
            drop(self.handle)


class Sparse(_Owner):
    def __init__(self, shape, ptr, col, data):
        self.handle = _csr(*shape, data.size, ptr.ctypes.data, col.ctypes.data, data.ctypes.data)
        if not self.handle:
            raise ShapeError('invalid CSR structure or allocation failure')

    def multiply(self, x, out, schedule):
        if _mul(self.handle, x.handle, out.handle, schedule):
            raise ExecutionError('sparse product failed')

    def metrics(self, rhs, out, steps, tol, jacobi):
        residual = c_double()
        status = _metrics(self.handle, rhs.handle, out.handle, steps, tol, jacobi, byref(residual))
        if status < -1:
            raise ExecutionError('CG breakdown or invalid diagonal')
        return status, residual.value

    def solve(self, rhs, out, steps, tol, jacobi):
        status = _cg(self.handle, rhs.handle, out.handle, steps, tol, jacobi)
        if status == -1:
            raise ExecutionError('CG did not converge')
        if status < 0:
            raise ExecutionError('CG breakdown or invalid diagonal')
        return status

    def __del__(self, drop=_drop):
        if getattr(self, 'handle', None):
            drop(self.handle)

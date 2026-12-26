from __future__ import annotations

import ctypes
import operator
from ctypes import c_void_p, c_int64

import numpy as np

from ._runtime import lib, _bind, _f32, _c_f32, _ptr

_bind("metal_device_name", ctypes.c_char_p)
_bind("metal_buffer_alloc", c_void_p, c_int64)
_bind("metal_buffer_upload", None, c_void_p, _f32, c_int64)
_bind("metal_buffer_download", None, c_void_p, _f32, c_int64)
_bind("metal_buffer_free", None, c_void_p)


_stats = _bind('metal_memory_stats', ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int)
_clear = _bind('metal_workspace_clear', ctypes.c_int)


def memory_stats(reset=False):
    values = (ctypes.c_uint64 * 5)()
    if _stats(values, reset):
        raise RuntimeError('cannot inspect memory')
    return tuple(values)


def clear_workspace():
    if _clear():
        raise RuntimeError('cannot clear workspace')


def device_name() -> str:
    return lib.metal_device_name().decode()


_ints = _bind('metal_i32_alloc', c_void_p, c_int64)
_transfer = _bind('metal_i32_transfer', ctypes.c_int, c_void_p, c_void_p, c_int64, ctypes.c_int)
_apply = _bind('metal_i32_apply', ctypes.c_int, ctypes.c_int, c_void_p, c_void_p, c_void_p,
               ctypes.c_int32, ctypes.c_int)


class IntStorage:
    def __init__(self, size):
        self.handle = _ints(size)
        if not self.handle:
            raise RuntimeError('int32 allocation failed')

    def transfer(self, host, upload):
        if host.dtype != np.int32 or not host.flags.c_contiguous or (not upload and not host.flags.writeable):
            raise TypeError('expected contiguous int32 transfer')
        if _transfer(self.handle, host.ctypes.data, host.size, upload):
            raise RuntimeError('int32 transfer failed')

    def apply(self, op, rhs, out, scalar, first):
        if _apply(op, self.handle, rhs and rhs.handle, out.handle, scalar, first):
            raise RuntimeError('int32 kernel failed')

    def __del__(self, free=lib.metal_buffer_free):
        if getattr(self, 'handle', None):
            free(self.handle)

    def __reduce__(self):
        raise TypeError('native storage cannot be copied')


class DeviceBuffer:
    """RAII handle over a GPU-resident f32 buffer."""
    def __init__(self, nelem: int):
        nelem = operator.index(nelem)
        if not 0 < nelem < 2**62:
            raise ValueError('invalid buffer size')
        self._h = lib.metal_buffer_alloc(c_int64(nelem))
        if not self._h:
            raise RuntimeError("metal_buffer_alloc failed")
        self.nelem = int(nelem)

    @classmethod
    def from_numpy(cls, a) -> "DeviceBuffer":
        """Allocate a resident buffer and upload `a` (flattened f32)."""
        a = _c_f32(a).ravel()
        buf = cls(a.size)
        buf.upload(a)
        return buf

    def __enter__(self) -> DeviceBuffer:
        if not self._h:
            raise RuntimeError("DeviceBuffer has been freed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.free()

    def upload(self, a):
        """Replace the entire buffer with a host array of the same size."""
        if not self._h:
            raise RuntimeError("DeviceBuffer has been freed")
        a = _c_f32(a).ravel()
        if a.size != self.nelem:
            raise ValueError(f"expected {self.nelem} elements, got {a.size}")
        lib.metal_buffer_upload(self._h, _ptr(a), c_int64(self.nelem))

    def download(self, shape=None):
        """Copy the resident buffer to a new host array, optionally reshaped."""
        if not self._h:
            raise RuntimeError("DeviceBuffer has been freed")
        out = np.empty(self.nelem, dtype=np.float32)
        lib.metal_buffer_download(self._h, _ptr(out), c_int64(self.nelem))
        return out if shape is None else out.reshape(shape)

    @property
    def handle(self):
        return self._h

    def free(self):
        """Release the GPU buffer now (idempotent; also runs on __del__)."""
        h = getattr(self, "_h", None)
        if h:
            lib.metal_buffer_free(h); self._h = None

    def __del__(self):
        self.free()

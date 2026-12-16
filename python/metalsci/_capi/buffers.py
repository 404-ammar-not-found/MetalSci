from __future__ import annotations

import ctypes
from ctypes import c_void_p, c_int64

import numpy as np

from ._runtime import lib, _f32, _c_f32, _ptr

lib.metal_device_name.restype = ctypes.c_char_p
lib.metal_device_name.argtypes = []

lib.metal_buffer_alloc.argtypes = [c_int64]
lib.metal_buffer_alloc.restype = c_void_p
lib.metal_buffer_upload.argtypes = [c_void_p, _f32, c_int64]
lib.metal_buffer_upload.restype = None
lib.metal_buffer_download.argtypes = [c_void_p, _f32, c_int64]
lib.metal_buffer_download.restype = None
lib.metal_buffer_free.argtypes = [c_void_p]
lib.metal_buffer_free.restype = None



def device_name() -> str:
    return lib.metal_device_name().decode()


class DeviceBuffer:
    """RAII handle over a GPU-resident f32 buffer."""
    def __init__(self, nelem: int):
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

    def upload(self, a):
        a = _c_f32(a).ravel()
        assert a.size == self.nelem
        lib.metal_buffer_upload(self._h, _ptr(a), c_int64(self.nelem))

    def download(self, shape=None):
        """Copy the resident buffer to a new host array, optionally reshaped."""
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

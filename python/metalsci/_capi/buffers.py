from __future__ import annotations

import ctypes
import operator
import weakref
from ctypes import c_int64, c_void_p

import numpy as np

from ._runtime import _bind, _c_f32, _f32, _ptr, lib, native_error

_bind("metal_device_name", ctypes.c_char_p)
_bind("metal_buffer_alloc", c_void_p, c_int64)
_bind("metal_buffer_upload", None, c_void_p, _f32, c_int64)
_bind("metal_buffer_download", None, c_void_p, _f32, c_int64)
_bind("metal_buffer_free", None, c_void_p)


_stats = _bind(
    "metal_memory_stats",
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
)
_clear = _bind("metal_workspace_clear", ctypes.c_int)


def memory_stats(reset=False):
    values = (ctypes.c_uint64 * 5)()
    if _stats(values, reset):
        raise RuntimeError("cannot inspect memory")
    return tuple(values)


def clear_workspace():
    if _clear():
        raise RuntimeError("cannot clear workspace")


def device_name() -> str:
    return lib.metal_device_name().decode()


_ints = _bind("metal_i32_alloc", c_void_p, c_int64)
_transfer = _bind(
    "metal_i32_transfer",
    ctypes.c_int,
    c_void_p,
    c_void_p,
    c_int64,
    ctypes.c_int,
)
_apply = _bind(
    "metal_i32_apply",
    ctypes.c_int,
    ctypes.c_int,
    c_void_p,
    c_void_p,
    c_void_p,
    ctypes.c_int32,
    ctypes.c_int,
)


_mask = _bind("metal_mask_alloc", c_void_p, c_int64)
_download_mask = _bind(
    "metal_mask_download", ctypes.c_int, c_void_p, c_void_p, c_int64
)
_compare = _bind(
    "metal_compare_f32",
    ctypes.c_int,
    ctypes.c_int,
    c_void_p,
    c_void_p,
    ctypes.c_float,
    c_void_p,
)
_where = _bind(
    "metal_where_f32",
    ctypes.c_int,
    c_void_p,
    c_void_p,
    c_void_p,
    ctypes.c_float,
    ctypes.c_float,
    c_void_p,
)
_dims = ctypes.POINTER(c_int64)
_broadcast = _bind(
    "metal_i32_broadcast",
    ctypes.c_int,
    ctypes.c_int,
    c_void_p,
    ctypes.c_int,
    _dims,
    c_void_p,
    ctypes.c_int,
    _dims,
    c_void_p,
)


class _OwnedStorage:
    def __reduce__(self):
        raise TypeError("cannot serialise a native buffer handle")

    def _own(self):
        weakref.finalize(self, lib.metal_buffer_free, self.handle)


_packed = _bind("metal_packed_alloc", c_void_p, c_int64, ctypes.c_int)


class PackedStorage(_OwnedStorage):
    def __init__(self, size, bfloat):
        self.handle = _packed(size, bfloat)
        if not self.handle:
            raise MemoryError(native_error("16-bit allocation failed"))
        self._own()


class MaskStorage(_OwnedStorage):
    def __init__(self, size):
        self.handle = _mask(size)
        if not self.handle:
            raise RuntimeError(native_error("mask allocation failed"))
        self._own()

    def download(self, shape):
        host = np.empty(shape, dtype=np.bool_)
        if _download_mask(self.handle, host.ctypes.data, host.size):
            raise RuntimeError("mask download failed")
        return host

    def compare(self, op, a, b, scalar):
        if _compare(op, a.handle, b and b.handle, scalar, self.handle):
            raise RuntimeError("comparison failed")

    def select(self, a, b, yes, no, target):
        if _where(
            self.handle, a and a.handle, b and b.handle, yes, no, target.handle
        ):
            raise RuntimeError("selection failed")


_long_alloc = _bind("metal_i64_alloc", c_void_p, c_int64)
_long_transfer = _bind(
    "metal_i64_transfer",
    ctypes.c_int,
    c_void_p,
    c_void_p,
    c_int64,
    ctypes.c_int,
)


class LongStorage(_OwnedStorage):
    def __init__(self, size):
        self.handle = _long_alloc(size)
        if not self.handle:
            raise MemoryError(native_error("int64 allocation failed"))
        self._own()

    def transfer(self, host, upload):
        if (
            host.dtype != np.int64
            or not host.flags.c_contiguous
            or (not upload and not host.flags.writeable)
        ):
            raise TypeError("expected contiguous int64 transfer")
        if _long_transfer(self.handle, host.ctypes.data, host.size, upload):
            raise RuntimeError("int64 transfer failed")


class IntStorage(_OwnedStorage):
    def __init__(self, size):
        self.handle = _ints(size)
        if not self.handle:
            raise RuntimeError(native_error("int32 allocation failed"))
        self._own()

    def transfer(self, host, upload):
        if (
            host.dtype != np.int32
            or not host.flags.c_contiguous
            or (not upload and not host.flags.writeable)
        ):
            raise TypeError("expected contiguous int32 transfer")
        if _transfer(self.handle, host.ctypes.data, host.size, upload):
            raise RuntimeError("int32 transfer failed")

    def apply(self, op, rhs, out, scalar, first):
        if _apply(
            op, self.handle, rhs and rhs.handle, out.handle, scalar, first
        ):
            raise RuntimeError("int32 kernel failed")

    def broadcast(self, op, left, right, rhs, out):
        if _broadcast(
            op,
            self.handle,
            len(left),
            (c_int64 * len(left))(*left),
            rhs.handle,
            len(right),
            (c_int64 * len(right))(*right),
            out.handle,
        ):
            raise RuntimeError("int32 broadcast failed")


_select_rows = _bind(
    "metal_select_rows",
    c_void_p,
    c_void_p,
    c_void_p,
    c_int64,
    c_int64,
    ctypes.POINTER(c_int64),
)


_normalise = _bind(
    "metal_normalise_indices", ctypes.c_int, c_void_p, c_void_p, c_int64
)


_range = _bind("metal_index_range", ctypes.c_int, c_void_p)
_assign = _bind(
    "metal_assign_indices", ctypes.c_int, c_void_p, c_void_p, c_void_p
)


def index_range(out):
    if _range(out.handle):
        raise RuntimeError("index range failed")


def assign_indices(x, ids, values):
    status = _assign(x.handle, ids.handle, values.handle)
    if status == 3:
        raise IndexError(native_error("index out of bounds"))
    if status:
        raise RuntimeError(native_error("indexed assignment failed"))


def normalise_indices(ids, out, width):
    status = _normalise(ids.handle, out.handle, width)
    if status == 3:
        raise IndexError(native_error("index out of bounds"))
    if status:
        raise RuntimeError(native_error("index normalisation failed"))


def select_rows(x, ids, width, inner):
    count = c_int64()
    handle = _select_rows(
        x.handle, ids.handle, width, inner, ctypes.byref(count)
    )
    if not handle:
        if count.value == -1:
            raise IndexError("empty or out-of-range selection")
        raise RuntimeError(native_error("resident selection failed"))
    if isinstance(x, (IntStorage, LongStorage)):
        storage = object.__new__(type(x))
        storage.handle = handle
        storage._own()
        return storage, count.value
    return DeviceBuffer._adopt(handle, count.value), count.value


class DeviceBuffer:
    """RAII handle over a GPU-resident f32 buffer."""

    @staticmethod
    def _size(nelem: int) -> int:
        nelem = operator.index(nelem)
        if not 0 < nelem < 2**62:
            raise ValueError("invalid buffer size")
        return nelem

    def __init__(self, nelem: int):
        self.nelem = self._size(nelem)
        self._h = lib.metal_buffer_alloc(c_int64(self.nelem))
        if not self._h:
            raise RuntimeError(native_error("metal_buffer_alloc failed"))
        self._release = weakref.finalize(self, lib.metal_buffer_free, self._h)

    @classmethod
    def _adopt(cls, handle, size: int) -> DeviceBuffer:
        # Take ownership before checking metadata so failed validation releases the handle.
        buf = object.__new__(cls)
        buf._h = handle
        buf._release = weakref.finalize(buf, lib.metal_buffer_free, handle)
        buf.nelem = cls._size(size)
        return buf

    @classmethod
    def _from_pool(cls, pool, size: int) -> DeviceBuffer:
        size = cls._size(size)
        handle = pool.allocate(size)
        if not handle:
            raise MemoryError(native_error("native pool allocation failed"))
        return cls._adopt(handle, size)

    @classmethod
    def from_numpy(cls, a) -> DeviceBuffer:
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
        """Release the GPU buffer now (idempotent; also runs on collection)."""
        self._h = None
        self._release()

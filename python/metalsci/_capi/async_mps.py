"""Opt-in submission of resident f32 products to Metal's command queue."""
from __future__ import annotations

import ctypes as ct
import operator
from functools import lru_cache

from ._runtime import lib
from .buffers import DeviceBuffer


class _Command(ct.c_void_p):
    # ctypes constructs the owner directly from submit's return value. Keeping a
    # local reference during a blocking call also protects against job.close().
    def __del__(self, runtime=lib):
        runtime.metal_job_free(self)


@lru_cache(maxsize=1)
def _bind():
    # Don't require the new ABI just to import or use synchronous operations.
    try:
        submit = lib.metal_mps_matmul_submit
    except AttributeError as exc:
        raise RuntimeError("rebuild libmetalsci for asynchronous MPS support") from exc
    error_args = [ct.POINTER(ct.c_char), ct.c_int]
    lib.metal_job_free.argtypes = [ct.c_void_p]
    lib.metal_job_free.restype = None
    submit.argtypes = [ct.c_void_p] * 3 + [ct.c_int64] * 3 + error_args
    submit.restype = _Command
    for fn in (lib.metal_job_poll, lib.metal_job_wait):
        fn.argtypes = [ct.c_void_p, *error_args]
        fn.restype = ct.c_int
    return submit


class MetalJob:
    """One submitted command. Check completion before accessing shared bytes."""

    def __init__(self, command: _Command):
        if not isinstance(command, _Command) or not command:
            raise TypeError("expected a submitted Metal command")
        self._command: _Command | None = command

    def _check(self, fn) -> bool:
        command = self._command
        if command is None:
            raise RuntimeError("Metal job is closed")
        error = ct.create_string_buffer(1024)
        status = fn(command, error, len(error))
        if status < 0:
            raise RuntimeError(error.value.decode(errors="replace"))
        return status == 1

    def done(self) -> bool:
        """Poll without waiting. Raises RuntimeError on GPU failure."""
        return self._check(lib.metal_job_poll)

    def wait(self) -> None:
        """Wait for completion, raising RuntimeError on GPU failure. Repeatable."""
        self._check(lib.metal_job_wait)

    def close(self) -> None:
        """Discard the job without waiting or cancelling (also automatic on GC)."""
        self._command = None


def matmul_resident_mps_async(A: DeviceBuffer, B: DeviceBuffer, C: DeviceBuffer,
                              M: int, K: int, N: int) -> MetalJob:
    """Submit C[M,N] = A[M,K] @ B[K,N] to MPS without waiting or copying.

    Buffers can be freed after submission. Do not download outputs or overwrite
    inputs until the relevant jobs complete. No CPU fallback or implicit waits.
    """
    dims = tuple(map(operator.index, (M, K, N)))
    if any(not 0 < d < 2**63 for d in dims):
        raise ValueError("dimensions must be positive int64 values")
    if not all(isinstance(buf, DeviceBuffer) for buf in (A, B, C)):
        raise TypeError("expected DeviceBuffer operands")
    error = ct.create_string_buffer(1024)
    submit = _bind()
    command = submit(A.handle, B.handle, C.handle, *dims, error, len(error))
    if not command:
        raise RuntimeError(error.value.decode(errors="replace"))
    return MetalJob(command)

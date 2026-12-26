"""Context-local policy for the native exact-size lease cache."""
from __future__ import annotations

from contextvars import ContextVar, Token
from operator import index
from threading import Lock

from .._capi import DeviceBuffer, pool as native

_active: ContextVar[MemoryPool | None] = ContextVar('metalsci_pool', default=None)


class MemoryPool:
    """Cache at most max_bytes of idle Tensor storage until context exit."""

    def __init__(self, max_bytes: int):
        self._limit = index(max_bytes)
        if not 0 <= self._limit < 2**64:
            raise ValueError('cache limit must fit uint64')
        self._lock = Lock()
        self._token: Token | None = None
        self._pool: native._Pool | None = None
        self._hits = 0

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return self._pool.cached_bytes if self._pool else 0

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits + (self._pool.hits if self._pool else 0)

    def __enter__(self) -> MemoryPool:
        with self._lock:
            if self._token is not None:
                raise RuntimeError('pool already active')
            self._pool = native.create(self._limit)
            self._token = _active.set(self)
        return self

    def __exit__(self, *exc) -> None:
        with self._lock:
            assert self._token is not None and self._pool is not None
            _active.reset(self._token)
            self._token = None
            self._hits += self._pool.hits
            self._pool.close()
            self._pool = None

    def _take(self, size: int) -> DeviceBuffer:
        # Serialize handle use with context exit, not with GPU execution.
        with self._lock:
            if self._pool is None:
                return DeviceBuffer(size)
            buf = object.__new__(DeviceBuffer)
            buf.nelem = size
            buf._h = self._pool.allocate(size)
            if not buf._h:
                raise MemoryError('native pool allocation failed')
            return buf


def allocate(size: int) -> DeviceBuffer:
    pool = _active.get()
    return DeviceBuffer(size) if pool is None else pool._take(size)

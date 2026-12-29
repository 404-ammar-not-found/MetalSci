"""Optional nanobind object adapter and interpreter-neutral ABI for the same pool."""

import ctypes as ct
import os
import sysconfig
import weakref
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from ._runtime import _bind, library_path, native_error


def _accelerator():
    if os.getenv("METALSCI_NANOBIND") != "1":
        return None
    path = Path(library_path()).with_name(
        "_metalsci_core" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    if not path.exists():
        path = path.with_name("_metalsci_core.abi3.so")
    spec = spec_from_file_location("_metalsci_core", path)
    if not spec or not spec.loader or not path.exists():
        raise ImportError(
            f"build the nanobind accelerator for this interpreter: {path}"
        )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


accelerator = _accelerator()
_create = _bind("metal_pool_create", ct.c_void_p, ct.c_uint64)
_allocate = _bind("metal_pool_allocate", ct.c_void_p, ct.c_void_p, ct.c_int64)
_stats = _bind("metal_pool_stats", ct.c_uint64, ct.c_void_p, ct.c_int)
_close = _bind("metal_pool_close", None, ct.c_void_p)


class _Pool:
    def __init__(self, limit):
        self.handle = _create(limit)
        if not self.handle:
            raise MemoryError(native_error("pool creation failed"))
        self._release = weakref.finalize(self, _close, self.handle)

    def allocate(self, size):
        return _allocate(self.handle, size)

    @property
    def cached_bytes(self):
        return _stats(self.handle, 0)

    @property
    def hits(self):
        return _stats(self.handle, 1)

    def close(self):
        self.handle = None
        self._release()


create = accelerator.pool if accelerator else _Pool

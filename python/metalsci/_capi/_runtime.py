"""One native library per process and shared NumPy pointer conversions."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from ctypes import POINTER, c_char_p, c_float, c_int32

import numpy as np


def _find_dylib() -> str:
    """Prefer an explicit override, then the bundled library, then a source build."""
    # METALSCI_DYLIB is the current name; METALMM_DYLIB is the pre-rename spelling,
    # still honoured so existing scripts do not break.
    for var in ("METALSCI_DYLIB", "METALMM_DYLIB"):
        override = os.environ.get(var)
        if override:
            if not os.path.exists(override):
                raise FileNotFoundError(f"{var}={override!r} does not exist")
            return override

    here = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )  # .../metalsci
    repo_root = os.path.dirname(os.path.dirname(here))  # source checkout root
    candidates = [
        os.path.join(here, "libmetalsci.dylib"),  # bundled beside package
        os.path.join(repo_root, "build", "libmetalsci.dylib"),
        os.path.join(repo_root, "build", "Release", "libmetalsci.dylib"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    installed = "site-packages" in here or "dist-packages" in here
    hint = (
        "Install the macOS arm64 wheel or build from a source checkout:\n"
        if installed
        else "Build the native library first, from the repository root:\n"
    )
    raise FileNotFoundError(
        "Could not locate libmetalsci.dylib.\n"
        + hint
        + "  cmake -S . -B build -G Ninja && cmake --build build\n"
        "then point at it with METALSCI_DYLIB=/abs/path/to/libmetalsci.dylib\n"
        f"Searched: {candidates}"
    )


dylib_path = _find_dylib()
lib = ctypes.CDLL(dylib_path)


def _bind(name: str, restype: type | None, *argtypes: type) -> Callable:
    """Declare a C signature on the shared CDLL. Use None for a void return."""
    # CDLL caches attribute lookups (but not lib[name]). Never silently change
    # a signature already used by another wrapper, especially a handle type.
    fn = getattr(lib, name)
    if fn.argtypes is None:
        fn.restype = restype
        fn.argtypes = list(argtypes)
    elif tuple(fn.argtypes) != argtypes or fn.restype is not restype:
        raise TypeError(f"Conflicting ctypes signature for {name}")
    return fn


def last_error() -> str:
    """Why this thread's most recent failed native call failed, if recorded."""
    message = _bind("metal_last_error", c_char_p)()
    return message.decode(errors="replace") if message else ""


def native_error(message: str) -> str:
    """Append the reason the most recent native call gave for failing, if any.

    Call this straight after the failing call: every exported C function
    clears the message on entry.
    """
    reason = last_error()
    return f"{message}: {reason}" if reason else message


def library_path() -> str:
    """Absolute path of the loaded libmetalsci.dylib (used by metalsci.ffi)."""
    return dylib_path


_f32 = POINTER(c_float)
_i32 = POINTER(c_int32)


def _c_f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(_f32)


def _ptr_i32(a: np.ndarray):
    return a.ctypes.data_as(_i32)

"""Native jax.jit integration via XLA FFI.

`metalsci.ffi.matmul(a, b)` is a **jittable** matmul: it lowers to an XLA FFI
custom call that dispatches to our Metal (MPS) matmul, so it composes inside
`jax.jit` with the rest of a JAX program. This is the supported "call native code
from JAX" mechanism (distinct from a PJRT *device*; see docs/ARCHITECTURE.md#jax-execution).

Requires libmetalsci built with the FFI handler:
    cmake -S . -B build -G Ninja \\
        -DJAX_FFI_INCLUDE_DIR=$(python -c "import jax.ffi; print(jax.ffi.include_dir())")
"""

from __future__ import annotations

import ctypes
from functools import cache

import jax
import jax.numpy as jnp

from . import _capi


@cache
def _register_target(target: str, symbol: str) -> None:
    """Register each CPU-backend custom call once, using the loaded dylib."""
    try:
        handler = getattr(_capi.lib, symbol)
    except AttributeError as exc:
        raise RuntimeError(
            f"libmetalsci lacks {symbol}. Reconfigure with:\n"
            "  cmake -S . -B build -G Ninja "
            "-DJAX_FFI_INCLUDE_DIR=$(python -c 'import jax.ffi; print(jax.ffi.include_dir())')"
        ) from exc
    handler.restype = ctypes.c_void_p
    jax.ffi.register_ffi_target(
        target, jax.ffi.pycapsule(handler()), platform="cpu"
    )


def matmul(a, b):
    """Jittable C = A @ B (rank-2 f32) via an XLA FFI call into Metal/MPS."""
    _register_target("metalsci_matmul", "metal_ffi_matmul_handler")
    a = jnp.asarray(a, dtype=jnp.float32)
    b = jnp.asarray(b, dtype=jnp.float32)
    m, _ = a.shape
    n = b.shape[1]
    out_type = jax.ShapeDtypeStruct((m, n), jnp.float32)
    return jax.ffi.ffi_call(
        "metalsci_matmul", out_type, vmap_method="sequential"
    )(a, b)

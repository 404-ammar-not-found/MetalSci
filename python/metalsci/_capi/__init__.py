"""Flat binding facade. Each feature owns its ctypes signatures and wrappers."""

from ._runtime import lib, dylib_path, library_path
from .buffers import DeviceBuffer, device_name
from .matmul import (
    matmul,
    matmul_mps,
    matmul_cpu,
    matmul_auto,
    matmul_resident,
    matmul_resident_mps,
)
from .reduce import reduce_sum, reduce_sum_resident
from .cholesky import cholesky, cholesky_resident
from .batched_solve import (
    batched_solve,
    batched_solve_cpu,
    batched_solve_resident,
)
from .df64 import (
    df64_binop,
    df64_binop_resident,
    df64_stencil3,
    to_df64,
    from_df64,
)
from .mlp import Mlp

__all__ = (
    "lib",
    "dylib_path",
    "library_path",
    "device_name",
    "DeviceBuffer",
    "matmul",
    "matmul_mps",
    "matmul_cpu",
    "matmul_auto",
    "matmul_resident",
    "matmul_resident_mps",
    "reduce_sum",
    "reduce_sum_resident",
    "cholesky",
    "cholesky_resident",
    "batched_solve",
    "batched_solve_cpu",
    "batched_solve_resident",
    "df64_binop",
    "df64_binop_resident",
    "df64_stencil3",
    "to_df64",
    "from_df64",
    "Mlp",
)

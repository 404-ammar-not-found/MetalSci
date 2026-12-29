"""Numerical computing on Apple Silicon.

Use linalg for matrix operations, repro for reproducible reductions, and
optimize, signal and stats for fitting and spectral analysis. JAX and MLX
integrations are optional and imported separately.
"""

from .cluster import emeans
from . import spatial, neighbors, control, sequence
from .control import kalman_filter
from .spatial import topk
from . import (
    cluster,
    bsolve,
    errors,
    linalg,
    mlp,
    optimize,
    refine,
    repro,
    routing,
    signal,
    stats,
)
from ._capi import (
    DeviceBuffer,
    device_name,
    library_path,
    reduce_sum,
    reduce_sum_resident,
    df64_binop,
    df64_binop_resident,
    df64_stencil3,
    to_df64,
    from_df64,
)
from ._core.tensor import Tensor
from . import (
    fft,
    integrate,
    special,
    interpolate,
    interop,
    dtypes,
    sparse,
    memory,
)
from ._core.long import LongTensor
from .dtypes import float32, int32, int64, bool_, result_type
from ._core.mask import BoolTensor, compare, where
from ._core.ops import (
    add,
    sub,
    mul,
    div,
    fmax,
    fmin,
    neg,
    abs,
    exp,
    sqrt,
    transpose,
    sum_axis,
    mean,
    squared_sum,
    interp,
    variance,
    std,
    trapezoid,
    fir,
    argmin,
    argmax,
    histogram,
    segment_sum,
    scatter_add,
)
from ._core.creation import randn
from ._core.empty import EmptyTensor
from ._core.packed import PackedTensor, astype, promote
from .dtypes import float16, bfloat16
from . import random, scheduling
from ._core.integer import IntTensor
from ._core.arrays import concatenate, stack, split, take, pad, masked_select
from ._core.scientific import covariance, interp_grid
from ._core.pool import MemoryPool
from ._core.views import StridedView
from ._dispatch.graph import Event, Graph
from ._dispatch.compiler import compile_graph, compile, MatrixReductionPlan
from ._dispatch.pointwise_compiler import compile_pointwise
from ._dispatch.pointwise import PointwisePlan
from ._core.creation import empty, tensor, full, zeros, ones, eye
from .linalg import (
    DEVICES as DEVICES,
    devices,
    matmul,
    bmm,
    matmul_resident_mps_async,
    cholesky,
    cholesky_resident,
    solve,
    batched_solve,
    batched_solve_cpu,
    batched_solve_resident,
)
from . import operators, testing
from .mlp import DEVICES as MLP_DEVICES, CpuMlp, Mlp, prefer_gpu

# Single source of truth for the version; pyproject.toml reads this attribute.
__version__ = "1.1.0"

__all__ = (
    "__version__",
    "scheduling",
    "random",
    "float16",
    "bfloat16",
    "PackedTensor",
    "EmptyTensor",
    "astype",
    "promote",
    "cluster",
    "spatial",
    "control",
    "sequence",
    "kalman_filter",
    "neighbors",
    "topk",
    "emeans",
    "linalg",
    "operators",
    "testing",
    "mlp",
    "matmul",
    "bmm",
    "std",
    "fir",
    "randn",
    "compile",
    "compile_pointwise",
    "MatrixReductionPlan",
    "bool_",
    "BoolTensor",
    "compare",
    "where",
    "matmul_resident_mps_async",
    "device_name",
    "devices",
    "library_path",
    "DeviceBuffer",
    "Tensor",
    "MemoryPool",
    "StridedView",
    "Event",
    "Graph",
    "compile_graph",
    "fft",
    "integrate",
    "special",
    "interpolate",
    "interop",
    "dtypes",
    "sparse",
    "memory",
    "float32",
    "int32",
    "IntTensor",
    "int64",
    "LongTensor",
    "masked_select",
    "result_type",
    "concatenate",
    "stack",
    "split",
    "take",
    "pad",
    "interp_grid",
    "squared_sum",
    "variance",
    "covariance",
    "trapezoid",
    "interp",
    "mean",
    "sum_axis",
    "argmin",
    "argmax",
    "scatter_add",
    "histogram",
    "segment_sum",
    "PointwisePlan",
    "tensor",
    "empty",
    "full",
    "zeros",
    "ones",
    "eye",
    "transpose",
    "add",
    "sub",
    "mul",
    "div",
    "fmax",
    "fmin",
    "neg",
    "abs",
    "exp",
    "sqrt",
    "errors",
    "Mlp",
    "CpuMlp",
    "prefer_gpu",
    "MLP_DEVICES",
    "reduce_sum",
    "reduce_sum_resident",
    "cholesky",
    "cholesky_resident",
    "routing",
    "repro",
    "bsolve",
    "refine",
    "solve",
    "optimize",
    "signal",
    "stats",
    "batched_solve",
    "batched_solve_cpu",
    "batched_solve_resident",
    "df64_binop",
    "df64_binop_resident",
    "df64_stencil3",
    "to_df64",
    "from_df64",
)

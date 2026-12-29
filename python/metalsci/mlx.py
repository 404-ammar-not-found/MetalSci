"""Optional, lazy MLX integration for MetalSci curve fitting."""

from ctypes import c_char_p
from functools import cache

import mlx.core as mx

from ._capi._runtime import _bind
from .optimize import FitResult
from .optimize._policy import _dimensions
from ._integrations.mlx_bootstrap import BootstrapResult, bootstrap
from ._integrations.mlx_grad import fit_params
from ._integrations.mlx_peaks import fit_peaks

__all__ = (
    "curve_fit",
    "fit_params",
    "bootstrap",
    "BootstrapResult",
    "fit_peaks",
)


@cache
def _kernel():
    # Reuse the exact solver embedded in the native build. MLX supplies its
    # own entry point, buffers, dependencies and stream; no NumPy round trip.
    source = _bind("metal_curve_fit_source", c_char_p)().decode()
    return mx.fast.metal_kernel(
        name="metalsci_curve_fit",
        input_names=["x", "y", "initial"],
        output_names=["params", "rss", "status", "iterations"],
        header="#define METALSCI_MLX 1\n" + source,
        source="""uint tid = thread_position_in_grid.x;
                  fit_curve(x, y, initial, params, rss, status, iterations,
                            tid/32, tid%32, SAMPLES, NPARAMS, LIMIT);""",
        compile_options={"math_mode": "safe"},
    )


def curve_fit(model, x, y, initial, *, max_iter=40):
    """Same contract as metalsci.optimize.curve_fit, returning lazy MLX arrays."""
    x, y, initial = (
        a if isinstance(a, mx.array) else mx.array(a) for a in (x, y, initial)
    )
    if any(
        not (
            mx.issubdtype(a.dtype, mx.integer)
            or mx.issubdtype(a.dtype, mx.floating)
        )
        for a in (x, y, initial)
    ):
        raise TypeError("expected real numeric arrays")
    shape, batch, n, limit = _dimensions(model, x, y, initial, max_iter)
    initial = mx.broadcast_to(initial, shape + (n,))
    outputs = _kernel()(
        inputs=[a.astype(mx.float32) for a in (x, y, initial)],
        template=[("SAMPLES", x.size), ("NPARAMS", n), ("LIMIT", limit)],
        grid=(batch * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[initial.shape, shape, shape, shape],
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.int32],
        stream=mx.gpu,
    )
    return FitResult(*outputs, backend="mlx", objective=outputs[1])

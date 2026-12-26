"""Shared fit dimensions for traced adapters and solver selection for host fits."""
import math
import operator

import numpy as np


def _dimensions(model, x, y, initial, max_iter):
    if model not in ("gaussian", "exponential"):
        raise ValueError("model must be 'gaussian' or 'exponential'")
    n = 4 if model == "gaussian" else 3
    limit = operator.index(max_iter)
    if not 1 <= limit <= 256:
        raise ValueError("max_iter must be in [1, 256]")
    if x.ndim != 1 or x.size < n or y.ndim < 1 or y.shape[-1] != x.size:
        raise ValueError(f"x must be [samples] and y [..., samples], with samples >= {n}")
    shape = y.shape[:-1]
    if not initial.ndim or initial.shape[-1] != n:
        raise ValueError(f"initial must have {n} parameters per curve")
    batch = math.prod(shape)
    if batch < 1 or batch * max(x.size, 32) > 2**31 - 1:
        raise ValueError("empty or oversized batch")
    return shape, batch, n, limit


def _select_backend(
    model, backend, precision, *, options, custom, loss, f_scale, shape, max_iter, automatic
) -> tuple[str, bool]:
    """Return solver and whether Metal needs the extended kernel.

    Only explicit 'auto' opts into measured CPU routing. An omitted backend
    keeps the original defaults, and forced backends must never fall back.
    """
    advanced = custom or loss != "linear"
    requested = {"f32": "metal", "f64": "scipy", "refined": "hybrid"}.get(precision)
    plain = not advanced and not options and model in ("gaussian", "exponential")
    if backend == "auto" and plain and precision is None:
        from ._cpu import prefer_cpu

        if prefer_cpu(model, math.prod(shape[:-1]), shape[-1], max_iter, automatic):
            backend = "cpu"
    if backend in (None, "auto"):
        backend = requested or ("scipy" if advanced else "metal")
    if backend == "cpu":
        if not plain or precision == "refined":
            raise ValueError("cpu supports only plain gaussian and exponential fits in f32 or f64")
        return backend, options
    if requested and backend != requested:
        raise ValueError("backend and precision disagree")
    if backend == "metal" and not custom and loss in ("huber", "soft_l1"):
        if not float(np.finfo(np.float32).tiny) <= f_scale <= float(np.finfo(np.float32).max):
            raise ValueError("f_scale must be a positive normal float32")
        options = True
    elif advanced and backend != "scipy":
        raise ValueError('this model or option requires backend="scipy"')
    if backend == "hybrid" and (options or model not in ("gaussian", "exponential")):
        raise ValueError("hybrid supports plain gaussian and exponential only")
    return backend, options

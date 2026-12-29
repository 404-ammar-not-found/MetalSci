"""Explicit, context-local host fit calibration. No implicit profile discovery."""

import hashlib
import json
import math
import platform
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from types import MappingProxyType

import numpy as np

from .. import __version__, device_name, library_path
from ._cpu import _profile
from ._policy import _MAX_FIT_ITERATIONS

_SCHEMA = 1
_MIN_REPS, _MAX_REPS = 5, 101
_MAX_AGE = 30 * 86400


def _environment():
    # Only called when creating or explicitly activating a profile.
    with open(library_path(), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return dict(
        device=device_name(),
        machine=platform.machine(),
        os=platform.release(),
        metalsci=__version__,
        numpy=np.__version__,
        dylib_sha256=digest,
    )


def _number(value):
    return (
        type(value) in (int, float)
        and 0 < value < 1e30
        and math.isfinite(value)
    )


def _summary(times):
    center = median(times)
    return center, median(abs(t - center) for t in times)


def _winner(cpu, metal):
    """Require a substantial lead outside both arms' typical timing noise."""
    if not all(
        isinstance(t, list)
        and _MIN_REPS <= len(t) <= _MAX_REPS
        and all(map(_number, t))
        for t in (cpu, metal)
    ) or len(cpu) != len(metal):
        raise ValueError("invalid paired fit timings")
    c, dc = _summary(cpu)
    g, dg = _summary(metal)
    if abs(c - g) <= max(0.10 * min(c, g), 2 * (dc + dg)):
        return None
    return "cpu" if c < g else "metal"


def _valid_grid(batch, samples, minimum):
    return (
        batch > 0
        and samples >= minimum
        and batch * max(samples, 32) <= 2**31 - 1
    )


def _check_benchmark(args):
    if (
        not _MIN_REPS <= args.reps <= _MAX_REPS
        or not 1 <= args.max_iter <= _MAX_FIT_ITERATIONS
    ):
        raise ValueError(
            f"need {_MIN_REPS}..{_MAX_REPS} repeats and 1..{_MAX_FIT_ITERATIONS} iterations"
        )
    # The synthetic workload requires four samples even for exponential fits.
    if (
        args.seed < 0
        or min(args.batches) < 1
        or min(args.samples) < 4
        or not _valid_grid(max(args.batches), max(args.samples), 4)
    ):
        raise ValueError("invalid grid or seed")


def _routes(profile):
    if (
        not isinstance(profile, dict)
        or type(profile.get("schema")) is not int
        or profile["schema"] != _SCHEMA
    ):
        raise ValueError("unsupported fit profile schema")
    stamp = profile.get("created")
    if not _number(stamp) or not 0 <= time.time() - stamp <= _MAX_AGE:
        raise ValueError("stale or future fit profile; recalibrate")
    if profile.get("environment") != _environment():
        raise ValueError("fit profile device or build mismatch; recalibrate")
    records = profile.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("expected fit measurements")
    routes = {}
    for row in records:
        if not isinstance(row, dict) or row.get("quality_passed") is not True:
            raise ValueError("unchecked fit measurement")
        key = (
            row.get("model"),
            row.get("batch"),
            row.get("samples"),
            row.get("max_iter"),
            row.get("automatic"),
        )
        model, batch, samples, limit, automatic = key
        if (
            model not in ("gaussian", "exponential")
            or type(automatic) is not bool
            or not all(
                type(n) is int and n > 0 for n in (batch, samples, limit)
            )
            or not _valid_grid(batch, samples, 4 if model == "gaussian" else 3)
            or limit > _MAX_FIT_ITERATIONS
            or key in routes
        ):
            raise ValueError("invalid or duplicate fit key")
        routes[key] = _winner(row.get("cpu_ms"), row.get("metal_ms"))
    return MappingProxyType(routes)


def _write_profile(path, records, seed):
    profile = dict(
        schema=_SCHEMA,
        created=time.time(),
        environment=_environment(),
        seed=seed,
        records=records,
    )
    _routes(profile)
    data = json.dumps(profile, indent=2, allow_nan=False)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf8", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def use_fit_profile(path):
    """Use a validated local JSON snapshot for plain host curve_fit(backend='auto').

    Read and check freshness on entry only. Invalid/stale profiles raise ValueError;
    missing files raise OSError. Unmeasured shapes and ties retain static routing.
    Scopes nest and restore the previous policy even on exceptions.
    """
    routes = _routes(json.loads(Path(path).read_text(encoding="utf8")))
    token = _profile.set(routes)
    try:
        yield
    finally:
        _profile.reset(token)

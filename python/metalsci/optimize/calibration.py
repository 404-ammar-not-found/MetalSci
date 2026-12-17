"""Explicit, context-local host fit calibration. No implicit profile discovery."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median
import time
from types import MappingProxyType

import numpy as np

from .. import __version__, device_name, library_path
from ._cpu import _profile

_SCHEMA = 1
_MAX_AGE = 30 * 86400


def _environment():
    # Only called when creating or explicitly activating a profile.
    with open(library_path(), 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return dict(device=device_name(), machine=platform.machine(), os=platform.release(),
                metalsci=__version__, numpy=np.__version__, dylib_sha256=digest)


def _number(value):
    return type(value) in (int, float) and 0 < value < 1e30 and math.isfinite(value)


def _summary(times):
    center = median(times)
    return center, median(abs(t - center) for t in times)


def _winner(cpu, metal):
    """Require a substantial lead outside both arms' typical timing noise."""
    if not all(isinstance(t, list) and 5 <= len(t) <= 101 and all(map(_number, t))
               for t in (cpu, metal)) or len(cpu) != len(metal):
        raise ValueError('invalid paired fit timings')
    c, dc = _summary(cpu)
    g, dg = _summary(metal)
    if abs(c - g) <= max(.10 * min(c, g), 2 * (dc + dg)):
        return None
    return 'cpu' if c < g else 'metal'


def _routes(profile):
    if (not isinstance(profile, dict) or type(profile.get('schema')) is not int
            or profile['schema'] != _SCHEMA):
        raise ValueError('unsupported fit profile schema')
    stamp = profile.get('created')
    if not _number(stamp) or not 0 <= time.time() - stamp <= _MAX_AGE:
        raise ValueError('stale or future fit profile; recalibrate')
    if profile.get('environment') != _environment():
        raise ValueError('fit profile device or build mismatch; recalibrate')
    records = profile.get('records')
    if not isinstance(records, list) or not records:
        raise ValueError('expected fit measurements')
    routes = {}
    for row in records:
        if not isinstance(row, dict) or row.get('quality_passed') is not True:
            raise ValueError('unchecked fit measurement')
        key = (row.get('model'), row.get('batch'), row.get('samples'),
               row.get('max_iter'), row.get('automatic'))
        model, batch, samples, limit, automatic = key
        if (model not in ('gaussian', 'exponential') or type(automatic) is not bool
                or not all(type(n) is int and n > 0 for n in (batch, samples, limit))
                or samples < (4 if model == 'gaussian' else 3) or limit > 256
                or batch * max(samples, 32) > 2**31 - 1 or key in routes):
            raise ValueError('invalid or duplicate fit key')
        routes[key] = _winner(row.get('cpu_ms'), row.get('metal_ms'))
    return MappingProxyType(routes)


@contextmanager
def use_fit_profile(path):
    """Use a validated local JSON snapshot for plain host curve_fit(backend='auto').

    Read and check freshness on entry only. Invalid/stale profiles raise ValueError;
    missing files raise OSError. Unmeasured shapes and ties retain static routing.
    Scopes nest and restore the previous policy even on exceptions.
    """
    routes = _routes(json.loads(Path(path).read_text(encoding='utf8')))
    token = _profile.set(routes)
    try:
        yield
    finally:
        _profile.reset(token)

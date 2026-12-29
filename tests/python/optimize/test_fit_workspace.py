"""Allocation and bitwise isolation checks on the forced native Metal paths."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os

import numpy as np
import pytest

from metalsci._capi._runtime import lib
from metalsci.optimize import curve_fit, fit_peaks


def stats():
    values = (ctypes.c_uint64 * 4)()
    assert lib.metal_fit_pool_stats(values) == 0
    return tuple(values)


def fit(kind, shift, samples=83, bad=False):
    x = np.linspace(-4, 4, samples)
    y = np.tile(np.exp(-0.5 * ((x - shift) / 0.8) ** 2) + 0.2, (17, 1))
    if bad:
        y[0, 3] = np.nan
    if kind == "multi":
        r = fit_peaks(x, y, initial=[[1.0, 0.0, 0.9]], backend="metal")
    else:
        options = {}
        if kind == "weighted":
            options = dict(
                weights=np.linspace(0.5, 1.5, samples), covariance=True
            )
        r = curve_fit(
            "gaussian", x, y, [1.0, 0.0, 0.9, 0.1], backend="metal", **options
        )
    assert r.backend == "metal" and r.status[0] == (2 if bad else 0)
    assert r.converged[1:].all()
    return {
        k: a.tobytes() for k, a in vars(r).items() if isinstance(a, np.ndarray)
    }


@pytest.mark.parametrize(
    "kind,buffers", [("multi", 6), ("plain", 7), ("weighted", 11)]
)
def test_warm_reuse(kind, buffers):
    expected = fit(kind, 0.2)
    allocations, hits, *_ = stats()
    fit(kind, -0.1, bad=True)
    assert fit(kind, 0.2) == expected
    a, h, entries, size = stats()
    if "METALSCI_DISABLE_FIT_POOL" in os.environ:
        assert (a - allocations, h - hits, entries, size) == (
            2 * buffers,
            0,
            0,
            0,
        )
    else:
        assert (a - allocations, h - hits) == (0, 2 * buffers)
        assert 0 < entries <= 64 and 0 < size <= 64 << 20


@pytest.mark.skipif(
    "METALSCI_DISABLE_FIT_POOL" in os.environ, reason="requires retention"
)
def test_cross_kernel_reuse():
    # Unique sample count. Weighted observations and weights supply both
    # same-shape buffers needed for multi-peak data and residuals.
    fit("weighted", 0.1, samples=137)
    a, h, *_ = stats()
    fit("multi", -0.2, samples=137)
    assert stats()[:2] == (a, h + 6)


def test_concurrent_fit_calls_match_serial_bits():
    cases = [
        (kind, i * 0.05 - 0.2, 83 + i % 2, i % 3 == 0)
        for i in range(8)
        for kind in ("multi", "plain", "weighted")
    ]
    expected = [fit(*args) for args in cases]
    with ThreadPoolExecutor(max_workers=8) as executor:
        actual = list(executor.map(lambda args: fit(*args), cases * 4))
    assert actual == expected * 4

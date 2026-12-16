"""Track B estimation gate (B5): batched Kalman filter, statistically verified.

2048 constant-velocity tracks x 200 steps, innovation solves on the GPU. The filter
is checked three ways: against a NumPy f64 Kalman filter (exactness), and by NEES
and NIS chi-square consistency tests -- which are only worth anything if they can
fail, so a filter with Q mistuned by 100x must fail them.

Run: .venv/bin/python -m pytest tests/python/test_kalman.py -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "examples", "control"))

from jaxmetal import bsolve

pytestmark = pytest.mark.skipif(not bsolve.available(),
                                reason="libmetal_capi built without the FFI handler")

import kalman  # noqa: E402

N_TRACKS, STEPS = 2048, 200
# The per-step 95% interval is exceeded ~5% of the time by chance, so the
# consistency test asks for a large majority of steps inside it, plus the final step.
MIN_FRACTION_INSIDE = 0.85


@pytest.fixture(scope="module")
def tuned():
    return kalman.run(N_TRACKS, STEPS, seed=0, q_filter_scale=1.0)


@pytest.fixture(scope="module")
def mistuned():
    return kalman.run(N_TRACKS, STEPS, seed=0, q_filter_scale=100.0)


def consistency(avg_per_step, dof):
    lo, hi = kalman.chi2_interval(dof * N_TRACKS, N_TRACKS)
    inside = (avg_per_step >= lo) & (avg_per_step <= hi)
    return bool(inside.mean() >= MIN_FRACTION_INSIDE and inside[-1]), inside.mean()


def nees_passes(r):
    anees = kalman.nees(r["xs"], r["xhat"], r["P"]).mean(axis=1)
    return consistency(anees, 4)


def nis_passes(r):
    return consistency(r["nis"].mean(axis=1), 2)


def test_kalman_matches_reference(tuned):
    r = tuned
    xr, Pr = kalman.kf_numpy(r["zs"], r["x0"], r["P0"], r["F"], r["Q"], r["H"], r["R"])
    rel = np.linalg.norm(r["xhat"] - xr, axis=-1) / np.linalg.norm(xr, axis=-1)
    assert rel.max() <= 1e-4, f"max rel {rel.max():.2e}"
    relP = np.linalg.norm(r["P"] - Pr, axis=(-2, -1)) / np.linalg.norm(Pr, axis=(-2, -1))
    assert relP.max() <= 1e-4, f"covariance max rel {relP.max():.2e}"


def test_kalman_nees(tuned):
    ok, frac = nees_passes(tuned)
    assert ok, f"NEES consistent at only {frac:.0%} of steps"


def test_kalman_nis(tuned):
    ok, frac = nis_passes(tuned)
    assert ok, f"NIS consistent at only {frac:.0%} of steps"


def test_kalman_mistuned_fails(mistuned):
    ok, frac = nees_passes(mistuned)
    assert not ok, f"NEES test has no power: mistuned filter passed ({frac:.0%})"
    ok, frac = nis_passes(mistuned)
    assert not ok, f"NIS test has no power: mistuned filter passed ({frac:.0%})"


def test_kalman_innovation_solves_on_gpu(monkeypatch):
    calls = []
    real = bsolve._ffi_solve

    def spy(A, b, *, spd, transpose):
        calls.append((spd, tuple(A.shape)))
        return real(A, b, spd=spd, transpose=transpose)

    monkeypatch.setattr(bsolve, "_ffi_solve", spy)
    kalman.run(64, 3, seed=1)
    assert calls and all(spd for spd, _ in calls)
    assert all(shape[-1] == 2 for _, shape in calls)

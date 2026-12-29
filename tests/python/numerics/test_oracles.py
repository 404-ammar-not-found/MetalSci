"""Tests for the shared numerical oracles (`metalsci.oracles`).

Every accuracy claim in the reduction and solve tests is judged against these oracles, so they get
tested first. They are CPU-only and pure Python/NumPy: the module is loaded straight
from its file so these tests need neither the Metal dylib nor a GPU.

Run: .venv/bin/python -m pytest tests/python/numerics/test_oracles.py -q
"""

from __future__ import annotations

import importlib.util
import math
import os
from fractions import Fraction

import numpy as np
import pytest

_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "python",
    "metalsci",
    "oracles.py",
)
_spec = importlib.util.spec_from_file_location(
    "metalsci_oracles_under_test", _PATH
)
oracles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracles)

F32_MAX = float(np.finfo(np.float32).max)


def bits(v) -> int:
    return int(np.asarray(v, dtype=np.float32).view(np.uint32))


# --------------------------------------------------------------------------- exact_sum


def test_exact_sum_cancellation():
    assert oracles.exact_sum([1e8, 1, -1e8]) == 1
    assert oracles.exact_sum(np.array([1e8, 1, -1e8], dtype=np.float32)) == 1


def test_exact_sum_returns_fraction_and_is_exact():
    x = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    s = oracles.exact_sum(x)
    assert isinstance(s, Fraction)
    assert s == Fraction(0.1) + Fraction(0.2) + Fraction(0.3)
    assert s != Fraction(3, 5)  # binary 0.1+0.2+0.3 is not decimal 0.6


def test_exact_sum_wide_exponent_range():
    tiny = float(np.finfo(np.float32).smallest_subnormal)
    x = np.array([F32_MAX, tiny, -F32_MAX], dtype=np.float32)
    assert oracles.exact_sum(x) == Fraction(tiny)
    x64 = np.array([1e308, 5e-324, -1e308])
    assert oracles.exact_sum(x64) == Fraction(5e-324)


def test_exact_sum_matches_fraction_sum_random():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = (
            rng.standard_normal(rng.integers(1, 200))
            * 2.0 ** rng.integers(-60, 60, size=1)
        ).astype(np.float32)
        assert oracles.exact_sum(x) == sum(
            (Fraction(float(v)) for v in x), Fraction(0)
        )


def test_exact_sum_empty_and_rejects_nonfinite():
    assert oracles.exact_sum([]) == 0
    with pytest.raises(ValueError):
        oracles.exact_sum([1.0, float("nan")])
    with pytest.raises(ValueError):
        oracles.exact_sum(np.array([np.inf], dtype=np.float32))


# --------------------------------------------------------------- correctly_rounded_f32


def _random_f32_arrays(count, seed):
    rng = np.random.default_rng(seed)
    for i in range(count):
        n = int(rng.integers(1, 2000))
        kind = i % 4
        if kind == 0:  # plain normals
            x = rng.standard_normal(n)
        elif kind == 1:  # wide exponent spread
            x = rng.standard_normal(n) * 2.0 ** rng.integers(-40, 40, size=n)
        elif kind == 2:  # heavy cancellation
            h = rng.standard_normal(n // 2 + 1) * 1e6
            x = np.concatenate([h, -h, rng.standard_normal(n) * 1e-3])
            rng.shuffle(x)
        else:  # mostly-positive, uniform
            x = rng.uniform(-0.1, 1.0, n)
        yield x.astype(np.float32)


def test_correctly_rounded_f32_agrees_with_fsum():
    for x in _random_f32_arrays(1000, seed=1):
        got = oracles.correctly_rounded_f32(x)
        assert isinstance(got, np.float32)
        want = np.float32(math.fsum(x.astype(np.float64)))
        assert bits(got) == bits(want), (x.size, got, want)


def test_correctly_rounded_f32_avoids_double_rounding():
    # exact = 1 + 2^-24 + 2^-60. fsum -> f64 drops 2^-60 to give the f32 tie 1 + 2^-24,
    # which then rounds-to-even down to 1.0. The correct f32 rounding is 1 + 2^-23.
    x = np.array([1.0 + 2.0**-24, 2.0**-60])
    assert np.float32(math.fsum(x)) == np.float32(
        1.0
    )  # the double-rounding trap is real
    assert oracles.correctly_rounded_f32(x) == np.float32(1.0 + 2.0**-23)


def test_correctly_rounded_f32_ties_to_even():
    assert oracles.correctly_rounded_f32([1.0, 2.0**-24]) == np.float32(1.0)
    assert oracles.correctly_rounded_f32(
        [1.0 + 2.0**-23, 2.0**-24]
    ) == np.float32(1.0 + 2.0**-22)


def test_correctly_rounded_f32_subnormal_and_overflow():
    sub = float(np.finfo(np.float32).smallest_subnormal)
    assert oracles.correctly_rounded_f32([sub, sub]) == np.float32(2 * sub)
    assert oracles.correctly_rounded_f32([sub / 2]) == np.float32(
        0.0
    )  # tie -> even 0
    assert oracles.correctly_rounded_f32([sub / 2, 1e-60]) == np.float32(
        sub
    )  # above tie
    # Overflow threshold for round-to-nearest is FLT_MAX + half an ulp = 2^128 - 2^103.
    assert oracles.correctly_rounded_f32([F32_MAX, F32_MAX]) == np.float32(
        np.inf
    )
    assert oracles.correctly_rounded_f32([-F32_MAX, -F32_MAX]) == np.float32(
        -np.inf
    )
    assert oracles.correctly_rounded_f32([2.0**128 - 2.0**103]) == np.float32(
        np.inf
    )
    assert oracles.correctly_rounded_f32(
        [2.0**128 - 2.0**103 - 2.0**80]
    ) == np.float32(F32_MAX)


def test_correctly_rounded_f32_specials_and_zero_sign():
    assert np.isnan(oracles.correctly_rounded_f32([1.0, np.nan]))
    assert oracles.correctly_rounded_f32([1.0, np.inf]) == np.float32(np.inf)
    assert oracles.correctly_rounded_f32([1.0, -np.inf]) == np.float32(-np.inf)
    assert np.isnan(oracles.correctly_rounded_f32([np.inf, -np.inf]))
    assert bits(oracles.correctly_rounded_f32([])) == bits(0.0)
    assert bits(oracles.correctly_rounded_f32([1.0, -1.0])) == bits(
        0.0
    )  # +0, not -0
    assert bits(oracles.correctly_rounded_f32([-0.0, -0.0])) == bits(-0.0)


# ---------------------------------------------------------------- conditioned matrices

CONDS = tuple(10.0**k for k in range(1, 11))


@pytest.mark.parametrize("cond", CONDS)
@pytest.mark.parametrize("n", [8, 64])
def test_spd_with_cond_hits_requested_condition(cond, n):
    A, true_cond = oracles.spd_with_cond(n, cond, seed=3)
    assert A.dtype == np.float64 and A.shape == (n, n)
    assert true_cond == pytest.approx(np.linalg.cond(A))
    assert cond / 2 <= true_cond <= 2 * cond
    assert np.array_equal(A, A.T)
    np.linalg.cholesky(A)  # positive definite: raises LinAlgError otherwise


@pytest.mark.parametrize("cond", CONDS)
@pytest.mark.parametrize("n", [8, 64])
def test_general_with_cond_hits_requested_condition(cond, n):
    A, true_cond = oracles.general_with_cond(n, cond, seed=4)
    assert A.dtype == np.float64 and A.shape == (n, n)
    assert true_cond == pytest.approx(np.linalg.cond(A))
    assert cond / 2 <= true_cond <= 2 * cond
    assert not np.allclose(A, A.T)


def test_conditioned_matrices_are_seeded():
    a1, _ = oracles.spd_with_cond(16, 1e3, seed=7)
    a2, _ = oracles.spd_with_cond(16, 1e3, seed=7)
    a3, _ = oracles.spd_with_cond(16, 1e3, seed=8)
    assert np.array_equal(a1, a2) and not np.array_equal(a1, a3)
    g1, _ = oracles.general_with_cond(16, 1e3, seed=7)
    g2, _ = oracles.general_with_cond(16, 1e3, seed=7)
    assert np.array_equal(g1, g2)


def test_conditioned_matrices_reject_bad_cond():
    with pytest.raises(ValueError):
        oracles.spd_with_cond(8, 0.5, seed=0)
    with pytest.raises(ValueError):
        oracles.general_with_cond(8, float("inf"), seed=0)


# --------------------------------------------------------------------- adversarial_sum


@pytest.mark.parametrize("n", [16, 1000, 100_000])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_adversarial_sum_defeats_naive_f32(n, seed):
    x = oracles.adversarial_sum(n, seed)
    assert x.dtype == np.float32 and x.shape == (n,)
    assert np.all(np.isfinite(x))
    exact = oracles.exact_sum(x)
    assert exact != 0
    l1 = oracles.exact_sum(np.abs(x).astype(np.float64))
    assert abs(exact) / l1 < 1e-6  # sum(x) ~ 0 relative to its magnitude
    naive = float(np.cumsum(x, dtype=np.float32)[-1])
    rel = abs(Fraction(naive) - exact) / abs(exact)
    assert rel > Fraction(1, 1000), float(rel)


def test_adversarial_sum_variants():
    n = 1000
    base = oracles.adversarial_sum(n, 5)
    assert np.array_equal(base, oracles.adversarial_sum(n, 5))  # seeded
    nan = oracles.adversarial_sum(n, 5, kind="nan")
    assert np.isnan(nan).sum() == 1 and np.isnan(
        oracles.correctly_rounded_f32(nan)
    )
    inf = oracles.adversarial_sum(n, 5, kind="inf")
    assert np.isposinf(inf).sum() == 1 and not np.isnan(inf).any()
    assert oracles.correctly_rounded_f32(inf) == np.float32(np.inf)
    ninf = oracles.adversarial_sum(n, 5, kind="-inf")
    assert oracles.correctly_rounded_f32(ninf) == np.float32(-np.inf)
    both = oracles.adversarial_sum(n, 5, kind="inf-inf")
    assert np.isposinf(both).sum() == 1 and np.isneginf(both).sum() == 1
    assert np.isnan(oracles.correctly_rounded_f32(both))
    with pytest.raises(ValueError):
        oracles.adversarial_sum(n, 5, kind="bogus")


def test_adversarial_sum_tiny_sizes():
    assert oracles.adversarial_sum(0, 0).shape == (0,)
    for n in (1, 2, 3):
        x = oracles.adversarial_sum(n, 0)
        assert x.shape == (n,) and np.all(np.isfinite(x))
    assert np.isnan(oracles.adversarial_sum(1, 0, kind="nan")).all()


# ------------------------------------------------------------------- fwd_err / bwd_err


def test_fwd_err():
    assert oracles.fwd_err([1.0, 2.0], [1.0, 2.0]) == 0.0
    assert oracles.fwd_err([1.0, 2.5], [1.0, 2.0]) == pytest.approx(0.25)
    assert oracles.fwd_err(
        np.ones((3, 2)), np.ones((3, 2)) * 2
    ) == pytest.approx(0.5)
    assert oracles.fwd_err([np.nan, 1.0], [1.0, 1.0]) == np.inf
    assert oracles.fwd_err([0.5, 0.0], [0.0, 0.0]) == pytest.approx(
        0.5
    )  # absolute if x_true=0


def test_bwd_err():
    A, _ = oracles.general_with_cond(32, 1e4, seed=9)
    b = np.random.default_rng(9).standard_normal(32)
    x = np.linalg.solve(A, b)
    assert oracles.bwd_err(A, x, b) < 1e-14
    xp = x + 1e-6 * np.abs(x).max()
    assert oracles.bwd_err(A, xp, b) > 1e-9
    # Hand-checked value: r = b - Ax = [1, 0], ||A||=1, ||x||=0, ||b||=1.
    assert oracles.bwd_err(np.eye(2), np.zeros(2), np.array([1.0, 0.0])) == 1.0
    B = np.stack([b, 2 * b], axis=1)
    X = np.linalg.solve(A, B)
    assert oracles.bwd_err(A, X, B) < 1e-14
    assert oracles.bwd_err(A, np.full(32, np.nan), b) == np.inf

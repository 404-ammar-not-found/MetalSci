"""R2: the pure-Python repro oracle (python/jaxmetal/repro_ref.py). CPU-only."""
import importlib.util
import math
import pathlib
import sys

import numpy as np
import pytest

_PKG = pathlib.Path(__file__).resolve().parents[2] / "python" / "jaxmetal"


def _load(name):
    # Load by path so this test never needs the dylib (jaxmetal/__init__ loads it).
    spec = importlib.util.spec_from_file_location(f"_jm_{name}", _PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ref = _load("repro_ref")
oracles = _load("oracles")


def _bits(v):
    return int(np.asarray(v, np.float32).view(np.uint32))


def test_permutation_invariant():
    x = oracles.adversarial_sum(20000, seed=1)
    want = _bits(ref.repro_sum(x))
    rng = np.random.default_rng(2)
    for _ in range(20):
        assert _bits(ref.repro_sum(rng.permutation(x))) == want


def test_merge_invariant():
    x = oracles.adversarial_sum(20000, seed=3)
    want = ref.accumulate(x)
    rng = np.random.default_rng(4)
    for _ in range(10):
        cuts = np.sort(rng.choice(np.arange(1, x.size), 20, replace=False))
        pool = [ref.accumulate(c) for c in np.split(x, cuts)]
        while len(pool) > 1:
            i, j = rng.choice(len(pool), 2, replace=False)
            pool[i] = ref.merge(pool[i], pool[j])
            pool.pop(j)
        assert pool[0] == want
        assert _bits(ref.to_f32(pool[0])) == _bits(ref.repro_sum(x))


@pytest.mark.parametrize("kind", ["random", "adversarial"])
def test_correctly_rounded(kind):
    rng = np.random.default_rng(5)
    for seed in range(20):
        if kind == "random":
            x = (rng.standard_normal(1000) * 2.0 ** rng.integers(-30, 30, 1000)).astype(np.float32)
        else:
            x = oracles.adversarial_sum(1000, seed=seed)
        got, want = ref.repro_sum(x), oracles.correctly_rounded_f32(x)
        assert _bits(got) == _bits(want)     # 0 ulp (plan: <= 2 ulp)


@pytest.mark.parametrize("kind", oracles.ADVERSARIAL_KINDS)
def test_specials_match_ieee(kind):
    x = oracles.adversarial_sum(101, seed=7, kind=kind)
    got, want = ref.repro_sum(x), oracles.correctly_rounded_f32(x)
    if np.isnan(want):
        assert np.isnan(got)
    else:
        assert _bits(got) == _bits(want)


def test_zero_and_subnormal_rules():
    assert _bits(ref.repro_sum(np.zeros(5, np.float32))) == 0
    assert _bits(ref.repro_sum(np.full(5, -0.0, np.float32))) == 0x80000000
    tiny = np.array([1], np.uint32).view(np.float32)
    assert _bits(ref.repro_sum(np.repeat(tiny, 1000))) == 1000
    big = np.float32(np.finfo(np.float32).max)
    assert np.isposinf(ref.repro_sum([big, big]))
    assert ref.repro_sum([big, big, -big]) == big


def test_dot_exact():
    rng = np.random.default_rng(8)
    from fractions import Fraction
    for _ in range(5):
        x = rng.standard_normal(500).astype(np.float32)
        y = rng.standard_normal(500).astype(np.float32)
        exact = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(x, y))
        got = ref.repro_dot(x, y)
        want = oracles._round_fraction_to_f32(exact)
        assert _bits(got) == _bits(want)


def test_df64_collapse():
    acc = ref.accumulate(np.array([1.0, 2.0 ** -30, 2.0 ** -50], np.float32))
    hi, lo = ref.to_df64(acc)
    assert hi == 1.0 and float(lo) == 2.0 ** -30 + 2.0 ** -50


def test_refuted_binned_k3_is_not_accurate():
    """Measured refutation: K=3, W=13 binning is reproducible but, on cancelling
    data, misses the exact sum by far more than 2 ulp; ours is correctly rounded."""
    x = oracles.adversarial_sum(4000, seed=9)
    exact = float(oracles.exact_sum(x))
    rng = np.random.default_rng(10)
    b = ref.binned_sum(x)
    assert ref.binned_sum(rng.permutation(x)) == b                # reproducible ...
    ulp = math.ulp(float(np.float32(exact))) * 2.0 ** 29          # f32 ulp at |exact|
    assert abs(b - exact) > 2 * ulp                               # ... but not accurate
    assert _bits(ref.repro_sum(x)) == _bits(oracles.correctly_rounded_f32(x))

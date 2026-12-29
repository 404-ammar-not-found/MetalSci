"""Metalsci.repro on the GPU vs the independent Python oracle (repro_ref)
and the exact oracles (oracles.py). Every check is bitwise unless stated."""

import time
from fractions import Fraction

import numpy as np
import pytest

metalsci = pytest.importorskip("metalsci")
from metalsci import oracles, repro, repro_ref  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _gpu():
    try:
        repro.sum(np.ones(1, np.float32))
    except RuntimeError as e:  # no Metal device (rc=3): skip, don't fail
        pytest.skip(str(e))


LAUNCHES = ((1, 32), (1, 1024), (7, 64), (64, 256), (1024, 256), (4096, 128))


def _bits(v):
    return int(np.asarray(v, np.float32).view(np.uint32))


def _same(a, b):
    a, b = np.float32(a), np.float32(b)
    return (np.isnan(a) and np.isnan(b)) or _bits(a) == _bits(b)


def _random_arrays(count, seed):
    rng = np.random.default_rng(seed)
    for i in range(count):
        n = int(rng.choice([1, 2, 31, 32, 33, 257, 1000, 4097, 65537]))
        k = i % 4
        if k == 0:
            x = rng.standard_normal(n)
        elif k == 1:
            x = rng.standard_normal(n) * 2.0 ** rng.integers(-60, 60, n)
        elif k == 2:
            x = oracles.adversarial_sum(n, seed=seed + i)
        else:
            x = rng.uniform(-1, 1, n) * 1e-38  # subnormal-heavy
        yield np.asarray(x, np.float32)


def test_sum_matches_oracles_on_200_arrays():
    worst_ulp = 0
    for x in _random_arrays(200, seed=0):
        got = repro.sum(x)
        assert _same(got, repro_ref.repro_sum(x))  # independent impl, bitwise
        want = oracles.correctly_rounded_f32(x)
        d = abs(_bits(got) - _bits(want))  # same sign -> ulp distance
        worst_ulp = max(worst_ulp, d)
        assert d <= 2  # plan bound (we get 0)
    assert worst_ulp == 0


def test_cpu_equals_gpu_and_launch_invariant():
    for x in list(_random_arrays(12, seed=1)) + [
        oracles.adversarial_sum(1 << 20, seed=3)
    ]:
        cpu = repro.sum(x, device="cpu")
        for g, t in LAUNCHES:
            assert _same(repro.sum(x, groups=g, tg=t), cpu)


def test_permutation_invariant_and_naive_is_not():
    x = oracles.adversarial_sum(1 << 16, seed=4)
    rng = np.random.default_rng(5)
    ours, naive = set(), set()
    for _ in range(20):
        p = rng.permutation(x)
        ours.add(_bits(repro.sum(p)))
        naive.add(_bits(np.cumsum(p, dtype=np.float32)[-1]))
    assert len(ours) == 1
    assert len(naive) > 1


@pytest.mark.parametrize("kind", oracles.ADVERSARIAL_KINDS)
def test_specials(kind):
    x = oracles.adversarial_sum(1001, seed=6, kind=kind)
    assert _same(repro.sum(x), oracles.correctly_rounded_f32(x))


def test_dot_exact_and_invariant():
    rng = np.random.default_rng(7)
    for n in (1, 100, 3001):
        x = (rng.standard_normal(n) * 2.0 ** rng.integers(-20, 20, n)).astype(
            np.float32
        )
        y = rng.standard_normal(n).astype(np.float32)
        exact = sum(
            (Fraction(float(a)) * Fraction(float(b)) for a, b in zip(x, y)),
            Fraction(0),
        )
        want = oracles._round_fraction_to_f32(exact)
        assert _same(repro.dot(x, y), want)
        assert _same(repro_ref.repro_dot(x, y), want)
        perm = rng.permutation(n)
        for g, t in LAUNCHES[:3]:
            assert _same(repro.dot(x[perm], y[perm], groups=g, tg=t), want)


def test_dot_cancellation():
    rng = np.random.default_rng(8)
    a = (rng.uniform(1, 2, 4000) * 2.0 ** rng.uniform(7, 11, 4000)).astype(
        np.float32
    )
    b = (rng.uniform(1, 2, 4000) * 2.0 ** rng.uniform(-3, 1, 4000)).astype(
        np.float32
    )
    x, y = np.concatenate([a, a]), np.concatenate([b, -b])
    p = rng.permutation(x.size)
    x, y = x[p], y[p]
    naive = np.float32(0)
    for u, v in zip(x, y):
        naive = np.float32(naive + np.float32(u * v))
    assert abs(naive) > 1e-3
    assert _bits(repro.dot(x, y)) == 0


def test_gemv_and_axis0():
    rng = np.random.default_rng(9)
    A = oracles.adversarial_sum(57 * 301, seed=10).reshape(57, 301)
    x = rng.standard_normal(301).astype(np.float32)
    y = repro.gemv(A, x)
    for i in range(57):
        assert _same(y[i], repro_ref.repro_dot(A[i], x))
    assert np.array_equal(
        y.view(np.uint32), repro.gemv(A, x, device="cpu").view(np.uint32)
    )
    # batch split + column permutation
    p = rng.permutation(301)
    y2 = np.concatenate(
        [
            repro.gemv(A[:20][:, p], x[p], groups=3, tg=64),
            repro.gemv(A[20:][:, p], x[p], groups=9, tg=512),
        ]
    )
    assert np.array_equal(y.view(np.uint32), y2.view(np.uint32))
    s = repro.sum_axis0(A)
    for j in range(301):
        assert _same(s[j], repro_ref.repro_sum(A[:, j]))


def _exact_residual(A, x, b):
    """Fraction residual of the df64-represented inputs (hi = f32(v), lo = f32(v-hi))."""

    def df(v):
        h = np.float32(v)
        lo = np.float32(v - np.float64(h)) if np.isfinite(h) else np.float32(0)
        return Fraction(float(h)) + Fraction(float(lo))

    n = A.shape[0]
    Ad = [[df(A[i, j]) for j in range(n)] for i in range(n)]
    xd = [df(v) for v in x]
    return [
        df(b[i]) - sum((Ad[i][j] * xd[j] for j in range(n)), Fraction(0))
        for i in range(n)
    ]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_residual_accuracy_vs_fraction(seed):
    n = 64
    A, _ = oracles.spd_with_cond(n, 1e4, seed=seed)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    b = A @ x + 1e-12 * rng.standard_normal(n)  # ||r|| << ||b||: cancellation
    r = repro.residual(A, x, b)
    exact = _exact_residual(A, x, b)
    rel = max(
        abs(Fraction(float(r[i])) - exact[i]) / abs(exact[i]) for i in range(n)
    )
    assert float(np.max(np.abs(r))) < 1e-9 * float(np.max(np.abs(b)))
    assert rel <= Fraction(1, 2**44), float(rel)
    plain = (
        b.astype(np.float32) - A.astype(np.float32) @ x.astype(np.float32)
    ).astype(np.float64)
    rel_plain = max(
        abs(Fraction(float(plain[i])) - exact[i]) / abs(exact[i])
        for i in range(n)
    )
    assert rel_plain > 1e-3  # f32 residual is useless here


def test_residual_bitwise_invariant():
    n = 77
    A, _ = oracles.spd_with_cond(n, 1e3, seed=5)
    rng = np.random.default_rng(6)
    x, b = rng.standard_normal(n), rng.standard_normal(n)
    ref = repro.residual(A, x, b)
    assert np.array_equal(
        ref.view(np.uint64),
        repro.residual(A, x, b, device="cpu").view(np.uint64),
    )
    for g, t in LAUNCHES:
        p = rng.permutation(n)
        r = repro.residual(A[:, p], x[p], b, groups=g, tg=t)
        assert np.array_equal(r.view(np.uint64), ref.view(np.uint64))


def test_residual_rejects_out_of_range():
    with pytest.raises(ValueError):
        repro.residual(np.eye(2) * 2.0**200, np.ones(2), np.ones(2))


def test_input_validation():
    with pytest.raises(TypeError):
        repro.sum(np.array([0.1], np.float64))  # would be silently rounded
    assert repro.sum(np.array([0.5, 1.0])) == 1.5  # exact doubles are fine
    with pytest.raises(ValueError):
        repro.sum(np.ones(3, np.float32), tg=2048)
    with pytest.raises(ValueError):
        repro.sum(np.ones(3, np.float32), device="tpu")
    with pytest.raises(ValueError):
        repro.dot(np.ones(3, np.float32), np.ones(4, np.float32))
    assert _bits(repro.sum(np.zeros(0, np.float32))) == 0


@pytest.mark.perf
def test_perf_repro_at_most_4x_tree_at_2_24():
    from metalsci import _capi

    n = 1 << 24
    x = np.random.default_rng(0).standard_normal(n).astype(np.float32)
    buf = _capi.DeviceBuffer.from_numpy(x)

    def best(fn, reps=15):
        fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return min(ts)

    t_tree = best(lambda: _capi.reduce_sum_resident(buf, n, compensated=False))
    t_repro = best(lambda: repro.sum_resident(buf, n))
    print(
        f"\n2^24: tree {t_tree * 1e3:.3f} ms, repro {t_repro * 1e3:.3f} ms, ratio {t_repro / t_tree:.2f}x"
    )
    assert t_repro <= 4 * t_tree

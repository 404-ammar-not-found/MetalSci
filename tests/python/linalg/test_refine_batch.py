"""Refined batched tiny solves on the GPU (metalsci._refine_batch.batched_solve).

Reference: a double-double iterative refinement of LAPACK's f64 solve (exact products
by Dekker splitting), itself checked against exact rational Gaussian elimination
(fractions.Fraction) on a subset. Errors are relative inf-norm forward errors.
"""

import time
from fractions import Fraction

import numpy as np
import pytest

metalsci = pytest.importorskip("metalsci")
from metalsci import _capi  # noqa: E402
from metalsci._refine_batch import CONVERGED_CORR, batched_solve  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _gpu():
    try:
        batched_solve(np.eye(2)[None], np.ones((1, 2)))
    except RuntimeError as e:  # no Metal device (rc=3): skip, don't fail
        pytest.skip(str(e))


# ---------------------------------------------------------------- data and oracles


def general_batch(count, n, cmax, seed):
    """Batched U diag(s) V^T (Haar U, V as in oracles.general_with_cond), with
    log10(cond) uniform in [0, log10(cmax)] and a random power-of-two scale."""
    rng = np.random.default_rng(seed)

    def haar():
        q, r = np.linalg.qr(rng.standard_normal((count, n, n)))
        return q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None, :]

    U, V = haar(), haar()
    cond = 10.0 ** rng.uniform(0.0, np.log10(cmax), count)
    s = cond[:, None] ** -np.linspace(0.0, 1.0, n)[None, :]
    A = (U * s[:, None, :]) @ np.swapaxes(V, -1, -2)
    A *= 2.0 ** rng.integers(-4, 5, (count, 1, 1))
    b = rng.standard_normal((count, n))
    return A, b


_SPLIT = 134217729.0  # 2^27 + 1


def _split(x):
    t = _SPLIT * x
    hi = t - (t - x)
    return hi, x - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def dd_reference(A, b, steps=4):
    """Solution as an unevaluated double-double xh + xl (accurate to ~cond * 2^-100)."""
    xh = np.linalg.solve(A, b[..., None])[..., 0]
    xl = np.zeros_like(xh)
    for _ in range(steps):
        sh, sl = b.copy(), np.zeros_like(b)
        for j in range(A.shape[-1]):
            p, e = _two_prod(-A[..., :, j], xh[..., None, j])
            sh, t = _two_sum(sh, p)
            sl = sl + t + e - A[..., :, j] * xl[..., None, j]
        d = np.linalg.solve(A, (sh + sl)[..., None])[..., 0]
        xh, t = _two_sum(xh, d)
        xh, xl = _two_sum(xh, xl + t)
    return xh, xl


def fwd(x, xh, xl):
    return np.max(np.abs((x - xh) - xl), axis=-1) / np.max(np.abs(xh), axis=-1)


def fraction_solve(A, b):
    """Exact solution of the f64 system, by rational Gaussian elimination."""
    n = len(b)
    M = [
        [Fraction(float(v)) for v in row] + [Fraction(float(bi))]
        for row, bi in zip(A, b)
    ]
    for k in range(n):
        p = next(i for i in range(k, n) if M[i][k] != 0)
        M[k], M[p] = M[p], M[k]
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            M[i] = [a - f * c for a, c in zip(M[i], M[k])]
    x = [Fraction(0)] * n
    for i in reversed(range(n)):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][
            i
        ]
    return x


def _rel_err_exact(x, xe):
    num = max(abs(Fraction(float(a)) - e) for a, e in zip(x, xe))
    return float(num / max(abs(e) for e in xe))


@pytest.fixture(scope="module")
def s6_data():
    """Test set: 100,002 systems, n in 2..8, cond <= 1e4."""
    per_n = 14286
    out = []
    for n in range(2, 9):
        A, b = general_batch(per_n, n, 1e4, seed=600 + n)
        xh, xl = dd_reference(A, b)
        out.append((n, A, b, xh, xl))
    return out


# ------------------------------------------------------------------------- tests


def test_reference_matches_exact_rationals():
    """The double-double reference, and our GPU answer, against exact arithmetic."""
    worst_ref = worst_ours = 0.0
    for n in range(2, 9):
        A, b = general_batch(5, n, 1e4, seed=n)
        xh, xl = dd_reference(A, b)
        x = batched_solve(A, b)
        for i in range(len(b)):
            xe = fraction_solve(A[i], b[i])
            ref = [
                Fraction(float(h)) + Fraction(float(lo))
                for h, lo in zip(xh[i], xl[i])
            ]
            num = max(abs(r - e) for r, e in zip(ref, xe))
            worst_ref = max(worst_ref, float(num / max(abs(e) for e in xe)))
            worst_ours = max(worst_ours, _rel_err_exact(x[i], xe))
    assert worst_ref <= 1e-25
    assert worst_ours <= 2.0**-50


def test_s6_acceptance_against_lapack(s6_data):
    """Median within 10x of np.linalg.solve f64, p99.9 within 100x."""
    ours, lapack, conds = [], [], []
    for n, A, b, xh, xl in s6_data:
        x, info = batched_solve(A, b, return_info=True)
        assert (info["pivmin"] > 0).all()
        ours.append(fwd(x, xh, xl))
        lapack.append(fwd(np.linalg.solve(A, b[..., None])[..., 0], xh, xl))
        conds.append(np.linalg.cond(A))
        assert info["converged"].mean() >= 0.999, n
    ours, lapack, conds = map(np.concatenate, (ours, lapack, conds))
    assert ours.size >= 100_000
    assert conds.max() <= 1e4 * 1.001
    med_o, med_l = np.median(ours), np.median(lapack)
    p_o, p_l = np.quantile(ours, 0.999), np.quantile(lapack, 0.999)
    print(
        f"\nmedian ours {med_o:.3e} lapack {med_l:.3e} | p99.9 ours {p_o:.3e} lapack {p_l:.3e}"
        f" | max ours {ours.max():.3e}"
    )
    assert med_o <= 10 * med_l
    assert p_o <= 100 * p_l


def test_plain_f32_is_much_worse(s6_data):
    """Companion: the f32 GPU batched solve on the same data is >= 1e5x worse."""
    ours, f32 = [], []
    for n, A, b, xh, xl in s6_data:
        ours.append(fwd(batched_solve(A, b), xh, xl))
        xf = _capi.batched_solve(
            A.astype(np.float32), b.astype(np.float32), device="gpu"
        )
        f32.append(fwd(xf.astype(np.float64), xh, xl))
    m_o, m_f = np.median(np.concatenate(ours)), np.median(np.concatenate(f32))
    print(
        f"\nmedian f32 GPU {m_f:.3e} vs refined {m_o:.3e} ratio {m_f / m_o:.2e}"
    )
    assert m_f >= 1e5 * m_o


def test_two_limbs_miss_the_target(s6_data):
    """Why three limbs: a df64 (two-limb) copy of A floors the error at ~cond * 2^-48."""
    two, three, lapack = [], [], []
    for n, A, b, xh, xl in s6_data[::3]:
        two.append(fwd(batched_solve(A, b, limbs=2), xh, xl))
        three.append(fwd(batched_solve(A, b), xh, xl))
        lapack.append(fwd(np.linalg.solve(A, b[..., None])[..., 0], xh, xl))
    m2, m3, ml = (np.median(np.concatenate(v)) for v in (two, three, lapack))
    print(
        f"\nmedian two limbs {m2:.3e}, three limbs {m3:.3e}, lapack {ml:.3e}"
    )
    assert m2 >= 10 * m3
    assert m2 > ml  # two limbs are worse than LAPACK; three are better


def test_converged_flag_is_never_wrong():
    """Past f32 LU's reach, either report non-convergence or be accurate."""
    for cond in (1e9, 1e12):
        A, b = general_batch(4000, 6, cond, seed=int(np.log10(cond)))
        xh, xl = dd_reference(A, b)
        x, info = batched_solve(A, b, return_info=True)
        e = fwd(x, xh, xl)
        conv = info["converged"]
        assert not np.isnan(info["corr"]).any()
        assert (~conv).sum() > 0
        assert (e[conv] <= 64 * CONVERGED_CORR).all(), (cond, e[conv].max())


def test_singular_flagged_without_leak():
    n = 5
    A, b = general_batch(200, n, 1e3, seed=77)
    Am, bm = A.copy(), b.copy()
    bad = [0, 41, 100, 199]
    Am[0, 1] = Am[0, 0]  # duplicate row
    Am[41] = 0.0  # zero matrix
    Am[100, 2, 3] = np.nan
    bm[199, 4] = np.inf
    x, info = batched_solve(A, b, return_info=True)
    xm, im = batched_solve(Am, bm, return_info=True)
    good = np.setdiff1d(np.arange(200), bad)
    assert (im["pivmin"][bad] == 0).all()
    assert not im["converged"][bad].any()
    assert np.isfinite(xm[good]).all()
    assert np.array_equal(xm[good].view(np.uint64), x[good].view(np.uint64))
    assert np.array_equal(im["pivmin"][good], info["pivmin"][good])


def test_bitwise_independent_of_batch():
    A, b = general_batch(20000, 7, 1e4, seed=5)
    x = batched_solve(A, b)
    for i in (0, 12345, 19999):
        xi = batched_solve(A[i : i + 1], b[i : i + 1])
        assert (
            xi.view(np.uint64).tolist()
            == x[i : i + 1].view(np.uint64).tolist()
        )
    assert np.array_equal(
        batched_solve(A, b).view(np.uint64), x.view(np.uint64)
    )


def test_exponent_range_outside_f32():
    A, b = general_batch(500, 4, 1e3, seed=9)
    x = batched_solve(A, b)
    for ea, eb in ((200, 0), (-200, 0), (150, -300), (-150, 300)):
        xs = batched_solve(np.ldexp(A, ea), np.ldexp(b, eb))
        assert np.isfinite(xs).all()
        assert np.array_equal(xs, np.ldexp(x, eb - ea))


def test_subnormal_f64_inputs():
    """max|A| subnormal: 2^-e would overflow binary64, so scaling must use ldexp.

    A subnormal system scaled up by 2^1074 is the same system exactly (every
    subnormal is an integer multiple of 2^-1074), so the answers must match bitwise.
    """
    A, b = general_batch(64, 3, 1e2, seed=21)
    A = A / np.abs(A).max(axis=(1, 2), keepdims=True)
    for e in (-1030, -1060, -1073):
        As, bs = np.ldexp(A, e), np.ldexp(b, e)
        xs, info = batched_solve(As, bs, return_info=True)
        xu = batched_solve(np.ldexp(As, 1074), np.ldexp(bs, 1074))
        assert np.array_equal(xs.view(np.uint64), xu.view(np.uint64))
        # At 2^-1073 most entries round to 0 or one ulp, so many systems are exactly
        # singular IN f64; those must be flagged, never returned as converged.
        bad = ~np.isfinite(xs).all(axis=1)
        assert (
            not info["converged"][bad].any()
            and (info["pivmin"][bad] == 0).all()
        )
        if e > -1070:
            assert not bad.any() and info["converged"].all()


def test_shapes_and_errors():
    A, b = general_batch(24, 3, 10.0, seed=1)
    x = batched_solve(A, b)
    assert x.shape == (24, 3) and x.dtype == np.float64
    x4 = batched_solve(A.reshape(2, 3, 4, 3, 3), b.reshape(2, 3, 4, 3))
    assert np.array_equal(x4.reshape(24, 3), x)
    assert np.array_equal(batched_solve(A[0], b[0]), x[0])  # unbatched
    x32 = batched_solve(A.astype(np.float32), b.astype(np.float32))
    assert x32.dtype == np.float64
    assert batched_solve(np.zeros((0, 3, 3)), np.zeros((0, 3))).shape == (0, 3)
    with pytest.raises(ValueError):
        batched_solve(np.eye(9)[None], np.ones((1, 9)))
    with pytest.raises(ValueError):
        batched_solve(np.ones((1, 1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError):
        batched_solve(A, b[:, :2])
    with pytest.raises(ValueError):
        batched_solve(A, b, limbs=4)
    with pytest.raises(ValueError):
        batched_solve(A, b, iters=-1)


def test_iters_zero_is_plain_f32_lu():
    A, b = general_batch(1000, 6, 1e3, seed=3)
    x, info = batched_solve(A, b, iters=0, return_info=True)
    assert np.isinf(info["corr"]).all() and not info["converged"].any()
    xh, xl = dd_reference(A, b)
    assert np.median(fwd(x, xh, xl)) > 1e-9


@pytest.mark.perf
def test_timing_table():
    """End-to-end (host f64 in, f64 out) per call; prints the table in REFINED_BATCH.md."""

    def best(f, reps=5):
        f()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    rows = []
    for n in (3, 6, 8):
        for B in (1_000, 100_000):
            A, b = general_batch(B, n, 1e4, seed=n)
            A32, b32 = A.astype(np.float32), b.astype(np.float32)
            t_ours = best(lambda: batched_solve(A, b))
            t_lapack = best(lambda: np.linalg.solve(A, b[..., None]))
            t_f32 = best(lambda: _capi.batched_solve(A32, b32, device="gpu"))
            rows.append((n, B, t_ours, t_lapack, t_f32))
    print("\n  n       B   refined ms   numpy f64 ms   f32 GPU ms")
    for n, B, a, lapack, f in rows:
        print(
            f"{n:3d} {B:7d} {a * 1e3:12.2f} {lapack * 1e3:14.2f} {f * 1e3:12.2f}"
        )
    # At large batch the refined GPU solve beats LAPACK f64 (measured 15-31x; the
    # bound leaves room for run-to-run noise of up to 2x).
    for n, B, a, lapack, f in rows:
        if B == 100_000:
            assert 3 * a <= lapack, (n, a, lapack)

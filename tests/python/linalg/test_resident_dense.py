import numpy as np
import pytest

import metalsci as ms
from metalsci.testing import assert_close, assert_same_bits


@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("trans", [True, False])
def test_triangular(upper, trans):
    rng = np.random.default_rng(8)
    a = rng.standard_normal((13, 13)).astype("f") + np.eye(13, dtype="f") * 8
    triangle = np.triu(a) if upper else np.tril(a)
    b = rng.standard_normal((13, 4)).astype("f")
    expected = np.linalg.solve(
        (triangle.T if trans else triangle).astype(float), b
    )
    got = ms.linalg.solve_triangular(
        ms.tensor(a), ms.tensor(b), upper=upper, transpose=trans
    )
    assert_close(got, expected, rtol=1e-5, atol=1e-7)


def test_refined_resident(monkeypatch):
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(24, 24)))
    a = ((q * np.geomspace(1, 10000, 24)) @ q.T).astype("f")
    b = rng.standard_normal(24).astype("f")
    expected = np.linalg.solve(a.astype(float), b)
    A, B = ms.tensor(a), ms.tensor(b)
    with monkeypatch.context() as patch:
        for name in ("metal_buffer_upload", "metal_buffer_download"):
            patch.setattr(
                ms._capi.lib,
                name,
                lambda *_: pytest.fail("unexpected transfer"),
            )
        raw = ms.linalg.solve_spd(A, B, steps=0)
        result = ms.linalg.solve_spd(A, B)
        r = ms.linalg.residual(A, result, B)
    assert ms.testing.relative_error(raw, expected) > 1e-6
    assert ms.testing.relative_error(result, expected) < 1e-7
    assert_close(
        r, b - a.astype(float) @ result.numpy(), rtol=1e-6, atol=1e-11
    )
    with pytest.raises(ms.errors.ShapeError):
        ms.linalg.residual(A, result, B, out=B)
    with pytest.raises(np.linalg.LinAlgError):
        ms.linalg.solve_spd(-A, B)


def test_norm_range_and_residual_cancellation():
    for scale in (1e25, 1e-25):
        x = ms.tensor([3 * scale, 4 * scale])
        assert_close(ms.linalg.norm(x), [5 * scale], rtol=2e-7, atol=0)
    a = ms.tensor([[1e8, 1, -1e8], [0, 1, 0], [0, 0, 1]])
    assert_same_bits(
        ms.linalg.residual(a, ms.ones(3), ms.zeros(3)), -np.ones(3, "f")
    )


def test_statistics_and_grid_operations():
    a = np.random.default_rng(3).normal(size=(21, 5)).astype("f")
    x = ms.tensor(a)
    assert_close(
        ms.variance(x, 0, ddof=1),
        np.var(a.astype(float), 0, ddof=1),
        rtol=2e-7,
        atol=0,
    )
    assert_close(
        ms.covariance(x), np.cov(a, rowvar=False), rtol=1e-5, atol=1e-7
    )
    assert_close(
        ms.trapezoid(x, axis=0, dx=0.25),
        (a[1:] + a[:-1]).sum(0, dtype=float) * 0.125,
        rtol=2e-7,
        atol=1e-7,
    )
    q = np.array([-1, 0, 0.1, 0.5, 1, 3.5, 5, np.nan], "f")
    assert_close(
        ms.interp(ms.tensor(q), ms.tensor(a[0])),
        np.interp(q, np.arange(5), a[0]),
        rtol=1e-6,
        atol=1e-7,
        equal_nan=True,
    )
    with pytest.raises(ms.errors.ShapeError):
        ms.variance(x, 0, ddof=21)

"""Origin-independent termination and the linear limit of soft L1."""

import numpy as np
import pytest

from metalsci.optimize import curve_fit
from metalsci.optimize._advanced import _soft_l1


Z = np.linspace(-4, 4, 129)
SKEW = np.exp(-Z * Z / 2) * (1 + 0.3 * Z)


@pytest.mark.parametrize("backend", ["cpu32", "cpu64", "metal", "mlx", "auto"])
def test_translated_gaussian(backend):
    def fit(origin, y):
        initial = [1, origin, 1, 0]
        if backend == "mlx":
            mx = pytest.importorskip("mlx.core")
            from metalsci import mlx

            r = mlx.curve_fit(
                "gaussian",
                mx.array(Z + origin),
                mx.array(y),
                mx.array(initial),
            )
        else:
            cpu = backend.startswith("cpu")
            r = curve_fit(
                "gaussian",
                Z + origin,
                y,
                initial,
                backend="cpu" if cpu else backend,
                precision="f" + backend[-2:] if cpu else None,
            )
            assert r.backend == ("metal" if backend == "metal" else "cpu")
        return tuple(
            np.asarray(a) for a in (r.params, r.rss, r.status, r.iterations)
        )

    # The grid is exact. The skewed peak's optimum misses the nearest f32
    # center by ~3.3e-5, more than the width-relative termination threshold.
    p, rss, status, count = fit(16384, SKEW)
    assert count > 0 and rss < 0.001456
    assert status == (0 if backend == "cpu64" else 4)
    np.testing.assert_allclose(
        float(p[1]) - 16384, 0.28714246, atol=4e-5, rtol=0
    )
    np.testing.assert_allclose(
        rss,
        np.sum(
            (
                p[0] * np.exp(-0.5 * ((Z + 16384 - p[1]) / p[2]) ** 2)
                + p[3]
                - SKEW
            )
            ** 2
        ),
        rtol=1e-5,
    )

    # Same spacing at the center in either dtype. An exactly representable
    # target must still converge; a sub-ULP correction is not success.
    origin = 2**43 if backend == "cpu64" else 16384
    y = np.exp(-0.5 * (Z[None, :] - np.array([[0.25], [0.0003]])) ** 2)
    p, rss, status, _ = fit(origin, y)
    np.testing.assert_array_equal(status, [0, 4])
    assert rss[0] < 1e-10
    np.testing.assert_allclose(
        p[:, 1].astype(float) - origin, [0.25, 0], atol=1e-7, rtol=0
    )


@pytest.mark.parametrize("scale", [1e8, 1e200])
def test_scipy_soft_l1_linear_limit(scale):
    r = curve_fit(
        "gaussian", Z, SKEW, [1, 0, 1, 0], loss="soft_l1", f_scale=scale
    )
    assert r.backend == "scipy" and r.converged and r.rss < 0.001456
    np.testing.assert_allclose(r.params[1], 0.28714246, atol=1e-8, rtol=0)
    np.testing.assert_allclose(r.objective, r.rss, rtol=1e-13)


def test_soft_l1_derivatives_in_squared_residual_units():
    z = np.array([0.0, 1e-20, 0.0625, 1.0, 1e8])
    scale = 0.25
    root = np.sqrt(1 + z / scale**2)
    np.testing.assert_allclose(
        _soft_l1(z, scale),
        [2 * z / (1 + root), 1 / root, -0.5 / scale**2 / root**3],
        rtol=1e-14,
    )

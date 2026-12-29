"""Exercise the optional MLX APIs together, including the lazy import path."""

import numpy as np
import pytest


def test_resident_spectral_pipeline(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from metalsci import mlx, signal

    x = mx.linspace(-5, 5, 161)
    centers = mx.array([[-1.2, 1.2], [-1.1, 1.3]])
    y = mx.exp(-0.5 * ((x - centers[..., None]) / 0.55) ** 2).sum(axis=1)
    y = y + 0.2 + 0.01 * x
    plan = signal.SpectralPlan(x, 5, 2, degree=1, device="metal")

    def no_readback(*args, **kwargs):
        pytest.fail("intermediate MLX array was read on the host")

    with monkeypatch.context() as patch:
        for name in ("__array__", "item", "tolist", "__bool__"):
            patch.setattr(mx.array, name, no_readback)
        corrected, peaks = plan(y, height=0.3)
        fit = mlx.fit_peaks(x, corrected, 2, background="linear")
        mx.eval(peaks, fit.status, fit.centers)
    np.testing.assert_array_equal(np.asarray(peaks).sum(axis=-1), [2, 2])
    np.testing.assert_array_equal(np.asarray(fit.status), [0, 0])
    np.testing.assert_allclose(
        np.asarray(fit.centers), np.asarray(centers), atol=1e-3
    )

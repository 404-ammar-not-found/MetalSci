import numpy as np
import pytest

from metalsci.optimize import fit_peaks


def _signal(x, peaks, model):
    y = np.zeros_like(x)
    for a, c, w, *gamma in peaks:
        z = (x - c) / w
        if model == "gaussian":
            y += a * np.exp(-0.5 * z * z)
        elif model == "lorentzian":
            y += a / (1 + z * z)
        else:
            from scipy.special import voigt_profile

            y += a * voigt_profile(x - c, w, gamma[0])
    return y


@pytest.mark.parametrize("model", ["gaussian", "lorentzian", "voigt"])
@pytest.mark.parametrize("automatic", [False, True])
def test_overlap_scipy(model, automatic):
    # Independent f64 finite-difference joint optimization, not projection.
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    x = np.linspace(-5, 5, 201)
    if model == "voigt":
        truth = np.array([[2.0, -0.7, 0.45, 0.25], [1.5, 0.7, 0.45, 0.25]])
    else:
        truth = np.array([[2.0, -0.7, 0.6], [1.5, 0.7, 0.6]])
    start = truth * 0.9
    y = _signal(x, truth, model) + 0.3 + 0.05 * x
    y = y + np.random.default_rng(0).normal(0, 0.001, (2, 3, x.size))
    r = fit_peaks(
        x,
        y,
        2,
        model=model,
        background="linear",
        backend="metal",
        initial=None if automatic else start[::-1],
    )
    assert r.backend == "metal" and r.converged.all(), r.status
    assert r.status.shape == r.iterations.shape == r.rss.shape == (2, 3)
    assert r.residuals.shape == y.shape
    assert r.widths.shape == ((2, 3, 2, 2) if model == "voigt" else (2, 3, 2))
    for i in np.ndindex(2, 3):

        def residual(p):
            return (
                y[i]
                - _signal(x, p[:-2].reshape(truth.shape), model)
                - p[-2]
                - p[-1] * x
            )

        ref = least_squares(residual, np.r_[start.ravel(), 0.0, 0.0])
        assert ref.success
        peaks = np.column_stack((r.amplitudes[i], r.centers[i], r.widths[i]))
        actual = np.r_[peaks.ravel(), r.background[i]]
        np.testing.assert_allclose(actual, ref.x, atol=5e-5, rtol=0)
        np.testing.assert_allclose(r.residuals[i], residual(actual), atol=2e-6)
        np.testing.assert_allclose(r.rss[i], 2 * ref.cost, rtol=2e-4)


def test_projection_and_large_coordinate_offset():
    x = 1e9 + np.linspace(-5, 5, 129)
    y = 2 - 0.75 * np.exp(-0.5 * ((x - 1e9) / 0.4) ** 2)
    r = fit_peaks(x, y, initial=[[1e10, 1e9, 0.4]], backend="metal")
    assert r.status.shape == () and r.status == 0 and r.iterations == 0
    np.testing.assert_allclose(r.amplitudes, [-0.75], atol=1e-6)
    np.testing.assert_allclose(r.background, [2], atol=1e-6)
    assert r.rss < 1e-10


def test_unresolved_shoulder_and_three_components():
    x = np.linspace(-5, 5, 211)
    for centers in ([-0.5, 0.5], [-2.0, 0.0, 2.0]):
        peaks = [(1, c, 0.6) for c in centers]
        r = fit_peaks(x, _signal(x, peaks, "gaussian"), len(peaks))
        assert r.converged
        np.testing.assert_allclose(r.centers, centers, atol=3e-5)


def test_maximum_voigt_system():
    pytest.importorskip("scipy.special")
    x = np.linspace(-5, 5, 201)
    peaks = [[1.0, c, 0.45, 0.25] for c in (-2.0, 0.0, 2.0)]
    r = fit_peaks(
        x,
        _signal(x, peaks, "voigt"),
        3,
        model="voigt",
        background="linear",
        backend="metal",
    )
    assert r.converged
    np.testing.assert_allclose(
        np.column_stack((r.amplitudes, r.centers, r.widths)), peaks, atol=3e-5
    )


def test_row_failures_and_proposal_limit():
    x = np.linspace(-4, 4, 121)
    y = np.exp(-x * x) + np.exp(-((x - 1.5) ** 2))
    rows = np.stack([y, y, y, y, y, np.ones_like(y), x])
    rows[1, 40] = np.nan
    starts = np.tile([[1.0, 0.0, 0.7], [1.0, 1.5, 0.7]], (7, 1, 1))
    starts[2, 0, 2] = -1
    starts[3, 1] = starts[3, 0]
    starts[4, 1, 1] = 0.001
    r = fit_peaks(
        x, rows, initial=starts, background="linear", backend="metal"
    )
    np.testing.assert_array_equal(r.status, [0, 2, 2, 3, 3, 3, 3])
    r = fit_peaks(x, y, initial=[[1, 0, 0.4], [1, 1.5, 0.4]], max_iter=1)
    assert r.status == 1 and r.iterations == 1


def test_validation_and_no_fallback(monkeypatch):
    from metalsci.optimize import _peaks

    x = np.arange(20)
    for kwargs in (
        dict(n_peaks=4),
        dict(initial=[1, 2, 3]),
        dict(n_peaks=1, model="bad"),
        dict(n_peaks=1, backend="scipy"),
        dict(n_peaks=1, max_iter=0),
    ):
        with pytest.raises(ValueError):
            fit_peaks(x, x, **kwargs)
    with pytest.raises(ValueError):
        fit_peaks(x[::-1], x, 1)
    monkeypatch.setattr(_peaks, "_native", lambda: lambda *args: 1)
    with pytest.raises(RuntimeError, match="Metal"):
        fit_peaks(x, x, 1, backend="metal")

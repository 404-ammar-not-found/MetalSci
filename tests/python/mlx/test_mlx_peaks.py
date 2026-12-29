"""Independent synthetic spectra; all fitting uses the resident GPU path."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from metalsci import mlx  # noqa: E402 — require MLX before importing its adapter


@pytest.mark.parametrize("model", ["gaussian", "lorentzian", "voigt"])
@pytest.mark.parametrize("automatic", [True, False])
def test_overlapping_doublets(model, automatic):
    x = np.linspace(-5, 5, 201)
    centers = np.array([-0.7, 0.7])
    amplitudes = np.array([2.0, 1.5])
    delta = x[:, None] - centers
    if model == "voigt":
        shapes = pytest.importorskip("scipy.special").voigt_profile(
            delta, 0.45, 0.25
        )
        widths = np.array([[0.45, 0.25], [0.45, 0.25]])
    else:
        z = delta / 0.6
        shapes = (
            np.exp(-0.5 * z * z) if model == "gaussian" else 1 / (1 + z * z)
        )
        widths = np.array([0.6, 0.6])
    start = np.column_stack((amplitudes, centers, widths))
    y = shapes @ amplitudes + 0.3 + 0.05 * x
    scales = np.arange(1, 7).reshape(2, 3, 1)
    data = mx.array(y * scales)
    # Reversed, broadcast starts exercise permutation of fitted amplitudes, too.
    initial = None if automatic else mx.array(0.9 * start)[::-1]
    r = mlx.fit_peaks(
        mx.array(x), data, 2, model=model, background="linear", initial=initial
    )
    assert (
        r.backend == "mlx" and r.status.dtype == r.iterations.dtype == mx.int32
    )
    assert r.status.shape == r.iterations.shape == r.rss.shape == (2, 3)
    assert r.residuals.shape == data.shape
    assert r.widths.shape == (2, 3) + widths.shape
    assert mx.all(r.converged).item(), r.status
    for actual, expected in [
        (r.centers, centers),
        (r.widths, widths),
        (r.amplitudes, amplitudes * scales),
        (r.background, [0.3, 0.05] * scales),
    ]:
        assert isinstance(actual, mx.array) and actual.dtype == mx.float32
        np.testing.assert_allclose(
            np.asarray(actual),
            np.broadcast_to(expected, actual.shape),
            rtol=5e-5,
            atol=3e-5,
        )
    assert mx.max(r.rss).item() < 1e-6


@pytest.mark.parametrize("model", ["gaussian", "lorentzian", "voigt"])
@pytest.mark.parametrize("background", ["constant", "linear"])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_peak_layout_matches_host(model, background, count):
    from metalsci.optimize import fit_peaks

    x = np.linspace(-8.0, 8.0, 257)
    centers = np.arange(count) * 4.0 - 3.0
    delta = x[:, None] - centers
    widths = np.linspace(0.4, 0.6, count)
    if model == "voigt":
        profiles = pytest.importorskip("scipy.special").voigt_profile(
            delta, widths, 0.2
        )
        widths = np.column_stack((widths, np.full(count, 0.2)))
    elif model == "gaussian":
        profiles = np.exp(-0.5 * (delta / widths) ** 2)
    else:
        profiles = 1 / (1 + (delta / widths) ** 2)
    amplitudes = np.arange(1.0, count + 1)
    start = np.column_stack((amplitudes, centers, widths))[::-1].copy()
    y = profiles @ amplitudes + 0.5
    if background == "linear":
        y += 0.03 * x
    options = dict(model=model, background=background, initial=start)
    host = fit_peaks(x, y, **options)
    resident = mlx.fit_peaks(mx.array(x), mx.array(y), **options)
    assert host.converged and resident.converged.item()
    for field in ("centers", "widths", "amplitudes", "background"):
        np.testing.assert_allclose(
            np.asarray(getattr(resident, field)),
            getattr(host, field),
            rtol=5e-5,
            atol=3e-5,
        )


def test_noisy_voigt_against_joint_f64_fit():
    profile = pytest.importorskip("scipy.special").voigt_profile
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    x = np.linspace(-5, 5, 201)
    truth = np.array([2.0, -0.7, 0.45, 0.25, 1.5, 0.7, 0.45, 0.25, 0.3, 0.05])

    def signal(p):
        return (
            p[0] * profile(x - p[1], p[2], p[3])
            + p[4] * profile(x - p[5], p[6], p[7])
            + p[8]
            + x * p[9]
        )

    rows = signal(truth) + np.random.default_rng(0).normal(
        0, 0.001, (6, x.size)
    )
    r = mlx.fit_peaks(
        mx.array(x), mx.array(rows), 2, background="linear", model="voigt"
    )
    assert mx.all(r.converged).item()
    for i, row in enumerate(rows):
        ref = least_squares(lambda p: row - signal(p), truth)
        assert ref.success
        peaks = np.column_stack((r.amplitudes[i], r.centers[i], r.widths[i]))
        actual = np.r_[peaks.ravel(), np.asarray(r.background[i])]
        np.testing.assert_allclose(actual, ref.x, atol=5e-5, rtol=0)
        np.testing.assert_allclose(r.rss[i].item(), 2 * ref.cost, rtol=2e-4)


def test_unresolved_shoulder_no_host_reads(monkeypatch):
    x = mx.linspace(-5, 5, 211)
    y = sum(mx.exp(-0.5 * ((x - c) / 0.6) ** 2) for c in (-0.5, 0.5))
    initial = mx.array([[1.0, -0.45, 0.55], [1.0, 0.45, 0.55]])

    def fail(*args, **kwargs):
        pytest.fail("unexpected host read or eager evaluation")

    with monkeypatch.context() as patch:
        for name in ("__array__", "tolist", "item", "__bool__"):
            patch.setattr(mx.array, name, fail)
        patch.setattr(mx, "eval", fail)
        results = [
            mlx.fit_peaks(x, y, 2, initial=start) for start in (None, initial)
        ]
    for r in results:
        assert r.status.shape == () and r.converged.item()
        np.testing.assert_allclose(
            np.asarray(r.centers), [-0.5, 0.5], atol=3e-5
        )


def test_max_system_and_negative_peak():
    profile = pytest.importorskip("scipy.special").voigt_profile
    x = np.linspace(-5, 5, 201)
    y = sum(profile(x - c, 0.45, 0.25) for c in (-2, 0, 2))
    r = mlx.fit_peaks(
        mx.array(x), mx.array(y), 3, model="voigt", background="linear"
    )
    assert r.converged.item()
    np.testing.assert_allclose(np.asarray(r.centers), [-2, 0, 2], atol=3e-5)
    r = mlx.fit_peaks(
        mx.array(x),
        mx.array(2 - 0.75 * np.exp(-0.5 * (x / 0.4) ** 2)),
        initial=[[1e10, 0, 0.4]],
    )
    assert r.converged.item() and r.iterations.item() == 0
    np.testing.assert_allclose(np.asarray(r.amplitudes), [-0.75], atol=1e-6)


def test_statuses_and_rss():
    x = mx.linspace(-4, 4, 121)
    y = mx.exp(-x * x) + mx.exp(-((x - 1.5) ** 2)) + 0.002 * mx.sin(7 * x)
    rows = mx.stack([y, y * float("nan"), y, y, mx.ones_like(y), y * 1e30])
    starts = np.tile([[1.0, 0.0, 0.7], [1.0, 1.5, 0.7]], (6, 1, 1))
    starts[2, 0, 2] = -1
    starts[3, 1] = starts[3, 0]
    r = mlx.fit_peaks(x, rows, initial=mx.array(starts))
    np.testing.assert_array_equal(np.asarray(r.status), [0, 2, 2, 3, 3, 2])
    xx = np.asarray(x)[:, None]
    c, a, w = (np.asarray(v[0]) for v in (r.centers, r.amplitudes, r.widths))
    expected = (
        np.asarray(y)
        - np.exp(-0.5 * ((xx - c) / w) ** 2) @ a
        - r.background[0].item()
    )
    np.testing.assert_allclose(np.asarray(r.residuals[0]), expected, atol=2e-6)
    np.testing.assert_allclose(r.rss[0].item(), expected @ expected, rtol=2e-4)
    r = mlx.fit_peaks(x, y, initial=[[1, 0, 0.4], [1, 1.5, 0.4]], max_iter=1)
    assert r.status.item() == r.iterations.item() == 1
    for bad in (x[::-1], x + 1e9, x * float("inf")):
        assert mlx.fit_peaks(bad, y, 2).status.item() == 2


def test_validation_and_no_fallback(monkeypatch):
    from metalsci._integrations import mlx_peaks as _mlx_peaks

    x = mx.arange(20)
    for kwargs in (
        dict(n_peaks=4),
        dict(initial=[1, 2, 3]),
        dict(n_peaks=1, model="bad"),
        dict(n_peaks=2, initial=[[1, 2, 3]]),
        dict(n_peaks=1, max_iter=0),
    ):
        with pytest.raises(ValueError):
            mlx.fit_peaks(x, x, **kwargs)
    with pytest.raises(TypeError):
        mlx.fit_peaks(x, x + 1j, 1)

    def unavailable():
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(_mlx_peaks, "_kernel", unavailable)
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        mlx.fit_peaks(x, x, 1)

"""Interactions between host routing, Metal-only APIs and fit diagnostics."""

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("adapter", ["host", "mlx"])
@pytest.mark.parametrize("kind", ["curve", "peaks"])
@pytest.mark.parametrize(
    "limit, error",
    [
        (0, ValueError),
        (1, None),
        (256, None),
        (257, ValueError),
        (1.5, TypeError),
        (np.int64(5), None),
    ],
)
def test_fit_iteration_limits(adapter, kind, limit, error):
    fits = (
        ms.optimize
        if adapter == "host"
        else pytest.importorskip("metalsci.mlx")
    )
    x = np.linspace(-4, 4, 65)
    y = np.exp(-0.5 * x * x)
    if kind == "curve":
        fit, args = fits.curve_fit, ("gaussian", x, y, [1, 0, 1, 0])
    else:
        fit, args = fits.fit_peaks, (x, y, 1)
    if error:
        with pytest.raises(error):
            fit(*args, max_iter=limit)
    else:
        result = fit(*args, max_iter=limit)
        assert np.all(np.asarray(result.iterations) <= limit)


@pytest.mark.parametrize("backend", [None, "auto", "metal", "scipy"])
@pytest.mark.parametrize(
    "loss", ["linear", "huber", "soft_l1", "cauchy", "arctan"]
)
def test_loss_routes(loss, backend):
    x = np.linspace(-4, 4, 65)
    y = np.exp(-0.5 * x * x)
    options = {} if backend is None else {"backend": backend}
    # Weights select the extended kernel even for linear loss, excluding CPU calibration.
    options.update(loss=loss, weights=1.0)
    if backend == "metal" and loss in ("cauchy", "arctan"):
        with pytest.raises(ValueError, match='requires backend="scipy"'):
            ms.optimize.curve_fit("gaussian", x, y, **options)
        return
    result = ms.optimize.curve_fit("gaussian", x, y, **options)
    expected = "metal" if loss == "linear" else "scipy"
    assert result.backend == (
        backend if backend in ("metal", "scipy") else expected
    )
    assert result.converged


@pytest.mark.parametrize(
    "options", [dict(loss="huber"), dict(weights=1.0), dict(covariance=True)]
)
def test_extended_metal_failure_does_not_retry(monkeypatch, options):
    from metalsci.optimize import _metal

    x = np.linspace(0, 5, 64)
    monkeypatch.setattr(_metal, "_native_loss", lambda: lambda *args: 7)
    with pytest.raises(RuntimeError, match="Metal curve fitting failed"):
        ms.optimize.curve_fit(
            "exponential", x, np.exp(-x), backend="metal", **options
        )


def test_metal_rejects_bounds_that_collapse_in_float32():
    x = np.linspace(0, 5, 64)
    with pytest.raises(
        ValueError, match="bounds collapse at float32 precision"
    ):
        ms.optimize.curve_fit(
            "exponential",
            x,
            np.exp(-x),
            backend="auto",
            bounds=(1.0, np.nextafter(1.0, 2.0)),
        )


def test_preprocessing_preserves_readonly_strided_inputs():
    x = np.linspace(-4, 4, 65)
    traces = np.column_stack([np.exp(-(x**2)), np.exp(-2 * x**2)]).T
    traces.flags.writeable = False
    before = traces.copy()
    corrected = ms.signal.baseline_correct(x, traces)
    assert not np.shares_memory(corrected, traces)
    result = ms.optimize.fit_peaks(x, traces, 1, initial=[[1, 0, 0.6]])
    assert result.converged.all()
    np.testing.assert_array_equal(traces, before)


def test_signal_to_host_peaks_and_inference():
    x = np.linspace(-4, 4, 81)
    y = ms.signal.savgol_filter(np.exp(-0.5 * x * x), 5, 2)
    fit = ms.optimize.curve_fit("gaussian", x, y, backend="auto")
    peaks = ms.optimize.fit_peaks(x, y, 1, backend="auto")
    boot = ms.stats.bootstrap(
        "gaussian", x, y, backend="auto", seed=1, n_resamples=4
    )
    assert (
        fit.backend == "cpu" and peaks.backend == boot.fit.backend == "metal"
    )
    assert fit.converged and peaks.converged and boot.fit.converged
    np.testing.assert_allclose(peaks.widths[0], fit.params[2], atol=1e-4)
    for result in (
        fit,
        boot.fit,
        ms.optimize.curve_fit(
            "gaussian", x, y, backend="cpu", precision="f64"
        ),
    ):
        np.testing.assert_array_equal(result.objective, result.rss)
        assert result.objective.dtype == result.params.dtype


@pytest.mark.parametrize("loss", ["huber", "soft_l1"])
def test_auto_precision_forces_robust_metal(loss):
    x = np.linspace(0, 5, 64)
    y = 2 * np.exp(-x) + 0.1
    y[9] += 3
    opts = dict(loss=loss, f_scale=0.05, weights=2.0, bounds=(0.0, 4.0))
    fit = ms.optimize.curve_fit(
        "exponential", x, y, backend="auto", precision="f32", **opts
    )
    assert fit.backend == "metal" and fit.converged and fit.objective < fit.rss
    with pytest.raises(ValueError, match="cpu"):
        ms.optimize.curve_fit("exponential", x, y, backend="cpu", **opts)
    with pytest.raises(ValueError, match="covariance"):
        ms.optimize.curve_fit(
            "exponential", x, y, backend="auto", covariance=True, **opts
        )
    pytest.importorskip("scipy")
    ref = ms.optimize.curve_fit("exponential", x, y, backend="auto", **opts)
    assert ref.backend == "scipy" and ref.converged
    np.testing.assert_allclose(fit.objective, ref.objective, rtol=1e-5)

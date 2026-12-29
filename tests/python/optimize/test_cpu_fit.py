"""Native curve_fit quality, isolation and opt-in host routing."""

import numpy as np
import pytest

from metalsci.optimize import _metal
from metalsci.optimize import curve_fit


@pytest.mark.parametrize("model", ["gaussian", "exponential"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_host_quality(model, precision):
    pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(127)
    x = np.linspace(0, 6, 97)
    if model == "gaussian":
        p = [1.0, 3.0, 0.8, 0.0]
        y = 1.12 * np.exp(-0.5 * ((x - 3.1) / 0.72) ** 2) + 0.05
    else:
        p = [1.0, 1.0, 0.0]
        y = 1.12 * np.exp(-x / 0.72) + 0.05
    y = y + rng.normal(0, 0.01, (2, 3, len(x)))
    args = (model, x[::-1], y[..., ::-1], np.tile(p, (3, 1)))
    r = curve_fit(*args, backend="cpu", precision=precision)
    assert r.backend == "cpu" and r.params.shape == (2, 3, len(p))
    assert (
        r.params.dtype
        == r.rss.dtype
        == (np.float32 if precision == "f32" else np.float64)
    )
    assert r.rss.shape == r.status.shape == r.iterations.shape == (2, 3)
    assert r.converged.all()
    for backend in ("scipy", "metal"):
        ref = curve_fit(*args, backend=backend)
        assert ref.backend == backend
        np.testing.assert_array_equal(r.status, ref.status)
        np.testing.assert_allclose(r.params, ref.params, atol=6e-5, rtol=4e-5)
        np.testing.assert_allclose(r.rss, ref.rss, rtol=1e-4)


def test_cpu_double_preserves_small_signal():
    x = np.linspace(0, 5, 64)
    y = 1 + 1e-9 * np.exp(-x)
    args = ("exponential", x, y, [1e-9, 1, 1])
    r = curve_fit(*args, backend="cpu", precision="f64")
    assert r.converged and r.rss.shape == () and r.rss < 1e-28
    assert (
        curve_fit(*args, backend="cpu").status == 3
    )  # flat after f32 conversion


def test_cpu_parallel_bad_rows_and_limit():
    x = np.linspace(0, 5, 63)
    y = np.tile(1.3 * np.exp(-x / 0.65) + 0.05, (257, 1))
    p = np.tile([1.0, 1.0, 0.0], (257, 1))
    y[63, 0] = np.nan
    y[64] = 1
    p[128, 1] = 0
    p[255, 0] = 0
    args = ("exponential", x, y, p)
    r = curve_fit(*args, backend="cpu")
    expected = np.zeros(257, np.int32)
    expected[[63, 64, 128, 255]] = [2, 3, 2, 3]
    np.testing.assert_array_equal(r.status, expected)
    np.testing.assert_array_equal(
        r.status, curve_fit(*args, backend="metal").status
    )
    np.testing.assert_array_equal(r.params[0], r.params[-1])
    limited = curve_fit(*args, backend="cpu", max_iter=1)
    assert np.all(limited.status[r.converged] == 1)
    assert np.all(limited.iterations[r.converged] == 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(weights=1),
        dict(bounds=(-1, 3)),
        dict(covariance=True),
        dict(loss="huber"),
        dict(precision="refined"),
    ],
)
def test_cpu_rejects_options(kwargs):
    x = np.arange(8.0)
    with pytest.raises(ValueError, match="cpu"):
        curve_fit("exponential", x, np.exp(-x), backend="cpu", **kwargs)


def test_cpu_model_restrictions():
    x = np.arange(8.0)
    for model in ("lorentzian", "voigt", lambda x, a: a * x):
        with pytest.raises(ValueError, match="cpu"):
            curve_fit(
                model, x, x, [1] if callable(model) else None, backend="cpu"
            )


def test_explicit_auto_and_precision():
    x = np.linspace(0, 6, 64)
    args = ("exponential", x, np.exp(-x))
    assert curve_fit(*args).backend == "metal"
    auto = curve_fit(*args, backend="auto")
    assert (
        auto.backend == "cpu"
        and auto.converged
        and auto.params.dtype == np.float32
    )
    assert curve_fit(*args, backend="auto", weights=1).backend == "metal"
    assert curve_fit(*args, backend="auto", precision="f32").backend == "metal"
    assert (
        curve_fit(*args, backend="auto", precision="refined").backend
        == "hybrid"
    )
    pytest.importorskip("scipy.optimize")
    assert curve_fit(*args, backend="auto", precision="f64").backend == "scipy"
    assert curve_fit(*args, backend="auto", loss="huber").backend == "scipy"


@pytest.mark.parametrize(
    "batch,samples,backend",
    [
        (33, 256, "cpu"),
        (32, 512, "cpu"),
        (33, 512, "metal"),
        (1, 513, "metal"),
    ],
)
def test_auto_thresholds(batch, samples, backend):
    x = np.linspace(0, 5, samples)
    y = np.tile(np.exp(-x), (1, batch, 1))
    r = curve_fit("exponential", x, y, [1, 1, 0], backend="auto")
    assert r.backend == backend and r.status.shape == (1, batch)


def test_auto_long_gaussian():
    x = np.linspace(-4, 4, 512)
    y = np.tile(np.exp(-0.5 * x * x), (65, 1))
    r = curve_fit("gaussian", x, y, backend="auto")
    assert r.backend == "cpu" and r.converged.all()


def test_no_retry_after_metal_failure(monkeypatch):
    monkeypatch.setattr(_metal, "_native", lambda peaks: lambda *args: 7)
    x = np.arange(12.0)
    args = ("exponential", x, np.exp(-x))
    for kwargs in (
        {},
        dict(backend="metal"),
        dict(backend="auto", precision="f32"),
    ):
        with pytest.raises(RuntimeError, match="Metal curve fitting failed"):
            curve_fit(*args, **kwargs)
    assert curve_fit(*args, backend="cpu").converged

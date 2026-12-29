import subprocess
import sys

import numpy as np
import pytest
from scipy import signal as scipy_signal

from metalsci import signal


@pytest.fixture(params=["cpu", "metal"])
def device(request):
    if request.param == "metal":
        pytest.importorskip("mlx.core")
    return request.param


@pytest.mark.parametrize(
    "shape,w,p",
    [((17,), 17, 4), ((2, 3, 101), 11, 3), ((7, 45), 5, 0), ((4,), 1, 0)],
)
def test_interp(device, shape, w, p):
    y = np.random.default_rng(4).normal(size=shape)[..., ::-1]
    actual = signal.savgol_filter(y, w, p, device=device)
    assert isinstance(actual, np.ndarray) and actual.shape == shape
    assert actual.dtype == (np.float32 if device == "metal" else np.float64)
    np.testing.assert_allclose(
        actual,
        scipy_signal.savgol_filter(y, w, p),
        atol=2e-6 if device == "metal" else 1e-11,
    )


@pytest.mark.parametrize("degree", [0, 1, 3, 8])
def test_irregular_baseline(device, degree):
    rng = np.random.default_rng(44)
    x = rng.uniform(-1, 1, 127).astype("f")
    y = 2 + x + 4 * x**2 + rng.normal(size=(2, 3, x.size))
    a = np.vander(x.astype(float), degree + 1)
    fit = a @ np.linalg.lstsq(a, y.reshape(-1, x.size).T, rcond=None)[0]
    corrected = signal.baseline_correct(x, y, degree, device=device)
    np.testing.assert_allclose(
        corrected,
        y - fit.T.reshape(y.shape),
        atol=6e-6 if device == "metal" else 1e-11,
        rtol=0,
    )
    if degree:
        assert np.isnan(
            signal.baseline_correct(x * 0, y, degree, device=device)
        ).all()


def test_threshold(device):
    y = [9, 0, 2, 0, 1, 0, 3, 3, 0, 9]
    mask = signal.find_peaks(y, height=2, device=device)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, np.arange(len(y)) == 2)
    assert not signal.find_peaks([1], height=0, device=device).any()


def test_spectra_resident():
    mx = pytest.importorskip("mlx.core")
    x = np.linspace(-1, 1, 513, dtype="f")
    y = (
        3
        + x
        + x**2
        + np.exp(-(((x + 0.5) / 0.04) ** 2))
        + 2 * np.exp(-(((x - 0.4) / 0.06) ** 2))
    )
    y = (y + np.random.default_rng(2).normal(0, 0.003, (2, 4, x.size))).astype(
        "f"
    )
    with mx.stream(mx.cpu):  # must override the caller's default
        smooth = signal.savgol_filter(mx.array(y), 15, 3)
        clean = signal.baseline_correct(mx.array(x), smooth)
        mask = signal.find_peaks(clean, height=0.5)
    assert all(
        isinstance(a, mx.array) and a.shape == y.shape
        for a in (smooth, clean, mask)
    )
    mx.eval(mask, clean)
    ref = scipy_signal.savgol_filter(y.astype(float), 15, 3)
    a = np.vander(x.astype(float), 3)
    ref -= (ref @ np.linalg.pinv(a).T) @ a.T
    np.testing.assert_allclose(np.asarray(clean), ref, atol=5e-6)
    for row, found in zip(
        ref.reshape(-1, x.size), np.asarray(mask).reshape(-1, x.size)
    ):
        indices, _ = scipy_signal.find_peaks(row, height=0.5)
        assert len(indices) == 2
        np.testing.assert_array_equal(np.flatnonzero(found), indices)


def test_validation():
    with pytest.raises(ValueError):
        signal.savgol_filter([1, 2], 2, 1)
    with pytest.raises(ValueError):
        signal.baseline_correct([1, 2], np.ones((2, 3)))
    with pytest.raises(ValueError):
        signal.find_peaks([1], height=np.nan)
    with pytest.raises(TypeError):
        signal.find_peaks([1j], height=1)


def test_no_fallback(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal"):
        signal.find_peaks([1], height=0, device="metal")


def test_numpy_only():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('mlx', 'jax', 'scipy'):
    sys.modules[name] = None
from metalsci import signal
assert signal.find_peaks([0, 1, 0], height=1).sum() == 1
""",
        ],
        check=True,
    )

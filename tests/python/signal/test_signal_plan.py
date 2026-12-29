import subprocess
import sys

import numpy as np
import pytest

from metalsci import signal


def pipeline(x, y, w, p, degree, height, device):
    smooth = signal.savgol_filter(y, w, p, device=device)
    clean = signal.baseline_correct(x, smooth, degree, device=device)
    return clean, signal.find_peaks(clean, height=height, device=device)


@pytest.mark.parametrize(
    "n,w,p,degree",
    [
        (1, 1, 0, 0),
        (17, 17, 4, 3),
        (31, 5, 4, 0),
        (129, 7, 0, 8),
        (513, 15, 3, 2),
        (4096, 63, 4, 2),
    ],
)
def test_fused_resident_irregular(n, w, p, degree):
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(41)
    x = rng.uniform(-1, 1, n).astype("f")
    # Include both edge windows and noncontiguous, multiple batch axes.
    y = rng.normal(size=(2, 3, n)).astype("f")
    y[..., 0] += 3
    y[..., -1] -= 2
    with mx.stream(mx.cpu):
        grid = mx.array(x)
        values = mx.transpose(mx.array(y), (1, 0, 2))
        plan = signal.SpectralPlan(grid, w, p, degree, device="metal")
        clean, mask = plan(values, height=0.25)
        expected, peaks = pipeline(grid, values, w, p, degree, 0.25, "metal")
    assert all(
        isinstance(a, mx.array) and a.shape == (3, 2, n) for a in (clean, mask)
    )
    assert clean.dtype == mx.float32 and mask.dtype == mx.bool_
    mx.eval(clean, mask, expected, peaks)
    np.testing.assert_allclose(
        np.asarray(clean), np.asarray(expected), rtol=0, atol=5e-6
    )
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(peaks))
    np.testing.assert_array_equal(
        np.asarray(mask), np.asarray(signal.find_peaks(clean, height=0.25))
    )
    assert not np.asarray(mask)[..., [0, -1]].any()


@pytest.mark.parametrize("spectral", [False, True])
def test_host_grid_fixes_placement_and_preserves_output_type(spectral):
    mx = pytest.importorskip("mlx.core")
    grid = np.linspace(-1, 1, 65)
    y = np.sin(11 * grid).astype(np.float32)
    factory, args = (
        (signal.SpectralPlan, (7, 2))
        if spectral
        else (signal.BaselinePlan, ())
    )
    kwargs = {"height": 0.2} if spectral else {}
    auto = factory(grid, *args)
    metal = factory(grid, *args, device="metal")
    with pytest.raises(ValueError, match="explicitly"):
        auto(mx.array(y), **kwargs)
    with pytest.raises(ValueError, match="sample count"):
        metal(mx.array(y[:-1]), **kwargs)
    host = metal(y, **kwargs)
    resident = metal(mx.array(y), **kwargs)
    for a, b in zip(host, resident) if spectral else [(host, resident)]:
        assert isinstance(a, np.ndarray) and isinstance(b, mx.array)
        np.testing.assert_array_equal(a, np.asarray(b))


def test_reuse_resident(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    grid = mx.linspace(-1, 1, 127)
    baseline = signal.BaselinePlan(grid, 3, device="metal")
    plan = signal.SpectralPlan(grid, 11, 3, 3, device="metal")
    batches = [
        mx.sin(11 * grid),
        mx.stack([mx.cos(grid * 7), mx.sin(grid * 10)]),
    ]
    refs = [
        signal.baseline_correct(grid, y, 3, device="metal") for y in batches
    ]
    results = [
        pipeline(grid, y, 11, 3, 3, h, "metal")
        for y, h in zip(batches, (0.2, 0.8))
    ]

    def unexpected(*args, **kwargs):
        pytest.fail("repeated setup or standalone pipeline invoked")

    for name in (
        "_design",
        "_weights",
        "savgol_filter",
        "baseline_correct",
        "find_peaks",
    ):
        monkeypatch.setattr(signal, name, unexpected)
    for y, h, ref, (expected, peaks) in zip(
        batches, (0.2, 0.8), refs, results
    ):
        np.testing.assert_array_equal(np.asarray(baseline(y)), np.asarray(ref))
        clean, mask = plan(y, height=h)
        np.testing.assert_allclose(
            np.asarray(clean), np.asarray(expected), atol=2e-6, rtol=0
        )
        np.testing.assert_array_equal(np.asarray(mask), np.asarray(peaks))


def test_one_safe_dispatch_per_batch(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from metalsci import _signal_metal

    calls = []
    original = mx.fast.metal_kernel

    def trace(**kwargs):
        assert kwargs["compile_options"]["math_mode"] == "safe"
        kernel = original(**kwargs)

        def dispatch(**launch):
            calls.append(launch["stream"])
            return kernel(**launch)

        return dispatch

    _signal_metal._kernel.cache_clear()
    monkeypatch.setattr(mx.fast, "metal_kernel", trace)
    try:
        grid = mx.linspace(-1, 1, 513)
        plan = signal.SpectralPlan(grid, 15, 3, device="metal")
        y = (
            3
            + grid
            + grid**2
            + mx.exp(-(((grid + 0.5) / 0.04) ** 2))
            + 2 * mx.exp(-(((grid - 0.4) / 0.06) ** 2))
        )
        clean, mask = plan(mx.broadcast_to(y, (8, 513)), height=0.5)
        mx.eval(clean, mask)
        assert calls == [mx.gpu]
        np.testing.assert_array_equal(
            np.flatnonzero(np.asarray(mask)[0]), [128, 358]
        )
    finally:
        _signal_metal._kernel.cache_clear()


def test_fused_peak_rules_and_singular_grid():
    mx = pytest.importorskip("mlx.core")
    x = np.arange(8)
    y = mx.array([4, 0, 2, 0, 3, 3, 0, 4])  # mean 2; an exact threshold tie
    clean, mask = signal.spectral_preprocess(x, y, 1, 0, 0, height=0)
    assert isinstance(clean, mx.array)
    np.testing.assert_array_equal(np.asarray(mask), x == 2)
    clean, mask = signal.spectral_preprocess(
        x, np.full(8, 10000.0), 7, 3, height=0, device="metal"
    )
    assert isinstance(clean, np.ndarray) and clean.dtype == np.float32
    assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_
    assert not mask.any() and not clean.any()
    # One order-zero window projects the whole row onto a constant.
    clean, mask = signal.spectral_preprocess(
        x[:-1], y[:-1], 7, 0, 0, height=-1, device="metal"
    )
    assert not np.asarray(clean).any() and not np.asarray(mask).any()
    bad = mx.zeros(8)
    clean, mask = signal.spectral_preprocess(
        bad, y, 5, 2, height=-10, device="metal"
    )
    assert np.isnan(np.asarray(clean)).all() and not np.asarray(mask).any()


def test_host_plans():
    rng = np.random.default_rng(17)
    x = rng.uniform(-1, 1, 85)
    fixed = x.copy()
    baseline = signal.BaselinePlan(x, 8)
    plan = signal.SpectralPlan(x, 11, 3, 8, device="cpu")
    x[:] = 0
    for shape in [(85,), (2, 3, 85)]:
        y = rng.normal(size=shape)
        np.testing.assert_array_equal(
            baseline(y), signal.baseline_correct(fixed, y, 8)
        )
        clean, mask = plan(y, height=0.1)
        expected, peaks = pipeline(fixed, y, 11, 3, 8, 0.1, "cpu")
        np.testing.assert_array_equal(clean, expected)
        np.testing.assert_array_equal(mask, peaks)


def test_plan_validation():
    with pytest.raises(ValueError, match="sample count"):
        signal.BaselinePlan(np.arange(8))(np.ones(7))
    with pytest.raises(ValueError, match="degree"):
        signal.BaselinePlan(np.arange(10), 9)
    with pytest.raises(ValueError, match="window"):
        signal.SpectralPlan(np.arange(10), 4, 2)
    with pytest.raises(ValueError, match="height"):
        signal.SpectralPlan(np.arange(10), 5, 2)(np.ones(10), height=np.inf)


def test_no_fallback(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    for n, w in [(4097, 15), (128, 65)]:
        with pytest.raises(ValueError, match="fused Metal"):
            signal.SpectralPlan(np.arange(n), w, 2, device="metal")
    with pytest.raises(ValueError, match="CPU"):
        signal.BaselinePlan(np.arange(8))(mx.ones(8))
    plan = signal.SpectralPlan(np.arange(8), 5, 2, device="metal")
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal"):
        plan(np.ones(8), height=0)
    with pytest.raises(RuntimeError, match="Metal"):
        signal.BaselinePlan(np.arange(8), device="metal")


def test_numpy_only_plans():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ('mlx', 'jax', 'scipy'):
    sys.modules[name] = None
from metalsci import signal
clean, mask = signal.spectral_preprocess([0,1,2], [0,3,0], 1, 0, 0, height=2)
assert mask.tolist() == [False, True, False]
""",
        ],
        check=True,
    )

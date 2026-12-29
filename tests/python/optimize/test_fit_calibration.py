"""Exact fit profiles, negative controls, and a real forced-arm CLI round trip."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from metalsci.optimize import _metal, curve_fit
from metalsci.optimize import calibration as cal
from metalsci.optimize._cpu import prefer_cpu


def profile(**kwargs):
    row = dict(
        model="exponential",
        batch=1,
        samples=64,
        max_iter=40,
        automatic=False,
        quality_passed=True,
        cpu_ms=[2] * 5,
        metal_ms=[1] * 5,
    )
    row.update(kwargs)
    return dict(
        schema=cal._SCHEMA,
        created=time.time(),
        environment=cal._environment(),
        records=[row],
    )


def save(path, data):
    path.write_text(json.dumps(data))
    return path


def test_robust_decision():
    assert cal._winner([1, 1, 1, 1, 900], [2] * 5) == "cpu"
    assert cal._winner([2] * 5, [1] * 5) == "metal"
    assert cal._winner([10] * 5, [11] * 5) is None
    assert cal._winner([1, 2, 3, 4, 5], [4.5] * 5) is None


def test_exact_nested_snapshot(tmp_path):
    args = ("exponential", 1, 64)
    path = save(tmp_path / "fit.json", profile())
    assert prefer_cpu(*args)
    with cal.use_fit_profile(path):
        path.unlink()
        assert not prefer_cpu(*args)
        assert prefer_cpu("gaussian", 1, 64)
        assert prefer_cpu("exponential", 2, 64)
        assert prefer_cpu("exponential", 1, 65)
        assert prefer_cpu(*args, max_iter=41)
        assert prefer_cpu(*args, automatic=True)
        with (
            pytest.raises(RuntimeError, match="interrupt"),
            cal.use_fit_profile(save(path, profile(cpu_ms=[1] * 5))),
        ):
            assert prefer_cpu(*args)  # tie -> static
            raise RuntimeError("interrupt")
        assert not prefer_cpu(*args)
    assert prefer_cpu(*args)


def test_profile_can_select_metal_for_flattened_batch(tmp_path, monkeypatch):
    x = np.linspace(0, 5, 64)
    args = ("exponential", x, np.tile(np.exp(-x), (2, 3, 1)), [1, 1, 0])
    with cal.use_fit_profile(save(tmp_path / "fit.json", profile(batch=6))):
        r = curve_fit(*args, backend="auto")
        assert r.backend == "metal" and r.status.shape == (2, 3)
        np.testing.assert_array_equal(
            r.params, curve_fit(*args, backend="metal").params
        )
        assert curve_fit(*args, backend="cpu").backend == "cpu"
        monkeypatch.setattr(_metal, "_native", lambda peaks: lambda *a: 7)
        with pytest.raises(RuntimeError, match="Metal curve fitting failed"):
            curve_fit(*args, backend="auto")
    assert curve_fit(*args, backend="auto").backend == "cpu"


def test_public_routing_and_no_retry(tmp_path, monkeypatch):
    x = np.linspace(0, 5, 1024)
    args = ("exponential", x, np.exp(-x), [1, 1, 0])
    data = profile(samples=1024, cpu_ms=[0.5] * 5)
    with cal.use_fit_profile(save(tmp_path / "fit.json", data)):
        r = curve_fit(*args, backend="auto")
        assert r.backend == "cpu" and r.converged
        np.testing.assert_array_equal(
            r.params, curve_fit(*args, backend="cpu").params
        )
        for kwargs in (
            {},
            dict(backend="metal"),
            dict(backend="auto", precision="f32"),
            dict(backend="auto", weights=1),
            dict(backend="auto", max_iter=41),
        ):
            assert curve_fit(*args, **kwargs).backend == "metal"
        assert curve_fit(*args[:3], backend="auto").backend == "metal"
        monkeypatch.setattr(_metal, "_native", lambda peaks: lambda *a: 7)
        with pytest.raises(RuntimeError, match="Metal curve fitting failed"):
            curve_fit(*args, backend="metal")
    with pytest.raises(RuntimeError, match="Metal curve fitting failed"):
        curve_fit(*args, backend="auto")


@pytest.mark.parametrize(
    "change",
    [
        dict(batch=True),
        dict(samples=-1),
        dict(automatic=1),
        dict(max_iter=True),
        dict(max_iter=1.0),
        dict(max_iter=257),
        dict(model="custom"),
        dict(quality_passed=False),
        dict(cpu_ms=[1] * 4),
        dict(cpu_ms=[1] * 6),
        dict(metal_ms=[0] * 5),
        dict(cpu_ms=[np.nan] * 5),
        dict(metal_ms=[np.inf] * 5),
    ],
)
def test_invalid_measurements(tmp_path, change):
    with (
        pytest.raises(ValueError),
        cal.use_fit_profile(save(tmp_path / "bad", profile(**change))),
    ):
        pytest.fail("accepted malformed measurement")


def test_stale_wrong_device_and_duplicates(tmp_path):
    data = profile()
    for change in (
        dict(schema=0),
        dict(created=time.time() - 31 * 86400),
        dict(created=time.time() + 3600),
        dict(records=data["records"] * 2),
        dict(environment={**data["environment"], "device": "different"}),
        dict(environment={**data["environment"], "dylib_sha256": "different"}),
    ):
        with (
            pytest.raises(ValueError),
            cal.use_fit_profile(save(tmp_path / "bad", data | change)),
        ):
            pytest.fail("accepted invalid profile")


def test_rejected_publication_preserves_profile(tmp_path):
    path = tmp_path / "fit.json"
    data = profile()
    cal._write_profile(path, data["records"], 42)
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="unchecked"):
        cal._write_profile(path, profile(quality_passed=False)["records"], 42)
    assert path.read_bytes() == saved
    assert list(tmp_path.iterdir()) == [path]


def test_calibration_command(tmp_path):
    path = tmp_path / "fit.json"
    script = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/optimize/calibrate_fit.py"
    )
    cmd = [
        sys.executable,
        str(script),
        "--output",
        str(path),
        "--batches",
        "2",
        "--samples",
        "64",
        "--reps",
        "5",
        "--estimate",
    ]
    for extra in (
        ["--reps", "4"],
        ["--batches", str(2**30)],
        ["--samples", "3"],
    ):
        bad = subprocess.run(cmd + extra, capture_output=True, text=True)
        assert bad.returncode == 2 and not bad.stdout and not path.exists()
    subprocess.run(cmd, check=True)
    original = path.read_bytes()
    rows = json.loads(original)["records"]
    assert len(rows) == 2
    with cal.use_fit_profile(path):
        for row in rows:
            assert (
                row["automatic"]
                and len(row["cpu_ms"]) == len(row["metal_ms"]) == 5
            )
            # No timing assertions: any choice, including static, is valid.
            expected = cal._winner(row["cpu_ms"], row["metal_ms"]) or "cpu"
            assert prefer_cpu(row["model"], 2, 64, automatic=True) == (
                expected == "cpu"
            )
    failed = subprocess.run(
        cmd + ["--max-iter", "1"], capture_output=True, text=True
    )
    assert failed.returncode and "unconverged" in failed.stderr
    assert path.read_bytes() == original

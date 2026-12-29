"""Dense SPD solve gates. Accuracy tests force Metal, not the auto router."""

import csv
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
from scipy.linalg import solve as lapack

import metalsci as ms
from metalsci.oracles import bwd_err, fwd_err, spd_with_cond


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv("METALSCI_DEVICE", raising=False)


def problem(n, cond, seed=0):
    a, k = spd_with_cond(n, cond, seed)
    truth = np.random.default_rng(seed + 100).normal(size=n)
    return a, a @ truth, truth, k


@pytest.mark.parametrize("n", [32, 256, 1024])
@pytest.mark.parametrize("cond", [10.0**p for p in range(1, 7)])
@pytest.mark.parametrize("seed", range(3))
def test_matches_lapack_f64(n, cond, seed):
    a, b, truth, k = problem(n, cond, seed)
    ref = lapack(a, b, assume_a="pos")
    x, info = ms.solve(a, b, device="gpu", return_info=True)
    assert info.device == "gpu" and info.converged and 0 <= info.iters <= 10, (
        info
    )
    assert fwd_err(x, truth) <= max(10 * fwd_err(ref, truth), 64 * k * 2**-48)
    assert bwd_err(a, x, b) <= 1e-13 and info.final_bwd_err <= 1e-13


def test_beats_plain_f32():
    a, b, truth, _ = problem(256, 1e4)
    plain = ms.solve(a, b, device="gpu", precision="f32")
    refined = ms.solve(a, b, device="gpu")
    assert fwd_err(plain, truth) > 1e-7
    assert fwd_err(refined, truth) <= 1e-6 * fwd_err(plain, truth)


@pytest.mark.parametrize("cond", [1e9, 1e12])
def test_failure_is_reported(cond):
    a, b, truth, k = problem(64, cond)
    x, info = ms.solve(a, b, return_info=True, device="gpu")
    if info.converged:
        assert (
            bwd_err(a, x, b) <= 1e-13 and fwd_err(x, truth) <= 64 * k * 2**-48
        )
    else:
        with pytest.raises(np.linalg.LinAlgError):
            ms.solve(a, b, device="gpu")


@pytest.mark.parametrize("power", [-200, 200])
def test_exponent_range(power):
    a, b, truth, _ = problem(32, 10)
    x = ms.solve(np.ldexp(a, power), np.ldexp(b, power), device="gpu")
    assert fwd_err(x, truth) < 1e-12


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_non_spd_raises(dev):
    with pytest.raises(np.linalg.LinAlgError):
        ms.solve(np.diag([1.0, -1.0]), np.ones(2), device=dev)


def test_multiple_rhs():
    with pytest.raises(NotImplementedError):
        ms.solve(np.eye(2), np.eye(2))


def test_reproducible_refinement():
    a, b, truth, _ = problem(64, 1e4)
    bits = []
    for groups, tg in [(1, 32), (7, 64), (64, 256), (1, 1024)]:
        x, info = ms.solve(
            a, b, reproducible=True, groups=groups, tg=tg, return_info=True
        )
        assert info.device == "gpu" and info.converged and info.iters > 0
        assert fwd_err(x, truth) < 1e-10 and bwd_err(a, x, b) <= 1e-13
        bits.append(x.view(np.uint64))
    assert all(np.array_equal(bits[0], v) for v in bits[1:])


@pytest.mark.parametrize("dev", ["cpu", "gpu", "auto"])
def test_zero_rhs(dev):
    x, info = ms.solve(np.eye(4), np.zeros(4), device=dev, return_info=True)
    assert info.converged and info.final_bwd_err == 0 and not np.any(x)


def test_auto_and_override(monkeypatch):
    a, b, truth, _ = problem(64, 100)
    for forced in (None, "gpu", "cpu"):
        if forced:
            monkeypatch.setenv("METALSCI_DEVICE", forced)
        x, info = ms.solve(a, b, return_info=True)
        assert info.device == (forced or "cpu") and info.converged
        assert fwd_err(x, truth) < 1e-12
    with pytest.raises(ValueError, match="requires GPU"):
        ms.solve(a, b, reproducible=True)


def test_iteration_limit_is_not_success():
    a, b, _, _ = problem(64, 1e5)
    _, info = ms.solve(a, b, device="gpu", max_iter=1, return_info=True)
    assert not info.converged and info.iters == 1
    with pytest.raises(np.linalg.LinAlgError):
        ms.solve(a, b, device="gpu", max_iter=1)


def test_input_preservation_and_independent_scales():
    a, b, truth, _ = problem(32, 10)
    a, b = np.ldexp(a, 200), np.ldexp(b, -200)
    original = a.copy(), b.copy()
    for arm in ("gpu", "cpu"):
        x = ms.solve(a, b, device=arm)
        assert fwd_err(np.ldexp(x, 400), truth) < 1e-12
        assert np.array_equal(a, original[0]) and np.array_equal(
            b, original[1]
        )


def test_batched_subnormal_scale():
    # 2**1073 is not a finite double, but the scaled system is exactly solvable.
    a = np.ldexp(np.eye(2), -1073)
    b = np.ldexp(np.ones(2), -1073)
    x, info = ms.refine.batched_solve(a, b, return_info=True)
    assert info["converged"] and np.array_equal(x, np.ones(2))


def test_invalid_inputs():
    for a, b in [
        (np.ones((2, 3)), [1, 2]),
        (np.eye(2), [np.nan, 1]),
        ([[1, 1], [0, 1]], [1, 2]),
        (np.eye(2), [1]),
        (np.eye(0), []),
    ]:
        with pytest.raises(ValueError):
            ms.solve(a, b)
    for kw in [
        dict(precision="half"),
        dict(assume="general"),
        dict(device="tpu"),
        dict(max_iter=0),
        dict(tg=1025),
        dict(groups=-1),
    ]:
        with pytest.raises(ValueError):
            ms.solve(np.eye(2), [1, 2], **kw)


def test_accuracy_csv(tmp_path):
    script = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/linalg/bench_refine.py"
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--plot",
            "--accuracy-only",
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    assert (tmp_path / "refine_accuracy.png").stat().st_size > 1000
    with (tmp_path / "refine_accuracy.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and np.all(
        np.diff([float(r["condition"]) for r in rows]) > 0
    )
    for r in rows:
        assert (
            0 <= float(r["refined"]) < float(r["f32"])
            and float(r["backward"]) <= 1e-13
        )


@pytest.mark.perf
def test_refine_routing():
    for n in (512, 4096):
        a = np.eye(n) + 0.01 / n
        b = np.ones(n)
        times = {}
        for dev in ("gpu", "cpu"):
            ms.solve(a, b, device=dev)
            samples = []
            for _ in range(3):
                start = time.perf_counter()
                ms.solve(a, b, device=dev)
                samples.append(time.perf_counter() - start)
            times[dev] = min(samples)
        _, info = ms.solve(a, b, return_info=True)
        assert times[info.device] <= 1.15 * min(times.values()), times

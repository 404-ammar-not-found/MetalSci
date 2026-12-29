"""Append hardware-matched samples; compare across native builds without mixing protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import metalsci as ms
from metalsci._capi.pool import accelerator

if __package__:
    from .bench_framework import measure, run
    from .bench_science import workloads as science
    from .fleet import (
        compare,
        histories,
        matching,
        summary,
        validate_results,
    )
    from .fleet import regressions as regressions
else:
    from bench_framework import measure, run
    from bench_science import workloads as science
    from fleet import (
        compare,
        histories,
        matching,
        summary,
        validate_results,
    )
    from fleet import regressions as regressions


def build_configuration():
    cache = Path(ms.library_path()).with_name("CMakeCache.txt")
    if not cache.exists():
        return {
            "source": "installed",
            "label": os.getenv("METALSCI_BUILD_LABEL", "unknown"),
        }
    fields = (
        "CMAKE_BUILD_TYPE",
        "CMAKE_CXX_FLAGS",
        "CMAKE_OBJCXX_FLAGS",
        "CMAKE_INTERPROCEDURAL_OPTIMIZATION",
        "CMAKE_OSX_DEPLOYMENT_TARGET",
        "CMAKE_CXX_COMPILER:",
        "CMAKE_OBJCXX_COMPILER:",
    )
    return dict(
        line.split("=", 1)
        for line in cache.read_text().splitlines()
        if line.startswith(fields) and "=" in line
    )


def environment(reps):
    hardware = json.loads(
        subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType", "-json"]
        )
    )
    gpus = hardware["SPDisplaysDataType"]
    return dict(
        device=ms.device_name(),
        cores=[g.get("sppci_cores") for g in gpus],
        model=subprocess.check_output(
            ["sysctl", "-n", "hw.model"], text=True
        ).strip(),
        os=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        reps=reps,
        protocol="resident-science-v4",
        binding="nanobind" if accelerator is not None else "ctypes",
        build=build_configuration(),
        scheduling={
            k: v
            for k, v in os.environ.items()
            if k.startswith("METALSCI_CHOL_")
        },
        device_override=os.getenv("METALSCI_DEVICE", ""),
        profile=os.getenv("METALSCI_PROFILE", "0"),
    )


def resident_workloads(reps):
    rng = np.random.default_rng(203)
    data = rng.standard_normal((4096, 16), dtype="f")
    x = ms.tensor(data)
    labels = ms.tensor(np.arange(len(data)) % 32)
    signal = ms.fft.FFTPlan(x.shape, (0,))
    matrix = ms.sparse.CSR(
        np.ones(4096), np.arange(4096), np.arange(4097), (4096, 4096)
    )
    eye, rhs = ms.eye(128), ms.ones(128)
    with (
        ms.compile_graph(lambda a: a + 1, x) as first,
        ms.compile_graph(lambda a: a * 2, x) as second,
    ):

        def queued():
            a, b = first.submit(), second.submit()
            return a.wait(), b.wait()

        calls = {
            "rk4-native": lambda: ms.integrate.rk4_autonomous(
                lambda u: -u, rhs, 0, 1, steps=8
            ),
            "spd-corrected": lambda: ms.linalg.solve_spd(
                eye, rhs, parallel=True
            ),
            "fft-batch": lambda: signal.execute(x),
            "sparse-product": lambda: matrix @ x,
            "segment-tiled": lambda: ms.segment_sum(
                x, labels, segments=32, tiled=True
            ),
            "queued": queued,
            "emeans-resident": lambda: ms.emeans(
                data, 16, batch_size=512, epochs=2, device="resident", seed=0
            ),
        }
        results = measure(calls, reps)
        ms.testing.assert_close(
            calls["rk4-native"](), np.full(128, 1 / np.e), rtol=4e-6, atol=0
        )
        ms.testing.assert_same_bits(calls["spd-corrected"](), rhs)
        ms.testing.assert_same_bits(calls["sparse-product"](), x)
        for actual, expected in zip(queued(), (data + 1, data * 2)):
            ms.testing.assert_same_bits(actual, expected)
        expected = data.astype(float).reshape(-1, 32, 16).sum(0)
        ms.testing.assert_close(
            calls["segment-tiled"](), expected, atol=2e-6, rtol=1e-6
        )
        ref = np.fft.fft(data.astype(float), axis=0)
        if np.linalg.norm(
            calls["fft-batch"]().numpy() - ref
        ) > 2e-6 * np.linalg.norm(ref):
            raise AssertionError("FFT error")
        fit = calls["emeans-resident"]()
        distance = np.square(data[:, None] - fit.centers).sum(2).min(1).sum()
        np.testing.assert_allclose(fit.inertia, distance, rtol=1e-6)
        return results


def workloads(reps):
    results = {
        f"{key}/{n}": row
        for n in (32, 512, 2048)
        for key, row in run(n, reps).items()
    }
    x = ms.ones((512, 512))
    with ms.compile_graph(lambda a: ((a + a) * a).sum(1), x) as g:
        results.update(measure({"compiled/512": g.execute}, reps))
        ms.testing.assert_same_bits(g.execute(), np.full(512, 1024, "f"))
    out = ms.empty(1)
    results.update(
        measure(
            {"norm/262144": lambda: ms.linalg.norm(x, parallel=True, out=out)},
            reps,
        )
    )
    ms.testing.assert_same_bits(out, np.array([512], "f"))
    results.update(science(reps))
    results.update(resident_workloads(reps))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        type=Path,
        default=Path.home() / ".metalsci" / "history.jsonl",
    )
    parser.add_argument("--reps", type=int, default=31)
    parser.add_argument(
        "--fail",
        action="store_true",
        help="fail on regressions or missing workloads",
    )
    parser.add_argument(
        "--summary", type=Path, help="append Markdown comparison table"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        action="append",
        default=[],
        help="additional read-only fleet history (repeatable)",
    )
    parser.add_argument(
        "--machine",
        default=os.getenv("METALSCI_MACHINE", ""),
        help="stable non-secret label distinguishing identical machines",
    )
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("use at least three samples")
    records = histories(
        args.baseline + ([args.path] if args.path.exists() else [])
    )
    current = dict(
        time=datetime.now(timezone.utc).isoformat(),
        environment=environment(args.reps),
        version=ms.__version__,
        native=hashlib.sha256(
            Path(ms.library_path()).read_bytes()
        ).hexdigest(),
        revision=subprocess.check_output(
            ["git", "describe", "--always", "--dirty"], text=True
        ).strip(),
        results=workloads(args.reps),
    )
    if args.machine:
        current["environment"]["machine"] = args.machine
    validate_results(current["results"])
    rows = compare(current, records)
    alerts = {
        name: row
        for name, row in rows.items()
        if row.status in ("missing", "regression")
    }
    current["accepted"] = not alerts
    args.path.parent.mkdir(parents=True, exist_ok=True)
    with args.path.open("a") as f:
        f.write(json.dumps(current, allow_nan=False) + "\n")
    count = len(matching(current, records))
    print(args.path, "matching runs:", count)
    if not count:
        print("Cold start: no matching baseline; seeding history.")
    if args.summary:
        with args.summary.open("a") as output:
            print(*summary(rows, count), sep="\n", file=output)
    for key, row in alerts.items():
        if row.status == "missing":
            print(f"missing workload: {key}")
        else:
            print(f"possible regression: {key} {row.change:+.1%}")
    if alerts and args.fail:
        sys.exit(1)


if __name__ == "__main__":
    main()

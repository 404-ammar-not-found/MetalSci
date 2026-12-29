"""Record or compare synchronous matrix paths on the same machine and build."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

import metalsci as ms


if __package__:
    from .._timing import measure
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def run(n, reps):
    rng = np.random.default_rng(0)
    a, b = (rng.standard_normal((n, n), dtype=np.float32) for _ in range(2))
    with (
        ms.DeviceBuffer.from_numpy(a) as x,
        ms.DeviceBuffer.from_numpy(b) as y,
        ms.DeviceBuffer(n * n) as out,
    ):
        calls = {
            "resident": lambda: ms.linalg.matmul_resident_mps(
                x, y, out, n, n, n
            )
        }
        if hasattr(ms.linalg, "matmul_plan"):
            plan = ms.linalg.matmul_plan((n, n, n))
            with (
                ms.tensor(a) as left,
                ms.tensor(b) as right,
                ms.empty((n, n)) as target,
            ):
                calls["planned"] = lambda: plan.execute(
                    left, right, out=target
                )
                rows = measure(calls, reps)
                ref = out.download((n, n))
                np.testing.assert_array_equal(
                    target.numpy().view("u4"), ref.view("u4")
                )
        else:
            rows = measure(calls, reps)
            ref = out.download((n, n))
    rows.update(measure({"cpu": lambda: ms.linalg.matmul_cpu(a, b)}, reps))
    np.testing.assert_allclose(
        ref, ms.linalg.matmul_cpu(a, b), rtol=1e-3, atol=1e-3
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reps", type=int, default=31)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[32, 512, 2048]
    )
    args = parser.parse_args()
    if args.reps < 3 or min(args.sizes) < 1:
        parser.error("use at least three repetitions and positive sizes")
    env = dict(
        protocol="alternating-v1",
        device=ms.device_name(),
        os=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        reps=args.reps,
        sizes=args.sizes,
        native=hashlib.sha256(
            Path(ms.library_path()).read_bytes()
        ).hexdigest(),
    )
    old = {}
    if args.baseline:
        previous = json.loads(args.baseline.read_text())
        if previous["environment"] != env:
            parser.error(
                "baseline hardware, native build, environment or workload differs"
            )
        old = previous["results"]
    rows = {}
    print(env["device"], "median ± MAD (µs); positive change = slower")
    for n in args.sizes:
        for name, row in run(n, args.reps).items():
            key = f"{name}/{n}"
            rows[key] = row
            change = ""
            if key in old:
                change = f"{row['median_us'] / old[key]['median_us'] - 1:+.1%}"
            print(
                f"{key:18} {row['median_us']:9.2f} ± {row['mad_us']:7.2f}  {change}"
            )
    if args.output:
        args.output.write_text(
            json.dumps(dict(environment=env, results=rows), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()

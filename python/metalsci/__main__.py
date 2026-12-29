"""Installed runtime diagnostics and opt-in local schedule profiles."""

import argparse
import json
import platform
from . import scheduling

import numpy as np

from . import __version__, device_name, library_path, memory
from ._capi.pool import accelerator


def info() -> dict:
    return dict(
        version=__version__,
        device=device_name(),
        macos=platform.mac_ver()[0],
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        library=library_path(),
        binding="nanobind" if accelerator else "ctypes",
        memory=memory.stats(),
    )


def calibrate(rows: int, width: int, reps: int, save=None) -> dict:
    policy, reports = scheduling.calibrate(
        rows, width, reps, extended=True, dense=True
    )
    if save is not None:
        policy.save(save)
    return dict(
        device=device_name(),
        operation="std",
        shape=[rows, width],
        reps=reps,
        **reports["std"],
        operations=reports,
        parallel_ops=policy.parallel_ops,
        defaults_changed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="metalsci")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "info", help="report the loaded native library and Metal device"
    )
    bench = commands.add_parser(
        "calibrate", help="measure last-axis statistics schedules"
    )
    bench.add_argument("--rows", type=int, default=1024)
    bench.add_argument("--width", type=int, default=1024)
    bench.add_argument("--reps", type=int, default=31)
    bench.add_argument("--save", help="write an opt-in profile to this path")
    args = parser.parse_args()
    result = (
        info()
        if args.command == "info"
        else calibrate(args.rows, args.width, args.reps, args.save)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

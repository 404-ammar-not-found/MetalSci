"""Opt-in, exact-environment scheduling for last-axis statistics."""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from operator import index
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ._capi import device_name, library_path
from ._capi.pool import accelerator
from ._core.creation import tensor
from ._core.indexing import segment_sum
from ._core.reductions import mean, sum_axis
from ._core.scientific import squared_sum, std, variance
from ._core.tensor import Tensor
from ._dispatch.dense import norm, solve_triangular
from ._dispatch.timing import compare_schedules as _measure

__all__ = ("Schedule", "calibrate", "ScheduleSet")


def _norm(x, axis, *, parallel, out):
    return norm(x, parallel=parallel, out=out)


_REFERENCE: Mapping[str, Callable[..., np.ndarray]] = MappingProxyType(
    {
        "std": np.std,
        "mean": np.mean,
        "variance": np.var,
        "sum": np.sum,
        "squared_sum": lambda x, axis, dtype: np.sum(
            x.astype(dtype) ** 2, axis=axis
        ),
        "norm": lambda x, axis, dtype: np.array(
            [np.linalg.norm(x.astype(dtype))]
        ),
    }
)
_OPS: Mapping[str, Callable[..., Tensor]] = MappingProxyType(
    {
        "std": std,
        "variance": variance,
        "mean": mean,
        "sum": sum_axis,
        "squared_sum": squared_sum,
        "norm": _norm,
    }
)


@lru_cache(maxsize=1)
def _environment() -> str:
    return "|".join(
        (
            "moments-v1",
            device_name(),
            platform.release(),
            platform.machine(),
            subprocess.check_output(
                ["sysctl", "-n", "hw.model"], text=True
            ).strip(),
            platform.python_version(),
            "nanobind" if accelerator else "ctypes",
            sha256(Path(library_path()).read_bytes()).hexdigest(),
        )
    )


@dataclass(frozen=True)
class Schedule:
    """A measured, serial-by-default policy. Loading a profile never changes global routing."""

    environment: str
    rows: int
    width: int
    parallel_ops: tuple[str, ...]

    def save(self, path: str | Path) -> None:
        """Write this profile to an explicit path."""
        Path(path).write_text(
            json.dumps(vars(self), indent=2) + "\n", encoding="utf8"
        )

    @classmethod
    def load(cls, path: str | Path) -> Schedule:
        """Reject stale builds, devices or invalid schedule metadata."""
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if (
            not isinstance(data, dict)
            or data.get("environment") != _environment()
        ):
            raise ValueError("incompatible calibration environment")
        rows, width, ops = (
            data.get(k) for k in ("rows", "width", "parallel_ops")
        )
        if (
            type(rows) is not int
            or type(width) is not int
            or min(rows, width) < 1
            or rows * width >= 2**32
            or not isinstance(ops, list)
            or any(
                not isinstance(k, str)
                or (
                    k not in _OPS
                    and k not in ("triangular", "segment256", "lu8")
                )
                for k in ops
            )
        ):
            raise ValueError("invalid schedule metadata")
        return cls(_environment(), rows, width, tuple(ops))

    def triangular(
        self, a: Tensor, b: Tensor, *, out: Tensor | None = None
    ) -> Tensor:
        """Apply the lower triangular solve schedule for an exact (order, RHS count)."""
        if (
            not isinstance(a, Tensor)
            or not isinstance(b, Tensor)
            or b.ndim != 2
        ):
            raise TypeError("expected dense matrix operands")
        return solve_triangular(
            a, b, parallel=self.parallel("triangular", b.shape), out=out
        )

    def segment_sum(
        self,
        values: Tensor,
        ids: Tensor,
        segments: int,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Use a measured tiled schedule only for 256 groups and the calibrated value shape."""
        tiled = segments == 256 and self.parallel("segment256", values.shape)
        return segment_sum(values, ids, segments, tiled=tiled, out=out)

    def lu(self, a: Tensor, *, out: Tensor | None = None):
        """Apply an exact batch/order LU calibration, otherwise use panel width 16."""
        from .linalg import batched_lu

        if not isinstance(a, Tensor) or a.ndim not in (2, 3):
            raise TypeError("expected a matrix or matrix batch")
        key = (1 if a.ndim == 2 else a.shape[0], a.shape[-1])
        return batched_lu(
            a, panel=8 if self.parallel("lu8", key) else 16, out=out
        )

    def parallel(self, operation: str, shape: tuple[int, ...]) -> bool:
        """Require exact shape and environment; unmatched requests stay serial."""
        return (
            self.environment == _environment()
            and shape == (self.rows, self.width)
            and operation in self.parallel_ops
        )

    def apply(
        self, operation: str, x: Tensor, *, out: Tensor | None = None
    ) -> Tensor:
        """Apply a calibrated last-axis statistic or whole-matrix Frobenius norm."""
        if operation not in _OPS or not isinstance(x, Tensor):
            raise TypeError(
                "expected a supported reduction and a float32 Tensor"
            )
        return _OPS[operation](
            x, -1, parallel=self.parallel(operation, x.shape), out=out
        )


class ScheduleSet:
    """Read-only routing over a directory of profiles from multiple devices and shapes."""

    def __init__(self, directory: str | Path):
        self._profiles: dict[tuple[int, ...], Schedule] = {}
        folder = Path(directory)
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        for path in sorted(folder.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf8"))
            if (
                not isinstance(data, dict)
                or data.get("environment") != _environment()
            ):
                continue
            profile = Schedule.load(path)
            key = (profile.rows, profile.width)
            if key in self._profiles:
                raise ValueError(f"duplicate calibration for {key}")
            self._profiles[key] = profile

    def apply(
        self, operation: str, x: Tensor, *, out: Tensor | None = None
    ) -> Tensor:
        """Use an exact local match, otherwise the serial schedule."""
        if not isinstance(x, Tensor) or operation not in _OPS:
            raise TypeError(
                "expected a supported reduction and a float32 Tensor"
            )
        profile = self._profiles.get(x.shape)
        if profile is None:
            return _OPS[operation](x, -1, parallel=False, out=out)
        return profile.apply(operation, x, out=out)

    def lu(self, a: Tensor, *, out: Tensor | None = None):
        """Use a calibrated LU panel only for the exact batch and order."""
        from .linalg import batched_lu

        if not isinstance(a, Tensor) or a.ndim not in (2, 3):
            raise TypeError("expected a matrix or matrix batch")
        profile = self._profiles.get(
            (1 if a.ndim == 2 else a.shape[0], a.shape[-1])
        )
        return profile.lu(a, out=out) if profile else batched_lu(a, out=out)

    def segment_sum(
        self,
        values: Tensor,
        ids: Tensor,
        segments: int,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Route independent rows to measured grouping schedules."""
        profile = self._profiles.get(values.shape)
        if profile is None:
            return segment_sum(values, ids, segments, out=out)
        return profile.segment_sum(values, ids, segments, out=out)

    def triangular(
        self, a: Tensor, b: Tensor, *, out: Tensor | None = None
    ) -> Tensor:
        """Route a lower triangular solve using the matching local profile."""
        if (
            not isinstance(a, Tensor)
            or not isinstance(b, Tensor)
            or b.ndim != 2
        ):
            raise TypeError("expected dense matrix operands")
        profile = self._profiles.get(b.shape)
        if profile is None:
            return solve_triangular(a, b, out=out)
        return profile.triangular(a, b, out=out)


def _calibrate_lu(rows, width, reps):
    from .linalg import batched_lu

    matrices = np.random.default_rng(45).standard_normal(
        (rows, width, width), dtype=np.float32
    )
    matrices += np.eye(width, dtype=np.float32) * np.sqrt(width) * 2
    with tensor(matrices) as batch, Tensor(batch.shape) as factors:

        def factor(small):
            return batched_lu(batch, panel=8 if small else 16, out=factors)

        baseline, piv = factor(False)
        packed, perm = baseline.numpy(), piv.numpy()
        alternative_lu, other_perm = factor(True)
        np.testing.assert_array_equal(
            packed.view("u4"), alternative_lu.numpy().view("u4")
        )
        np.testing.assert_array_equal(perm, other_perm.numpy())
        approx = (np.tril(packed, -1) + np.eye(width)) @ np.triu(packed)
        expected_lu = np.take_along_axis(matrices, perm[..., None], axis=1)
        np.testing.assert_allclose(approx, expected_lu, rtol=2e-5, atol=2e-5)
        error = float(np.max(np.abs(approx - expected_lu)))
        choose, times, mad = _measure(factor, "panel8", reps)
        for metrics in (times, mad):
            metrics["panel16"] = metrics.pop("serial")
        return choose, dict(
            median_us=times,
            mad_us=mad,
            max_abs_error=dict(panel8=error, panel16=error),
        )


def _calibrate_grouped(x, host, reps):
    rows, width = host.shape
    labels = np.random.default_rng(44).integers(0, 256, rows)
    reference = np.zeros((256, width), dtype=np.float64)
    np.add.at(reference, labels, host)
    with tensor(labels) as ids, Tensor(reference.shape) as groups:

        def group(tiled):
            return segment_sum(x, ids, 256, tiled=tiled, out=groups)

        serial = group(False).numpy()
        tiled = group(True).numpy()
        np.testing.assert_array_equal(serial.view("u4"), tiled.view("u4"))
        np.testing.assert_allclose(serial, reference, atol=2e-5, rtol=2e-5)
        error = float(np.max(np.abs(serial - reference)))
        choose, times, mad = _measure(group, "tiled", reps)
        return choose, dict(
            median_us=times,
            mad_us=mad,
            max_abs_error=dict(serial=error, tiled=error),
        )


def _calibrate_triangular(x, host, reps):
    rows = host.shape[0]
    lower = (
        np.tril(
            np.random.default_rng(43).standard_normal(
                (rows, rows), dtype=np.float32
            ),
            -1,
        )
        / rows
    )
    np.fill_diagonal(lower, 1.0)
    expected = np.linalg.solve(
        lower.astype(np.float64), host.astype(np.float64)
    )
    with tensor(lower) as a, Tensor(x.shape) as solution:

        def solve(p):
            return solve_triangular(a, x, parallel=p, out=solution)

        errors = {}
        for mode in ("serial", "parallel"):
            actual = solve(mode == "parallel").numpy()
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
            errors[mode] = float(np.max(np.abs(actual - expected)))
        choose, times, mad = _measure(solve, "parallel", reps)
        return choose, dict(median_us=times, mad_us=mad, max_abs_error=errors)


def calibrate(
    rows: int,
    width: int,
    reps: int = 31,
    *,
    extended: bool = False,
    dense: bool = False,
    triangular: bool = False,
    grouped: bool = False,
    lu: bool = False,
) -> tuple[Schedule, dict]:
    """Compare warmed, completed schedules with independent float64 references."""
    rows, width, reps = map(index, (rows, width, reps))
    if min(rows, width, reps) < 1 or rows * width >= 2**32:
        raise ValueError(
            "expected positive dimensions and repetitions within indexing limits"
        )
    if lu and (width > 512 or rows * width * width > 2**23):
        raise ValueError(
            "LU calibration requires order <=512 and at most 2**23 elements"
        )
    if grouped and width > 4096:
        raise ValueError("grouping calibration requires width <= 4096")
    if triangular and rows > 2048:
        raise ValueError("triangular calibration is limited to order 2048")
    host = np.random.default_rng(42).standard_normal(
        (rows, width), dtype=np.float32
    )
    reports = {}
    chosen = []
    with (
        tensor(host) as x,
        Tensor((rows,)) as rows_out,
        Tensor((1,)) as scalar_out,
    ):
        for name, fn in _OPS.items():
            if name == "norm" and not dense:
                continue
            out = scalar_out if name == "norm" else rows_out
            if not extended and name in ("sum", "squared_sum"):
                continue
            ref = _REFERENCE[name](host, axis=1, dtype=np.float64)
            alternative = "simd" if name in ("variance", "std") else "tree"
            errors = {}
            for mode in ("serial", alternative):
                actual = fn(
                    x, 1, parallel=mode == alternative, out=out
                ).numpy()
                if name == "sum":
                    bound = (
                        4
                        * np.finfo(np.float32).eps
                        * np.abs(host).sum(axis=1, dtype=np.float64)
                    )
                    if not np.all(np.abs(actual - ref) <= bound):
                        raise ArithmeticError(
                            "sum exceeds input-scaled error bound"
                        )
                else:
                    np.testing.assert_allclose(
                        actual, ref, rtol=2e-5, atol=2e-6
                    )
                errors[mode] = float(np.max(np.abs(actual - ref)))
            choose, times, mad = _measure(
                lambda p, op=fn, dst=out: op(x, 1, parallel=p, out=dst),
                alternative,
                reps,
            )
            if choose:
                chosen.append(name)
            reports[name] = dict(
                median_us=times, mad_us=mad, max_abs_error=errors
            )
        if lu:
            choose, reports["lu"] = _calibrate_lu(rows, width, reps)
            if choose:
                chosen.append("lu8")
        if grouped:
            choose, reports["segment256"] = _calibrate_grouped(x, host, reps)
            if choose:
                chosen.append("segment256")
        if triangular:
            choose, reports["triangular"] = _calibrate_triangular(
                x, host, reps
            )
            if choose:
                chosen.append("triangular")
    return Schedule(_environment(), rows, width, tuple(chosen)), reports

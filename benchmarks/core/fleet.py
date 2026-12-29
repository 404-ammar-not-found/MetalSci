"""Read multiple history JSONL files without importing MetalSci or probing hardware."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median


def matching(current, records):
    return [
        r
        for r in records
        if r.get("accepted", True)
        and r["environment"] == current["environment"]
    ]


@dataclass(frozen=True)
class Comparison:
    baseline_us: float | None
    current_us: float | None
    limit_us: float | None

    @property
    def status(self):
        if self.current_us is None:
            return "missing"
        if self.baseline_us is None:
            return "new"
        return "regression" if self.current_us > self.limit_us else "ok"

    @property
    def change(self):
        if self.current_us is not None and self.baseline_us:
            return self.current_us / self.baseline_us - 1
        return None


def compare(current, records):
    """Compare to the last five accepted runs; no measurement is not a pass."""
    prior = matching(current, records)[-5:]
    names = set(current["results"])
    for record in prior:
        names.update(record["results"])
    rows = {}
    for name in sorted(names):
        row = current["results"].get(name)
        samples = [r["results"][name] for r in prior if name in r["results"]]
        base = median(s["median_us"] for s in samples) if samples else None
        limit = None
        if row and samples:
            noise = max(
                row["mad_us"],
                median(s["mad_us"] for s in samples),
                median(abs(s["median_us"] - base) for s in samples),
            )
            limit = base + max(0.15 * base, 3 * noise)
        rows[name] = Comparison(base, row["median_us"] if row else None, limit)
    return rows


def regressions(current, records):
    """Relative slowdowns only; compare() also identifies missing workloads."""
    return {
        name: row.change
        for name, row in compare(current, records).items()
        if row.status == "regression"
    }


def summary(rows, count):
    def us(value):
        return "—" if value is None else f"{value:.2f}"

    yield "## MetalSci performance"
    yield (
        f"Accepted matching runs: {count}. Baseline window: {min(count, 5)}."
        if count
        else (
            "Cold start: no matching baseline. This run seeds the history; no speed comparison."
        )
    )
    yield ""
    yield "| Workload | Baseline µs | Current µs | Limit µs | Change | Status |"
    yield "|---|---:|---:|---:|---:|---|"
    for name, row in rows.items():
        delta = "—" if row.change is None else f"{row.change:+.1%}"
        yield (
            f"| {name} | {us(row.baseline_us)} | {us(row.current_us)} | "
            f"{us(row.limit_us)} | {delta} | {row.status} |"
        )


def validate_results(results):
    if not isinstance(results, dict) or not results:
        raise ValueError("missing measurements")
    for sample in results.values():
        for key in ("median_us", "mad_us"):
            value = sample[key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError("invalid measurement")
        if not sample["median_us"]:
            raise ValueError("zero timing median")


def histories(paths):
    unique = {}
    for path in paths:
        with path.open() as src:
            for number, line in enumerate(src, 1):
                try:
                    row = json.loads(line)
                    env = row["environment"]
                    if not all(
                        env[k] for k in ("device", "model", "protocol")
                    ):
                        raise ValueError("missing hardware or protocol")
                    if not isinstance(row["time"], str) or not isinstance(
                        row.get("accepted", True), bool
                    ):
                        raise ValueError("bad timestamp or acceptance flag")
                    validate_results(row["results"])
                    unique[json.dumps(row, sort_keys=True)] = row
                except (KeyError, TypeError, ValueError) as err:
                    raise ValueError(
                        f"{path}:{number}: invalid history: {err}"
                    ) from err
    return sorted(unique.values(), key=lambda r: r["time"])


def report(records):
    groups = {}
    for record in records:
        key = json.dumps(record["environment"], sort_keys=True)
        groups.setdefault(key, []).append(record)
    for rows in groups.values():
        accepted = matching(rows[-1], rows)
        samples = accepted[-5:]
        names = sorted({k for r in samples for k in r["results"]})
        yield dict(
            environment=rows[-1]["environment"],
            accepted=len(accepted),
            rejected=len(rows) - len(accepted),
            latest=rows[-1]["time"],
            latest_accepted=rows[-1].get("accepted", True),
            baseline_us={
                name: median(
                    r["results"][name]["median_us"]
                    for r in samples
                    if name in r["results"]
                )
                for name in names
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for group in report(histories(args.files)):
        print(json.dumps(group, sort_keys=True))

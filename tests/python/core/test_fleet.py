import json

import pytest
from benchmarks.core.fleet import (
    compare,
    histories,
    regressions,
    report,
    summary,
)


def test_separate_histories(tmp_path):
    def sample(device, time, us, accepted=True):
        return dict(
            time=time,
            environment=dict(device=device, model="fixture", protocol="test"),
            accepted=accepted,
            results={"example": dict(median_us=us, mad_us=1)},
        )

    a, b = tmp_path / "first", tmp_path / "second"
    first = sample("A", "01", 100)
    second = sample("B", "02", 200)
    rejected = sample("A", "03", 300, False)
    a.write_text(json.dumps(first) + "\n" + json.dumps(second))
    b.write_text(json.dumps(rejected) + "\n" + json.dumps(first))
    records = histories([b, a])
    assert records == [first, second, rejected]
    groups = list(report(records))
    assert [g["baseline_us"]["example"] for g in groups] == [100, 200]
    assert groups[0]["rejected"] == 1
    assert regressions(sample("A", "04", 130), records)
    assert not regressions(sample("B", "04", 130), records)
    assert not regressions(sample("C", "04", 130), records)
    b.write_text("{")
    with pytest.raises(ValueError, match="second:1"):
        histories([a, b])


def run(us, mad=1, machine="lab", accepted=True):
    return dict(
        environment={"machine": machine},
        accepted=accepted,
        results={"norm": dict(median_us=us, mad_us=mad)},
    )


@pytest.mark.parametrize(
    "value,noise,status",
    [
        (115, 1, "ok"),
        (116, 1, "regression"),
        (130, 10, "ok"),
        (131, 10, "regression"),
    ],
)
def test_thresholds(value, noise, status):
    row = compare(run(value, noise), [run(100)])["norm"]
    assert row.status == status
    assert row.limit_us == max(115, 100 + 3 * noise)


def test_history_window_and_noise():
    prior = [run(500)] * 5 + [run(100)] * 5 + [run(500, accepted=False)] * 5
    assert regressions(run(150), prior) == {"norm": 0.5}
    assert not regressions(run(150), [run(100, 20)])
    assert not regressions(run(150), [run(80), run(100), run(120)])


def test_coverage_and_summary():
    current = run(150)
    current["results"]["new"] = dict(median_us=10, mad_us=0)
    cold = compare(current, [run(100, machine="other")])
    assert all(row.status == "new" for row in cold.values())
    assert "Cold start" in "\n".join(summary(cold, 0))
    old = run(100)
    old["results"]["removed"] = dict(median_us=123, mad_us=5)
    rows = compare(current, [old])
    assert rows["removed"].status == "missing"
    assert rows["new"].status == "new"
    assert rows["norm"].status == "regression"
    assert "| norm | 100.00 | 150.00 | 115.00 | +50.0% | regression |" in list(
        summary(rows, 1)
    )


@pytest.mark.parametrize(
    "value", [True, 0, -1, float("inf"), float("nan"), "fast"]
)
def test_invalid_measurement(tmp_path, value):
    path = tmp_path / "history.jsonl"
    row = run(value)
    row.update(
        time="01", environment=dict(device="GPU", model="test", protocol="v1")
    )
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match=r"history\.jsonl:1"):
        histories([path])

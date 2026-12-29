import numpy as np
import pytest

import metalsci as ms
from metalsci.testing import assert_same_bits


def test_compile_last_use(monkeypatch):
    def expression(x, y):
        p = x @ y
        a = p + 2
        b = a * a
        return ((b - 1) + p).sum(1)

    x, y = ms.ones((5, 5)), ms.eye(5)
    with ms.compile_graph(expression, x, y) as graph:
        # p stays live through the branch. a and b cannot share because a is
        # read twice at b's definition. The remaining two temporaries reuse slots.
        assert graph.scratch_bytes == 3 * 5 * 5 * 4
        for value in [2, 5]:
            ms.mul(ms.ones(x.shape), value, out=x)
            expected = expression(x, y)
            with monkeypatch.context() as patch:
                for name in (
                    "metal_buffer_upload",
                    "metal_buffer_alloc",
                    "metal_buffer_download",
                ):
                    patch.setattr(
                        ms._capi.lib,
                        name,
                        lambda *_: pytest.fail("unexpected buffer ABI call"),
                    )
                result = graph.execute()
            assert_same_bits(result, expected)
        y.close()
        with pytest.raises(ms.errors.ClosedTensorError):
            graph.execute()
    assert graph.scratch_bytes == 0
    assert_same_bits(result, expected)


def test_compile_controls():
    x = ms.ones((3, 4))
    with pytest.raises(TypeError):
        ms.compile_graph(lambda a: a if a else -a, x)
    with pytest.raises(TypeError):
        ms.compile_graph(lambda a: a, x)
    bias = ms.tensor([1, 2, 3, 4])
    with ms.compile_graph(
        lambda a, b: (-(a + b) / 2).mean(-1, keepdims=True), x, bias
    ) as graph:
        assert_same_bits(graph.execute(), np.full((3, 1), -1.75, "f"))
        with pytest.raises(RuntimeError):
            graph.pointwise("neg", x, out=ms.empty(x.shape))


def test_direct_strides(monkeypatch):
    a = np.arange(165, dtype="f").reshape(3, 5, 11)
    v = ms.tensor(a)[::-1, 1:, ::-2].permute(2, 0, 1)
    ref = a[::-1, 1:, ::-2].transpose(2, 0, 1)
    rhs = ms.ones(v.shape)
    out, total = ms.empty(v.shape), ms.empty((6, 4))
    with monkeypatch.context() as patch:
        patch.setattr(
            ms.StridedView, "contiguous", lambda *_: pytest.fail("gather")
        )
        patch.setattr(
            ms._capi.lib,
            "metal_buffer_alloc",
            lambda *_: pytest.fail("allocation"),
        )
        assert ms.sub(v, rhs, out=out) is out
        assert v.sum(1, out=total) is total
    assert_same_bits(out, ref - 1)
    assert_same_bits(total, ref.sum(1))
    assert_same_bits(v.mean(-1), ref.mean(-1))
    assert_same_bits(ms.neg(v), -ref)
    assert_same_bits(v * 3, ref * 3)
    with pytest.raises(ms.errors.ShapeError):
        v.sum(4)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_manipulation(axis):
    a = np.arange(2 * 4 * 6, dtype="f").reshape(2, 4, 6)
    x = ms.tensor(a)
    assert_same_bits(ms.stack([x, -x], axis), np.stack([a, -a], axis))
    assert_same_bits(
        ms.concatenate([x, x], axis), np.concatenate([a, a], axis)
    )
    assert_same_bits(
        ms.take(x, [1, 0, -1, 0], axis), np.take(a, [1, 0, -1, 0], axis)
    )
    widths = [(1, 0), (2, 1), (0, 2)]
    assert_same_bits(
        ms.pad(x, widths, value=-2), np.pad(a, widths, constant_values=-2)
    )
    parts = ms.split(x, 2, axis)
    x.close()
    for got, ref in zip(parts, np.split(a, 2, axis), strict=True):
        assert_same_bits(got.numpy(), ref)


def test_invalid_layouts():
    a = ms.ones((2, 3))
    with pytest.raises(ms.errors.ShapeError):
        ms.split(a, 2, axis=1)
    with pytest.raises(ms.errors.ShapeError):
        ms.concatenate([a, ms.ones((2, 4))])
    with pytest.raises(IndexError):
        ms.take(a, [-3])
    with pytest.raises(ms.errors.ShapeError):
        ms.pad(a, [(0, 0), (1, -1)])


def test_history_gate(tmp_path, monkeypatch):
    import sys

    from benchmarks.core import history

    path = tmp_path / "runs.jsonl"
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "history.py",
            "--path",
            str(path),
            "--fail",
            "--summary",
            str(summary),
        ],
    )
    monkeypatch.setattr(
        history,
        "environment",
        lambda reps: dict(device="GPU", model="lab", protocol="v1"),
    )
    samples = iter(
        [
            {"norm": 100, "sum": 20},
            {"norm": 150, "sum": 20},
            {"norm": 100},
            {"norm": 100, "sum": 20},
        ]
    )
    monkeypatch.setattr(
        history,
        "workloads",
        lambda reps: {
            name: dict(median_us=value, mad_us=1)
            for name, value in next(samples).items()
        },
    )
    history.main()
    for _ in range(2):
        with pytest.raises(SystemExit) as failure:
            history.main()
        assert failure.value.code == 1
    history.main()
    records = history.histories([path])
    assert [r["accepted"] for r in records] == [True, False, False, True]
    assert len(history.matching(records[-1], records)) == 2
    report = summary.read_text()
    assert (
        "Cold start" in report
        and "+50.0% | regression" in report
        and "| missing |" in report
    )


def test_perf_history_control():
    from benchmarks.core.history import regressions

    def record(device, time, mad=1):
        return dict(
            environment={"device": device},
            results={"norm": {"median_us": time, "mad_us": mad}},
        )

    history = [record("other", 1), record("same", 100)]
    assert not regressions(record("same", 110), history)
    assert not regressions(record("new", 200), history)
    assert not regressions(record("same", 150, 20), history)
    assert regressions(record("same", 150), history) == {"norm": 0.5}

import concurrent.futures

import numpy as np
import pytest

import metalsci as ms
from metalsci._capi import planning
from metalsci._capi import tensor as native
from metalsci.errors import ShapeError


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_axis_programs(axis):
    data = np.random.default_rng(14).normal(size=(5, 7, 3)).astype("f")
    x = ms.tensor(data)
    reference = ms.squared_sum(x - ms.mean(x, axis, keepdims=True), axis) / (
        x.shape[axis] - 1
    )
    ms.testing.assert_same_bits(ms.variance(x, axis, ddof=1), reference)
    left = (slice(None),) * (axis % 3)
    expected = (
        ms.sum_axis(
            x[left + (slice(None, -1),)] * 0.5
            + x[left + (slice(1, None),)] * 0.5,
            axis,
        )
        * -0.3
    )
    ms.testing.assert_same_bits(ms.trapezoid(x, dx=-0.3, axis=axis), expected)
    data[0, :2, 0] = np.nan
    data[2] = 0
    for fn, ref in ((ms.argmin, np.argmin), (ms.argmax, np.argmax)):
        target = ref(data, axis, keepdims=True)
        out = ms.empty(target.shape)
        assert fn(ms.tensor(data), axis, keepdims=True, out=out) is out
        np.testing.assert_array_equal(out.numpy(), target)


def test_interp_table_limits_and_operand_order():
    q = ms.tensor([[-3.0, 0.5], [1.25, 9.0]])
    out = ms.empty(q.shape)
    with ms.Graph() as graph:
        for shape in ((1, 3), (2**24 + 1,)):
            with ms.empty(shape) as invalid:
                with pytest.raises(
                    ShapeError, match="expected a vector with at most"
                ):
                    ms.interp(q, invalid)
                with pytest.raises(
                    ShapeError, match="expected a vector with at most"
                ):
                    graph.interp(q, invalid, out=out)
            assert graph.node_count == 0
        table = ms.tensor([1.0, 3.0, 11.0])
        expected = np.array([[1.0, 2.0], [5.0, 11.0]], dtype="f")
        ms.testing.assert_same_bits(ms.interp(q, table), expected)
        graph.interp(q, table, out=out)
        ms.testing.assert_same_bits(graph.execute(), expected)
    with ms.zeros(2**24) as largest, ms.Graph() as graph:
        graph.interp(q, largest, out=out)
        ms.testing.assert_same_bits(graph.execute(), ms.interp(q, largest))


def test_unsorted_groups():
    ids = ms.tensor([2, 1, 2, -1, 2, 3, 1.5, np.nan])
    a = ms.tensor([2**25, 4, 1, 9, -(2**25), 5, 99, 32])
    np.testing.assert_array_equal(ms.histogram(ids, 3).numpy(), [0, 1, 3])
    np.testing.assert_array_equal(
        ms.histogram(ids, 3, weights=a).numpy(), [0, 4, 1]
    )
    rows = ms.stack([a, a * 2], axis=1)
    out = ms.ones((3, 2))
    assert ms.scatter_add(ids, rows, 3, out=out) is out
    np.testing.assert_array_equal(out.numpy(), [[0, 0], [4, 8], [1, 2]])
    ms.testing.assert_same_bits(out, ms.segment_sum(rows, ids, 3))
    with pytest.raises(ShapeError):
        ms.segment_sum(rows, ids, 8, out=rows)
    with pytest.raises(ShapeError):
        ms.histogram(ids, 4, weights=rows)
    with pytest.raises(ShapeError):
        ms.histogram(ids, 0)


def test_native_ownership_and_slots():
    assert planning.slots(
        [(4, -1, -1), (4, 0, 0), (4, 1, -1), (4, 2, -1)]
    ) == [0, 1, 0, 3]
    with pytest.raises(ShapeError):
        planning.slots([(2, 0, -1)])
    with ms.MemoryPool(16) as pool:
        x, out = ms.ones(4), ms.empty(4)
        plan = planning.Plan(
            [native.node(6, x._buffer(), None, out._buffer())]
        )
        x.close()
        assert pool.cached_bytes == 0
        plan.run()
        np.testing.assert_array_equal(out.numpy(), -np.ones(4))
        del plan
        assert pool.cached_bytes == 16


def test_scientific_graph():
    a = ms.tensor(np.arange(24).reshape(2, 3, 4))
    table = ms.tensor([2, 4, 8, 16])
    with ms.Graph() as plan:
        v = plan.variance(a, -1, out=ms.empty((2, 3)))
        t = plan.trapezoid(v, dx=0.5, out=ms.empty(2))
        result = plan.interp(t, table, out=ms.empty(2))
        for _ in range(3):
            assert plan.execute() is result
            ms.testing.assert_same_bits(
                result,
                ms.interp(ms.trapezoid(ms.variance(a, -1), dx=0.5), table),
            )


def test_workspace_concurrent_reuse():
    def solve(i):
        x = ms.full(32, i)
        ms.testing.assert_same_bits(ms.linalg.solve_spd(ms.eye(32), x), x)
        spectrum = ms.fft.fft(x).numpy()
        np.testing.assert_array_equal(spectrum[0], [32 * i, 0])

    before = planning.workspace_stat(1)
    with concurrent.futures.ThreadPoolExecutor(4) as workers:
        list(workers.map(solve, range(1, 21)))
    assert planning.workspace_stat(1) > before
    assert planning.workspace_stat(0) <= 64 << 20

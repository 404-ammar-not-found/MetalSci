import gc

import numpy as np
import pytest

import metalsci as ms


def test_rebind_event_lifetime():
    x = ms.ones((4, 5))
    a = ms.compile_graph(lambda u: abs(-u), x)
    assert a.node_count == 1
    out = a.execute()
    b = ms.compile_graph(lambda u: u * 3, out)
    with ms.MemoryPool(1024):
        other = ms.full(x.shape, -7)
        first = a.submit(other)
        other.close()
        with pytest.raises(RuntimeError, match="previous"):
            a.execute()
        second = b.submit(after=first)
        a.close()
        del first
        gc.collect()
        ms.zeros(x.shape)
        np.testing.assert_array_equal(second.wait().numpy(), 21)
        np.testing.assert_array_equal(second.wait().numpy(), 21)
        assert b.execute().sum() == 420


def test_rebind_validation_and_restore():
    x, y = ms.ones(4), ms.full(4, 2)
    plan = ms.compile_graph(lambda a, b: a - b, x, y)
    assert plan.execute(y, x).sum() == 4
    result = plan.execute()
    assert result.sum() == -4
    for args in ((x,), (result, y), (x.reshape(2, 2), y)):
        with pytest.raises(ms.errors.ShapeError):
            plan.execute(*args)
    shared = ms.compile_graph(lambda a, b: a + b, x, x)
    assert shared.execute(x, y).sum() == 12
    assert shared.submit(y, x).wait().sum() == 12
    assert shared.execute().sum() == 8
    assert shared.execute(y, y).sum() == 16
    with pytest.raises(TypeError):
        plan.submit(after=x)


def test_optimizer_keeps_multiple_consumers_and_explicit_writes():
    x = ms.tensor([-1.0, 0.0, -0.0, 4.0])

    def fn(a):
        neg = -a
        return abs(neg) + neg

    g = ms.compile_graph(fn, x)
    assert g.node_count == 3
    ms.testing.assert_same_bits(g.execute(), fn(x))
    with ms.Graph() as explicit:
        side = explicit.pointwise("neg", x, out=ms.empty(4))
        explicit.pointwise("abs", side, out=ms.empty(4))
        explicit.execute()
        assert explicit.node_count == 2
        ms.testing.assert_same_bits(side, -x)


@pytest.mark.parametrize("fn", [lambda x: x.T @ x, lambda x: x @ x.T])
def test_layout_propagation(fn):
    a = np.arange(15, dtype="f").reshape(3, 5)
    x = ms.tensor(a)
    g = ms.compile_graph(fn, x)
    plain = ms.compile_graph(fn, x, optimize=False)
    assert (g.node_count, plain.node_count) == (1, 2)
    assert g.scratch_bytes == 0 and plain.scratch_bytes == a.nbytes
    ms.testing.assert_same_bits(g.execute(), plain.execute())
    ms.testing.assert_same_bits(g.execute(x * 2), fn(a * 2))


@pytest.mark.parametrize("n,k", [(1, 1), (257, 5), (4129, 509), (16385, 64)])
def test_tiled_groups(n, k):
    rng = np.random.default_rng(33)
    ids = rng.integers(-2, k + 2, n).astype("f")
    if n > 8:
        ids[:5] = [np.nan, np.inf, -1.0, 1.5, -0.0]
    labels = ms.tensor(ids)
    values = ms.tensor(rng.normal(size=(n, 7)))
    for op, args in [
        (ms.segment_sum, (values, labels, k)),
        (ms.scatter_add, (labels, values, k)),
        (ms.histogram, (labels, k)),
    ]:
        ms.testing.assert_same_bits(op(*args, tiled=True), op(*args))
    ref = np.zeros((k, 7), dtype=np.float64)
    good = (ids >= 0) & (ids < k) & (ids == np.floor(ids))
    np.add.at(ref, ids[good].astype(int), values.numpy()[good])
    ms.testing.assert_close(
        ms.segment_sum(values, labels, k, tiled=True),
        ref,
        rtol=1e-6,
        atol=1e-5,
    )

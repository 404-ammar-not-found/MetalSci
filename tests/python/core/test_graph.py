"""Cross-encoder dependencies, cache lifetimes and numerical controls."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import metalsci as ms
from metalsci._capi import tensor as native
from metalsci.testing import assert_close, assert_same_bits


def test_mixed_graph(monkeypatch):
    rng = np.random.default_rng(5)
    x, w, bias = (
        ms.tensor(rng.standard_normal(shape))
        for shape in [(17, 9), (9, 7), (7,)]
    )
    tmp, y, z, out = (
        ms.empty(x.shape),
        ms.empty((17, 7)),
        ms.empty((17, 7)),
        ms.empty(17),
    )
    with ms.Graph() as g:
        g.pointwise("neg", x, out=tmp)
        g.matmul(tmp, w, out=y)
        g.pointwise("sub", y, bias, out=z)
        g.reduce(z, -1, square=True, parallel=True, out=out)
        for value in (1.0, -3.0):
            ms.mul(ms.ones(7), value, out=bias)
            ref = (-x @ w) - bias
            expected = (ref * ref).sum(1, parallel=True)
            with monkeypatch.context() as patch:
                for name in (
                    "metal_buffer_alloc",
                    "metal_buffer_upload",
                    "metal_buffer_download",
                ):
                    patch.setattr(
                        ms._capi.lib,
                        name,
                        lambda *_: pytest.fail("buffer ABI call"),
                    )
                assert g.execute() is out
            assert_same_bits(out, expected)
        with pytest.raises(RuntimeError):
            g.pointwise("neg", x, out=tmp)
        bias.close()
        with pytest.raises(ms.errors.ClosedTensorError):
            g.execute()
    with pytest.raises(ms.errors.ClosedTensorError):
        g.execute()


def test_graph_guards_and_discard():
    x, y = ms.ones((3, 3)), ms.zeros((3, 3))
    g = ms.Graph()
    with pytest.raises(ValueError):
        g.execute()
    with pytest.raises(ms.errors.ShapeError):
        g.matmul(x, x, out=x.reshape(3, 3))
    with pytest.raises(ms.errors.ShapeError):
        g.reduce(x, 2, out=y)
    with pytest.raises(ValueError):
        g.pointwise("mul", x, out=y)
    a, b = x._buffer(), y._buffer()
    cmds = (native.Node * 2)(
        native.node(10, a, a, b, left=(3, 3, 3)),
        native.node(13, a, None, b, rank=1, left=(9,), right=(-1,)),
    )
    with pytest.raises(ms.errors.ExecutionError):
        native.graph(cmds)
    assert_same_bits(y, np.zeros(y.shape, "f"))


@pytest.mark.parametrize("axis", [-1, 0, 1])
def test_parallel_fusion(axis):
    a = np.random.default_rng(42).normal(size=(9, 257, 7)).astype("f")
    x = ms.tensor(a)
    for parallel in [True, False]:
        fused = ms.squared_sum(
            x, axis, keepdims=True, average=True, parallel=parallel
        )
        assert_same_bits(
            fused, (x * x).mean(axis, keepdims=True, parallel=parallel)
        )
        assert_close(
            fused,
            np.mean(a.astype(float) ** 2, axis, keepdims=True),
            rtol=2e-7,
            atol=0,
        )
    bad = np.tile(np.array([1e8, 1, -1e8], "f"), 8192)
    assert np.sum(bad) != 8192
    assert_same_bits(
        ms.tensor(bad).sum(0, parallel=True), np.array([8192], "f")
    )


def test_view_lifetimes_and_bounds(monkeypatch):
    a = np.arange(105, dtype="f").reshape(3, 5, 7)
    x = ms.tensor(a)
    with monkeypatch.context() as patch:
        patch.setattr(
            ms._capi.lib,
            "metal_buffer_alloc",
            lambda *_: pytest.fail("allocation"),
        )
        v = x[::-1, ::2, -1].T
        w = x.permute(-1, 0, 1)[1:6:2, 0, ::-1]
    with pytest.raises(ms.errors.ShapeError):
        x.view().contiguous(out=x)
    with pytest.raises(ms.errors.ShapeError):
        x.permute(1, 1, 2)
    with pytest.raises(IndexError):
        x[3]
    with pytest.raises(ms.errors.ShapeError):
        x[:0]
    with pytest.raises(TypeError):
        np.asarray(v)
    x.close()
    assert_same_bits(v.numpy(), a[::-1, ::2, -1].T)
    v.close()
    assert_same_bits(w.contiguous(), a.transpose(2, 0, 1)[1:6:2, 0, ::-1])
    with pytest.raises(ms.errors.ClosedTensorError):
        v.contiguous()


def test_pool_buffer_and_selection_lifetimes():
    with ms.MemoryPool(128) as pool:
        for size in (0, -1, 2**62):
            with pytest.raises(ValueError, match="invalid buffer size"):
                pool._take(size)
        source = ms.tensor(np.arange(6, dtype="f"))
    selected = source[[5, 2]]
    source.close()
    assert_same_bits(selected, np.array([5, 2], dtype="f"))
    selected.close()
    selected.close()


def test_pool_lease_and_cap():
    with ms.MemoryPool(64) as pool:
        x = ms.ones(16)
        v = x[::-1]
        x.close()
        assert pool.cached_bytes == 0
        y = ms.zeros(16)
        assert pool.hits == 0
        assert_same_bits(v.numpy(), np.ones(16, "f"))
        v.close()
        y.close()
        assert pool.cached_bytes == 64
        live = ms.ones(16)
        assert pool.hits == 1
        ms.empty(17).close()
        assert pool.cached_bytes == 0
    assert_same_bits(live, np.ones(16, "f"))
    live.close()
    assert pool.cached_bytes == 0


def test_concurrent_graphs():
    def run(i):
        with ms.MemoryPool(4096), ms.Graph() as g:
            x = ms.full((9, 9), i)
            g.matmul(x, ms.eye(9), out=ms.empty(x.shape))
            return g.execute().numpy()

    with ThreadPoolExecutor(4) as threads:
        for i, result in enumerate(threads.map(run, range(12))):
            np.testing.assert_array_equal(result, i)

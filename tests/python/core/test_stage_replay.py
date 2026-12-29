"""Cross-shape replay, typed leases, destination reuse and mutation order."""

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize(
    "dtype", [ms.float32, ms.float16, ms.bfloat16, ms.int32, ms.int64]
)
def test_native_stages(dtype):
    @ms.compile_pointwise(dag=True, broadcast=True)
    def f(x, scale):
        b = x * scale
        y = b + b
        for _ in range(42):
            y = y + b
        return y - b

    for dims in [(7, 4), (2, 3, 5), (7, 4)]:
        x = ms.full(dims, 2, dtype=dtype)
        s = ms.ones(dims[-1], dtype=dtype)
        z = ms.empty(dims, dtype=dtype)
        assert f(x, s, out=z) is z
        hits = ms.memory.stats()["workspace_hits"]
        np.testing.assert_array_equal(f(x, s).numpy(), np.full(dims, 86))
        assert ms.memory.stats()["workspace_hits"] > hits
        with pytest.raises(ms.errors.ShapeError):
            f(x, s, out=x)
        np.testing.assert_array_equal(z.numpy(), np.full(dims, 86))
    assert f.cache_info().misses == 1


def test_native_layout_contract():
    from metalsci._capi.planning import Expression, Stages

    with pytest.raises(ValueError, match="word"):
        Expression(1, [0], [])
    expr = Expression(1, [0], [0])
    with pytest.raises(ValueError, match="operand count"):
        Stages(1, [(expr, [-1] * 9)])
    stages = Stages(1, [(expr, [-1])])
    x, out = ms.ones(2), ms.empty((3, 2))
    for program in (expr, stages):
        for layouts in ((), ((1, 1, 2),), ((2,), (2,))):
            with pytest.raises(ms.errors.ShapeError, match="layouts"):
                program.run([x._buffer()], out._buffer(), out.shape, layouts)
        program.run([x._buffer()], out._buffer(), out.shape, (x.shape,))
        np.testing.assert_array_equal(out.numpy(), np.ones(out.shape))


def test_trace_ranks_and_outputs():
    seen = []

    @ms.compile(dynamic="ranks", maxsize=4)
    def f(x):
        seen.append(True)
        return (x + 1).mean(-1)

    for shape in ((2, 3), (2, 3, 4), (4, 5), (4, 5, 6)):
        out = ms.empty(shape[:-1])
        assert f(ms.ones(shape), out=out) is out
        np.testing.assert_array_equal(out.numpy(), np.full(shape[:-1], 2))
    assert len(seen) == 2
    f.cache_clear()
    x = ms.ones((2, 1))
    with pytest.raises(ms.errors.ShapeError):
        f(x, out=x.reshape(2))


def test_long_views_and_graph():
    host = np.arange(48, dtype="i8").reshape(4, 3, 4) + 2**50
    x = ms.tensor(host, dtype=ms.int64)
    view = x[::-2, :, 1:].T
    np.testing.assert_array_equal(
        x[[2, 1], :, [3, 2]].numpy(), host[[2, 1], :, [3, 2]]
    )
    mask = ms.tensor(host % 2) > 0
    np.testing.assert_array_equal(x[mask].numpy(), host[host % 2 > 0])
    f = ms.compile_pointwise(lambda a, b: (a + b).sum(1), broadcast=True)
    y = ms.ones(4, dtype=ms.int32)
    out = ms.empty((4, 4), dtype=ms.int64)
    assert f(x, y, out=out) is out
    np.testing.assert_array_equal(out.numpy(), (host + 1).sum(1))
    summed = ms.empty(host.shape, dtype=ms.int64)
    assert ms.add(x, y, out=summed) is summed
    x.close()
    np.testing.assert_array_equal(view.numpy(), host[::-2, :, 1:].T)
    np.testing.assert_array_equal(
        view.sum(1).numpy(), host[::-2, :, 1:].T.sum(1)
    )


@pytest.mark.parametrize("dtype", [ms.float32, ms.int32, ms.int64])
def test_parallel_assignment(dtype):
    host = np.zeros((2048, 8), dtype=dtype)
    x = ms.tensor(host, dtype=dtype)
    values = np.arange(8, dtype=dtype)
    x[:] = values
    host[:] = values
    ids = np.arange(8192) % 2048
    updates = np.arange(len(ids), dtype=dtype)[:, None]
    x[ids] = updates
    host[ids] = updates
    x[::-1] = x
    np.testing.assert_array_equal(x.numpy(), host[::-1])
    with pytest.raises(IndexError):
        x[[1, 2048]] = 0
    np.testing.assert_array_equal(x.numpy(), host[::-1])


def test_empty_selection_and_padding():
    x = ms.zeros((3, 0), allow_zero=True)
    with x > 0 as mask:
        assert mask.numpy().dtype == np.bool_
        assert ms.where(mask, 1, x).shape == x.shape
        assert x[mask].shape == (0,)
    with pytest.raises(ms.errors.ClosedTensorError):
        mask.numpy()
    assert x.reshape(2, -1).shape == (2, 0)
    assert x.permute(1, 0).shape == (0, 3)
    np.testing.assert_array_equal(
        ms.pad(x, [(1, 1), (1, 2)], value=4).numpy(), np.full((5, 3), 4)
    )
    with pytest.raises(ValueError):
        ms.ones((3, 0))


def test_empty_destinations():
    x = ms.empty((0, 4), allow_zero=True)
    result = ms.empty(x.shape, allow_zero=True)
    assert ms.add(x, 1, out=result) is result
    assert ms.sqrt(x, out=result) is result
    assert ms.compile_pointwise(lambda v: v * 2)(x, out=result) is result
    assert ms.stack([x, x]).shape == (2, 0, 4)
    assert ms.concatenate([x, ms.ones((2, 4))]).shape == (2, 4)
    assert len(ms.split(x, 2)) == 2
    out = ms.ones(4)
    assert ms.sum_axis(x, 0, out=out) is out
    assert not out.numpy().any()
    for fn in (ms.mean, ms.variance, ms.std):
        assert np.isnan(fn(x, 0).numpy()).all()
        assert fn(x, 1).shape == (0,)
    assert ms.matmul(x.T, x).shape == (4, 4)


@pytest.mark.parametrize("batch", [(), (3,)])
def test_complex_products(batch):
    rng = np.random.default_rng(2)

    def make(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
            "complex64"
        )

    a, b = make(batch + (5, 4)), make(batch + (4, 6))
    upload = ms.fft.ComplexTensor.from_numpy
    x, y = upload(a), upload(b)
    expected = a.astype("D") @ b.astype("D")
    out = upload(np.zeros_like(expected))
    assert ms.matmul(x, y, out=out) is out
    np.testing.assert_allclose(out.numpy(), expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(
        (x @ ms.tensor(b.real)).numpy(), a @ b.real, atol=2e-6
    )
    np.testing.assert_allclose(
        (ms.tensor(a.real) @ y).numpy(), a.real @ b, atol=2e-6
    )
    row = b[..., 0].reshape(batch + (1, 4))
    np.testing.assert_allclose((x + upload(row)).numpy(), a + row, atol=2e-6)
    with pytest.raises(ms.errors.ShapeError):
        x + upload(np.ones((3, 3)))

"""Typed arithmetic, mutation and measured replay contracts."""

import operator

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("dtype", [ms.int32, ms.int64, ms.float32])
def test_selection_routes(dtype):
    host = np.arange(60, dtype=dtype).reshape(3, 4, 5)
    x = ms.tensor(host, dtype=dtype)
    for key in (slice(None, None, -1), [2, 0], ([1, 0], slice(None), [3, 2])):
        np.testing.assert_array_equal(x[key].numpy(), host[key])
    key = (slice(None), [2, 1], 3)
    x[key] = -4
    host[key] = -4
    np.testing.assert_array_equal(x.numpy(), host)


@pytest.mark.parametrize("dtype", [ms.int32, ms.float32])
def test_assign(dtype):
    host = np.arange(60, dtype=dtype).reshape(3, 4, 5)
    x = ms.tensor(host, dtype=dtype)
    x[::-1] = x
    host[:] = host[::-1].copy()
    x[[1, 1, 0], 0, 2] = [11, 12, 13]
    host[[1, 1, 0], 0, 2] = [11, 12, 13]
    mask = ms.tensor([1, 0, 1]) > 0
    x[mask] = -8
    host[[0, 2]] = -8
    x[:, 2, 3] = ms.tensor([2, 4, 6], dtype=dtype)
    host[:, 2, 3] = [2, 4, 6]
    with pytest.raises(IndexError):
        x[[0, 3]] = -1
    with pytest.raises(ms.errors.ShapeError):
        x[:, 1] = [1, 2]
    np.testing.assert_array_equal(host, x.numpy())
    mask = ms.tensor(np.arange(20).reshape(4, 5)) > 6
    y = ms.masked_select(x, mask, axis=1)
    np.testing.assert_array_equal(y.numpy(), host[:, mask.numpy()])
    empty = ms.masked_select(x, ms.zeros(4) > 0, axis=1)
    assert empty.shape == (3, 0, 5)
    with pytest.raises(ms.errors.ShapeError):
        ms.masked_select(x, mask)


@pytest.mark.parametrize(
    "dtype", [ms.int32, ms.int64, ms.float32, ms.bfloat16]
)
def test_empty_broadcast(dtype):
    a = ms.empty((2, 0, 1), allow_zero=True, dtype=dtype)
    b = ms.ones((1, 1, 4), dtype=dtype)
    for x in (a + b, b - a, b * a, abs(-a)):
        assert x.size == 0
    assert (a + b).shape == (2, 0, 4)
    assert a.T.shape == (1, 0, 2)
    with pytest.raises(ValueError):
        a + ms.ones((3, 4), dtype=dtype)
    a.close()
    with pytest.raises(ms.errors.ClosedTensorError):
        b + a


def test_zero_inner():
    a = ms.empty((5, 0), allow_zero=True)
    b = ms.empty((0, 7), allow_zero=True)
    np.testing.assert_array_equal((a @ b).numpy(), np.zeros((5, 7)))
    assert (ms.ones((3, 5)) @ a).shape == (3, 0)


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
def test_long(op):
    a = np.array([[2**62 + 3], [-(2**63)], [2**63 - 1]], dtype="i8")
    b = np.array([1, -3, 7], dtype="i4")
    x = ms.tensor(a, dtype=ms.int64)
    y = ms.tensor(b, dtype=ms.int32)
    assert ms.result_type(x, y) == ms.int64
    for actual, ref in (
        (op(x, y), op(a, b)),
        (op(y, x), op(b, a)),
        (op(x, 2**41), op(a, 2**41)),
    ):
        np.testing.assert_array_equal(actual.numpy(), ref)
        np.testing.assert_array_equal(actual.sum(-1).numpy(), ref.sum(-1))
    with pytest.raises(TypeError):
        ms.tensor(np.array([2**63], dtype="u8"), dtype=ms.int64)
    with pytest.raises(TypeError):
        x + 0.25
    with ms.dtypes.promotion():
        np.testing.assert_array_equal((x + 0.25).numpy(), a.astype("f") + 0.25)
        np.testing.assert_array_equal((y / ms.full(3, 2)).numpy(), b / 2)
        with ms.dtypes.promotion(enabled=False), pytest.raises(TypeError):
            y + ms.ones(3)
    with pytest.raises(TypeError):
        y + ms.ones(3)
    x.close()
    with pytest.raises(ms.errors.ClosedTensorError):
        x.numpy()


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv]
)
def test_complex(op):
    rng = np.random.default_rng(4)
    z = rng.normal(size=(5, 9)) + 1j * rng.normal(size=(5, 9))
    x = ms.fft.ComplexTensor.from_numpy(z)
    y = x.conj()
    for actual, expected in (
        (op(x, y), op(z, z.conj())),
        (op(2j, x), op(2j, z)),
        (op(ms.ones(z.shape), x), op(1.0, z)),
    ):
        np.testing.assert_allclose(
            actual.numpy(), expected, rtol=6e-7, atol=2e-7
        )
        np.testing.assert_allclose(
            actual.sum(0).numpy(), expected.sum(0), rtol=1e-6, atol=2e-6
        )


def test_staged():
    @ms.compile_pointwise(dag=True, broadcast=True)
    def f(*args):
        y = sum(args)
        a = y * y
        for _ in range(36):
            a = a - y
        return (a + y).sum(-1)

    xs = [np.arange(5, dtype="i8") + j for j in range(12)]
    xs[0] = xs[0][:, None]
    ref = sum(xs)
    inputs = [ms.tensor(a, dtype=ms.int64) for a in xs]
    np.testing.assert_array_equal(
        f(*inputs).numpy(), (ref**2 - 35 * ref).sum(-1)
    )


def test_dynamic_filter():
    trace = []

    @ms.compile(dynamic=True, fusion="measure")
    def f(x, c):
        trace.append(1)
        return ((x.biquad(c) * 2 + 1).simpson(dx=0.1)).variance(0)

    taps = ms.tensor([1, 0.1, -0.2, 0.3, 0.1])
    for n in (9, 11, 9):
        x = ms.randn(32, n, seed=n)
        ref = ms.integrate.simpson(ms.signal.biquad(x, taps) * 2 + 1, dx=0.1)
        ms.testing.assert_same_bits(f(x, taps), ms.variance(ref, 0))
    assert trace == [1]
    assert f.cache_info()["hits"] == 1
    with pytest.raises(ms.errors.ShapeError):
        f(ms.ones((2, 4)), taps)


def test_group_policy(tmp_path):
    policy, reports = ms.scheduling.calibrate(256, 4, 3, grouped=True)
    assert "segment256" in reports and not policy.parallel_ops
    policy.save(tmp_path / "profile.json")
    fleet = ms.scheduling.ScheduleSet(tmp_path)
    x = ms.randn(256, 4)
    ids = ms.tensor(np.arange(256))
    ms.testing.assert_same_bits(fleet.segment_sum(x, ids, 256), x)

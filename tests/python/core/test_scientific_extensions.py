import json

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("dtype", [ms.float32, ms.int32])
def test_indexing_leases(dtype):
    host = np.arange(24).reshape(2, 3, 4)
    x = ms.tensor(host, dtype=dtype)
    view = x[None, ..., -1, ::-2]
    for key in [(..., ...), (slice(None),) * 4, 3]:
        with pytest.raises(IndexError):
            x[key]
    with pytest.raises(TypeError):
        x[True]
    x.close()
    np.testing.assert_array_equal(view.numpy(), host[None, ..., -1, ::-2])
    view.close()
    with pytest.raises(ms.errors.ClosedTensorError):
        view.numpy()


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_integer_sum(axis):
    host = np.array([[2**31 - 1, 1, -3], [4, -(2**31), -5]], dtype=np.int32)
    x = ms.tensor(host, dtype=ms.int32)
    for obj, data in [(x, host), (x[::-1].T, host[::-1].T)]:
        ref = data.sum(axis, dtype=np.int32, keepdims=True)
        out = ms.empty(ref.shape, dtype=ms.int32)
        assert obj.sum(axis, keepdims=True, out=out) is out
        np.testing.assert_array_equal(out.numpy(), ref)
    assert x.sum().numpy().tolist() == [host.sum(dtype=np.int32)]
    with pytest.raises(ms.errors.ShapeError):
        x.sum(4)


@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16])
def test_packed(dtype):
    data = np.array(
        [0.0, -0.0, 1.00390625, 1.01171875, np.inf, -np.inf, np.nan], "f"
    )
    ref = (
        data.astype("e").astype("f")
        if dtype == ms.float16
        else np.array([0.0, -0.0, 1.0, 1.015625, np.inf, -np.inf, np.nan], "f")
    )
    with ms.tensor(data, dtype=dtype) as x:
        assert x.dtype == dtype
        np.testing.assert_array_equal(x.numpy(), ref)
        assert np.signbit(x.numpy()[1])
        np.testing.assert_array_equal((x * 2).numpy(), ref * 2)
        assert ms.result_type(x, ms.ones(7)) == ms.float32
    with pytest.raises(ms.errors.ClosedTensorError):
        x.numpy()
    a, b = ms.promote(
        ms.tensor([16777217], dtype=ms.int32), ms.ones(1, dtype=dtype)
    )
    assert a.numpy()[0] == 16777216 and b.numpy()[0] == 1
    assert ms.ones((3, 5), dtype=dtype).sum(-1).numpy().tolist() == [5] * 3


def test_rng():
    for name, args in [("uniform", ()), ("normal", ()), ("integers", (-9, 7))]:
        a, b = (ms.random.Generator(44) for _ in range(2))
        for _ in range(2):
            x, y = [
                getattr(rng, name)((8, 5), *args).numpy() for rng in (a, b)
            ]
            np.testing.assert_array_equal(x, y)
            assert x.shape == (8, 5)
            if name == "integers":
                assert x.dtype == np.int32 and x.min() >= -9 and x.max() < 7


@pytest.mark.parametrize("op", ["add", "sub", "mul", "truediv"])
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_map_fusion(op, axis):
    import operator

    def fn(a, b):
        z = getattr(operator, op)(a, b) * 1.125
        return z if axis is None else z.mean(axis, keepdims=True)

    x, y = ms.randn(5, 33, seed=6), ms.randn(5, 33, seed=8)
    with ms.compile_graph(fn, x, x, fusion="force") as g:
        assert g.node_count == 1
        ms.testing.assert_same_bits(g.execute(y, x), fn(y, x))
        ms.testing.assert_same_bits(g.execute(x, y), fn(x, y))


def test_dynamic_shapes():
    traced = []

    @ms.compile(dynamic=True, maxsize=1)
    def f(x, y):
        traced.append(True)
        return (x @ y).std(-1) + 3

    for n in [3, 7, 3]:
        x, y = ms.randn(n, 4), ms.randn(4, n + 2)
        ms.testing.assert_same_bits(f(x, y), (x @ y).std(-1) + 3)
    assert len(traced) == 1 and f.cache_info()["misses"] == 3
    with pytest.raises(ValueError):
        f(ms.ones(3), y)
    with pytest.raises(ValueError):
        f(ms.ones((3, 5)), y)
    with pytest.raises(TypeError):
        ms.compile(lambda t: t + t.shape[0], dynamic=True)(x)


def test_lapack():
    a = np.arange(15.0).reshape(5, 3) + np.eye(5, 3)
    q, r = ms.linalg.qr(a)
    np.testing.assert_allclose(q @ r, a, atol=1e-13)
    np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-13)
    u, s, vh = ms.linalg.svd(a)
    np.testing.assert_allclose((u * s) @ vh, a, atol=1e-13)
    for op, matrix in [
        (ms.linalg.eigh, a.T @ a),
        (ms.linalg.eig, np.array([[0, 1], [-1, 0]])),
    ]:
        values, vectors = op(matrix)
        np.testing.assert_allclose(
            matrix @ vectors, vectors * values, atol=1e-12
        )
    sol, _, rank, _ = ms.linalg.lstsq(a, a.sum(1))
    assert rank == 3
    np.testing.assert_allclose(sol, np.ones(3), atol=1e-13)
    with pytest.raises(TypeError):
        ms.linalg.svd(ms.ones(3))


def test_fir():
    a = np.arange(24).reshape(2, 3, 4)
    taps = np.array([1.0, -0.25, 2.0, 3.0, -4.0])
    ref = np.apply_along_axis(lambda row: np.convolve(row, taps)[:4], -1, a)
    x, h = ms.tensor(a), ms.tensor(taps)
    np.testing.assert_array_equal(ms.signal.fir(x, h).numpy(), ref)
    with ms.compile_graph(lambda a, b: a.fir(b), x, h) as plan:
        np.testing.assert_array_equal(plan.execute().numpy(), ref)
    with pytest.raises(ms.errors.ShapeError):
        x.fir(h, out=x)


@pytest.mark.parametrize("end", [-1.0, 1.0])
def test_adaptive(end):
    x = ms.ones(3)
    y = ms.integrate.rk23(lambda t, y: -y, x, 0.0, end, rtol=1e-5)
    np.testing.assert_allclose(y.numpy(), np.exp(-end), rtol=3e-5)
    with pytest.raises(RuntimeError, match="budget"):
        ms.integrate.rk23(lambda t, y: -y, x, 0.0, end, max_steps=1)


def test_nonfinite_state_and_extreme_mean():
    with pytest.raises(ArithmeticError, match="nonfinite"):
        ms.integrate.rk23(
            lambda t, y: ms.zeros(2), ms.tensor([np.inf, 1.0]), 0.0, 1.0
        )
    x = ms.full((2, 33), 2e38)
    y = ms.zeros(x.shape)
    with ms.compile_graph(
        lambda a, b: (a + b).mean(-1), x, y, fusion="force"
    ) as graph:
        ms.testing.assert_same_bits(graph.execute(), (x + y).mean(-1))


def test_profile(tmp_path):
    policy, reports = ms.scheduling.calibrate(5, 33, reps=3)
    assert (
        set(reports) == {"std", "variance", "mean"} and not policy.parallel_ops
    )
    path = tmp_path / "profile.json"
    policy.save(path)
    policy = ms.scheduling.Schedule.load(path)
    x = ms.randn(5, 33)
    ms.testing.assert_same_bits(policy.apply("std", x), x.std(-1))
    data = json.loads(path.read_text())
    data["parallel_ops"] = ["std"]
    path.write_text(json.dumps(data))
    saved = ms.scheduling.Schedule.load(path)
    assert saved.parallel("std", x.shape) and not saved.parallel(
        "std", (5, 32)
    )
    ms.testing.assert_same_bits(
        saved.apply("std", x), x.std(-1, parallel=True)
    )
    path.write_text(json.dumps(dict(data, environment="different")))
    with pytest.raises(ValueError, match="environment"):
        ms.scheduling.Schedule.load(path)

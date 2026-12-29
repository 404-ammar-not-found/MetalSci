import json

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("dtype", [ms.float32, ms.int32])
def test_selection(dtype):
    host = np.arange(17 * 33).reshape(17, 33) - 201
    x = ms.tensor(host, dtype=dtype)
    mask = ms.tensor(host) > 0
    ids = np.array([[3, 3], [-1, 0]], np.int32)
    rows = x[ms.tensor(ids, dtype=ms.int32)]
    selected = x[mask]
    np.testing.assert_array_equal(x[[1, -2]].numpy(), host[[1, -2]])
    np.testing.assert_array_equal(
        ms.take(x, ms.tensor(ids, dtype=ms.int32), -1).numpy(), host[:, ids]
    )
    with pytest.raises(IndexError):
        x[[-18]]
    with pytest.raises(IndexError):
        x[ms.tensor(host) > 1000]
    with pytest.raises(ms.errors.ShapeError):
        x[ms.ones(17) > 0]
    mask.close()
    x.close()
    np.testing.assert_array_equal(rows.numpy(), host[ids])
    np.testing.assert_array_equal(selected.numpy(), host[host > 0])


@pytest.mark.parametrize("dtype", [ms.float32, ms.int32, ms.float16])
def test_shape_independent_expression(dtype):
    traces = []

    @ms.compile_pointwise
    def transform(a, b, c, d, e):
        traces.append(True)
        return 3 - (a * b + c) * (d - e)

    rng = np.random.default_rng(66)
    for shape in [(5,), (3, 7), (2, 3, 4)]:
        if dtype == ms.int32:
            host = rng.integers(-(2**31), 2**31, (5, *shape), dtype=np.int32)
        else:
            host = rng.normal(size=(5, *shape)).astype(
                "e" if dtype == ms.float16 else "f"
            )
        inputs = [ms.tensor(v, dtype=dtype) for v in host]
        result = transform(*inputs)
        a, b, c, d, e = host
        ref = 3 - (a * b + c) * (d - e)
        assert result.dtype == dtype
        np.testing.assert_array_equal(result.numpy(), ref)
    assert traces == [True]
    assert transform.cache_info().hits == 2
    transform.cache_clear()
    assert transform.cache_info().currsize == 0


def test_expression_contracts():
    x = ms.ones(3, dtype=ms.int32)
    y = ms.ones(3, dtype=ms.bfloat16)

    def f(a, b):
        return a + b

    with pytest.raises(TypeError):
        ms.compile_pointwise(f)(x, y)
    np.testing.assert_array_equal(
        ms.compile_pointwise(f, promote_inputs=True)(x, y).numpy(), [2] * 3
    )
    with pytest.raises(TypeError):
        ms.compile_pointwise(lambda a: a / 2)(x)
    with pytest.raises(TypeError):
        ms.compile_pointwise(lambda a: a + 1 if a == 0 else a)(x)
    with pytest.raises(ms.errors.ShapeError):
        ms.compile_pointwise(f)(x, ms.ones(1, dtype=ms.int32))
    with pytest.raises(OverflowError):
        ms.compile_pointwise(lambda a: a + 2**31)(x)

    def shared(a):
        z = a + 3
        return z * z

    with pytest.raises(ValueError, match="shared"):
        ms.compile_pointwise(shared)(x)
    from metalsci._capi.planning import Expression

    for code in [[9], [1], [0, 0], [0, 0, 13], [0] * 33]:
        with pytest.raises(ValueError):
            Expression(1, code, [0] * len(code))


@pytest.mark.parametrize("name", ["fir", "biquad"])
def test_row_filter_routes(name):
    host = np.arange(42, dtype="f").reshape(2, 3, 7)
    x, taps = ms.tensor(host), ms.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    out = ms.empty(x.shape)

    def apply(a, h):
        return getattr(a, name)(h)

    np.testing.assert_array_equal(apply(x, taps).numpy(), host)
    with ms.Graph() as graph:
        getattr(graph, name)(x, taps, out=out)
        np.testing.assert_array_equal(graph.execute().numpy(), host)
    with ms.compile_graph(apply, x, taps) as plan:
        np.testing.assert_array_equal(plan.execute().numpy(), host)
    invalid = ms.ones((1, 5)) if name == "fir" else ms.ones(4)
    error = ms.errors.ShapeError if name == "fir" else ValueError
    message = (
        "vector of FIR coefficients"
        if name == "fir"
        else "five normalised coefficients"
    )
    with pytest.raises(error, match=message):
        apply(x, invalid)
    with ms.Graph() as graph, pytest.raises(error, match=message):
        getattr(graph, name)(x, invalid, out=out)
    with pytest.raises(
        TypeError if name == "fir" else ValueError, match=message
    ):
        ms.compile_graph(apply, x, invalid)


def test_biquad_simpson():
    from scipy import integrate, signal

    rng = np.random.default_rng(99)
    a = rng.normal(size=(4, 5, 33)).astype("f")
    taps = np.array([0.5, -0.25, 0.125, -0.5, 0.25], "f")
    ref = signal.lfilter(taps[:3], np.r_[1.0, taps[3:]], a)
    x = ms.tensor(a)
    out = ms.empty(x.shape)
    assert ms.signal.biquad(x, ms.tensor(taps), out=out) is out
    np.testing.assert_allclose(out.numpy(), ref, atol=3e-7, rtol=2e-6)
    for axis in (1, -1):
        expected = integrate.simpson(a.astype("d"), dx=-0.5, axis=axis)
        got = ms.integrate.simpson(x, axis, dx=-0.5)
        np.testing.assert_allclose(got.numpy(), expected, atol=1e-6, rtol=2e-6)
    with pytest.raises(ms.errors.ShapeError):
        ms.integrate.simpson(x, 0)
    with pytest.raises(ms.errors.ShapeError):
        ms.signal.biquad(x, ms.tensor(taps), out=x)


def test_extended_profile(tmp_path):
    profile, stats = ms.scheduling.calibrate(5, 23, 3, extended=True)
    assert set(stats) == {"mean", "variance", "std", "sum", "squared_sum"}
    path = tmp_path / "policy.json"
    profile.save(path)
    policy = ms.scheduling.Schedule.load(path)
    data = json.loads(path.read_text())
    (tmp_path / "unrelated.json").write_text(
        json.dumps(dict(data, environment="not this machine"))
    )
    (tmp_path / "second.json").write_text(
        json.dumps(dict(data, rows=3, parallel_ops=["sum"]))
    )
    fleet = ms.scheduling.ScheduleSet(tmp_path)
    for rows in (3, 4, 5):
        sample = ms.randn(rows, 23, seed=3)
        ms.testing.assert_same_bits(
            fleet.apply("sum", sample), sample.sum(-1, parallel=rows == 3)
        )
    profile.save(tmp_path / "duplicate.json")
    with pytest.raises(ValueError, match="duplicate"):
        ms.scheduling.ScheduleSet(tmp_path)
    x = ms.randn(5, 23, seed=10)
    ms.testing.assert_same_bits(policy.apply("sum", x), x.sum(-1))
    ms.testing.assert_same_bits(
        policy.apply("squared_sum", x), ms.squared_sum(x, -1)
    )

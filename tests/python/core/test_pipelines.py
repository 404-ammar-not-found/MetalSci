"""Independent numerical and ownership checks for resident scientific pipelines."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import numpy as np
import pytest

import metalsci as ms
from metalsci._capi import buffers
from metalsci._capi._runtime import lib


@pytest.mark.parametrize(
    "shape", [(1, 1, 1, 1), (5, 3, 7, 9), (17, 13, 8, 4), (2, 32, 65, 17)]
)
def test_batched_product(shape):
    batch, m, k, n = shape
    rng = np.random.default_rng(123)
    a, b = (
        rng.normal(size=s).astype("f") for s in [(batch, m, k), (batch, k, n)]
    )
    x, y = ms.tensor(a), ms.tensor(b)
    ref = a.astype("d") @ b.astype("d")
    out = ms.empty(ref.shape)
    assert ms.bmm is ms.linalg.bmm
    assert ms.bmm(x, y, out=out) is out
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=5e-6)
    ms.testing.assert_same_bits(out, x @ y)
    assert ms.linalg.explain_matmul(x, y)["shape"] == shape
    with ms.compile_graph(lambda p, q: p @ q, x, y) as plan:
        ms.testing.assert_same_bits(plan.submit().wait(), out)
        np.testing.assert_allclose(
            plan.execute(-x, y).numpy(), -ref, rtol=1e-5, atol=5e-6
        )


@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_matrix_layout_instructions(ta, tb):
    a = np.arange(15, dtype="f").reshape(3, 5)
    b = np.arange(35, dtype="f").reshape(5, 7)
    x, y = ms.tensor(a.T if ta else a), ms.tensor(b.T if tb else b)

    def product(p, q):
        return (p.T if ta else p) @ (q.T if tb else q)

    np.testing.assert_array_equal(product(x, y).numpy(), a @ b)
    with ms.compile_graph(product, x, y) as plan:
        np.testing.assert_array_equal(plan.execute(x, y).numpy(), a @ b)


def test_bmm_boundaries():
    x = ms.ones((3, 2, 2))
    with pytest.raises(ValueError):
        ms.bmm(x, x, out=x.reshape(x.shape))
    with pytest.raises(ValueError):
        ms.bmm(x, ms.ones((1, 2, 2)))
    with pytest.raises(ValueError):
        ms.bmm(x, ms.ones((3, 3, 2)))
    with pytest.raises(TypeError):
        ms.bmm(x, ms.ones(x.shape, dtype=ms.int32))
    with ms.DeviceBuffer(1) as small:
        h = x._buffer().handle
        for batch in (0, 3, 2**32 + 1, 2**62):
            assert lib.metal_bmm_f32(h, h, small.handle, batch, 2, 2, 2) != 0
        assert lib.metal_bmm_f32(h, h, h, 3, 2, 2, 2) != 0


@pytest.mark.parametrize("name", ["variance", "std"])
@pytest.mark.parametrize("path", ["eager", "recorded", "dynamic"])
def test_moments_use_checked_ddof(name, path):
    class Correction:
        calls = 0

        def __index__(self):
            self.calls += 1
            return self.calls - 1

    correction = Correction()
    x = ms.tensor([1.0, 3.0])
    if path == "recorded":
        with ms.Graph() as graph:
            getattr(graph, name)(x, 0, ddof=correction, out=ms.empty(1))
            actual = graph.execute().numpy()
    elif path == "dynamic":

        @ms.compile(dynamic=True)
        def calculate(a):
            return getattr(a, name)(0, ddof=correction)

        actual = calculate(x).numpy()
        np.testing.assert_array_equal(
            calculate(ms.tensor([1.0, 3.0, 1.0, 3.0])).numpy(), [1.0]
        )
    else:
        actual = getattr(x, name)(0, ddof=correction).numpy()
    np.testing.assert_array_equal(actual, [1.0])
    assert correction.calls == 1


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("parallel", [True, False])
def test_fused_std(axis, parallel):
    x = ms.randn(5, 33, 257, seed=221)
    a = x.numpy()
    np.testing.assert_array_equal(a, ms.randn(*x.shape, seed=221).numpy())
    ref = np.std(a, dtype=np.float64, axis=axis, ddof=1, keepdims=True)
    out = ms.empty(ref.shape)
    assert (
        ms.std(x, axis, ddof=1, parallel=parallel, keepdims=True, out=out)
        is out
    )
    np.testing.assert_allclose(out.numpy(), ref, rtol=2e-6, atol=1e-7)
    var = ms.variance(x, axis, ddof=1, keepdims=True, parallel=parallel)
    ms.testing.assert_same_bits(ms.sqrt(var), out)
    with ms.compile_graph(
        lambda a: a.std(axis, ddof=1, keepdims=True, parallel=parallel), x
    ) as g:
        assert g.node_count == 1 and g.scratch_bytes == 0
        ms.testing.assert_same_bits(g.execute(), out)
    assert ms.full((2, 64), 2e38).std(1, parallel=parallel).sum() == 0
    with pytest.raises(ValueError):
        x.std(axis, ddof=x.shape[axis])


@pytest.mark.parametrize(
    "op,ref",
    [
        ("<", np.less),
        ("<=", np.less_equal),
        (">", np.greater),
        (">=", np.greater_equal),
        ("==", np.equal),
        ("!=", np.not_equal),
    ],
)
def test_masks(op, ref):
    a = np.array([np.nan, -np.inf, -1, -0.0, 0.0, 1, np.inf], "f")
    x, y = ms.tensor(a), ms.zeros(a.shape)
    with ms.compare(x, y, op) as mask:
        assert ms.result_type(mask) == ms.bool_
        expected = ref(a, 0)
        np.testing.assert_array_equal(ms.interop.to_numpy(mask), expected)
        out = ms.empty(x.shape)
        assert ms.where(mask, x, -7, out=out) is out
        np.testing.assert_array_equal(
            out.numpy().view("u4"), np.where(expected, a, -7).view("u4")
        )
        np.testing.assert_array_equal(ms.where(mask, 1, 0).numpy(), expected)
        with pytest.raises(TypeError):
            bool(mask)
        with pytest.raises(TypeError):
            np.asarray(mask)
        with pytest.raises(ValueError):
            ms.where(mask, x, 0, out=x)
        with pytest.raises(ValueError):
            ms.where(mask, ms.ones(1), 0)
    with pytest.raises(ms.errors.ClosedTensorError):
        mask.numpy()
    np.testing.assert_array_equal(
        ms.where(x > 0, x, 0).numpy(), np.where(a > 0, a, 0)
    )
    assert (
        buffers._compare(2, x._buffer().handle, None, 0, y._buffer().handle)
        != 0
    )


@pytest.mark.parametrize(
    "operation,ref",
    [
        (ms.add, np.add),
        (ms.sub, np.subtract),
        (ms.mul, np.multiply),
        (ms.fmin, np.minimum),
        (ms.fmax, np.maximum),
    ],
)
def test_integer_broadcast(operation, ref):
    rng = np.random.default_rng(123)
    for left, right in [
        ((2, 1, 5), (3, 1)),
        ((1,), (5, 4)),
        ((3, 1, 1, 2), (4, 1)),
    ]:
        a, b = (
            rng.integers(-(2**31), 2**31, s, np.int32) for s in (left, right)
        )
        x, y = (ms.tensor(t, dtype=ms.int32) for t in (a, b))
        out = ms.empty(np.broadcast_shapes(left, right), dtype=ms.int32)
        assert operation(x, y, out=out) is out
        np.testing.assert_array_equal(out.numpy(), ref(a, b))
    with pytest.raises(ValueError):
        operation(x, ms.ones(3, dtype=ms.int32))


def test_cached_replay_ownership():
    @ms.compile(maxsize=2)
    def distance(a, b):
        return ((a - b) * (a - b)).sum(-1)

    x = ms.ones((4, 4))
    first = distance(x, x)
    x.close()
    y = ms.ones((4, 4))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda n: distance(y, y * n), range(8)))
    assert first.sum() == 0
    for i, result in enumerate(results):
        assert result.sum() == 16 * (1 - i) ** 2
    assert distance.cache_info() == dict(size=1, hits=8, misses=1, maxsize=2)
    for n in (5, 6, 4):
        y = ms.ones((n, 4))
        distance(y, y)
    assert distance.cache_info()["misses"] == 4
    distance.cache_clear()
    assert distance.cache_info()["size"] == 0 and results[0].sum() == 16


@pytest.mark.parametrize("count", [2, 4, 16, 17, 33])
def test_ordered_scalar_fusion(count):
    def expression(a):
        for i in range(count):
            a = (
                lambda: a * 1.000000119,
                lambda: a - 1.0,
                lambda: a / 1.7,
                lambda: a + 0.03125,
            )[i % 4]()
        return a

    x = ms.tensor([1.000000119, -0.0, 0.0, -13.0, 1e25, np.inf, -np.inf])
    with ms.compile_graph(expression, x, fusion="force") as plan:
        assert plan.node_count == (count + 15) // 16
        ms.testing.assert_same_bits(plan.execute(), expression(x))
        ms.testing.assert_same_bits(plan.execute(-x), expression(-x))
    with ms.compile_graph(expression, x, fusion="off") as plan:
        assert plan.node_count == count


@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize("reduce", ["sum", "mean"])
@pytest.mark.parametrize("tail", ["none", "sub", "div"])
def test_binary_map_reduction(axis, reduce, tail):
    def expression(a, b):
        value = a - b
        if tail == "sub":
            value = value - 0.25
        elif tail == "div":
            value = value / 3.0
        return getattr(value, reduce)(axis, keepdims=True)

    x, y = ms.randn(5, 7, seed=5), ms.randn(5, 7, seed=6)
    with (
        ms.compile_graph(expression, x, y, fusion="off") as plain,
        ms.compile_graph(expression, x, y, fusion="force") as fused,
    ):
        assert fused.node_count == 1
        ms.testing.assert_same_bits(fused.execute(), plain.execute())
        ms.testing.assert_same_bits(fused.execute(y, x), plain.execute(y, x))


def test_shared_binary_map_and_nested_reduction():
    def shared(a, b):
        value = a + b
        return (value - 0.5) * value

    def nested(a, b):
        return ((a + b) / 2.0).sum(1).mean(0)

    x, y = ms.randn(5, 7, seed=5), ms.randn(5, 7, seed=6)
    for expression, count in [(shared, 3), (nested, 2)]:
        with ms.compile_graph(expression, x, y, fusion="force") as fused:
            assert fused.node_count == count
            ms.testing.assert_same_bits(fused.execute(), expression(x, y))


def test_cli():
    def run(*args):
        return json.loads(
            subprocess.check_output([sys.executable, "-m", "metalsci", *args])
        )

    assert run("info")["device"] == ms.device_name()
    result = run("calibrate", "--rows", "3", "--width", "17", "--reps", "2")
    assert (
        set(result["median_us"]) == {"simd", "serial"}
        and not result["defaults_changed"]
    )

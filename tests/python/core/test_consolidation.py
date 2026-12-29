"""Shared eager, compiled, layout, dtype and explicit transfer contracts."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import metalsci as ms
from metalsci.testing import assert_same_bits


def test_discovery_and_dtypes():
    assert ms.stats.variance is ms.variance
    assert ms.stats.covariance is ms.covariance
    assert ms.stats.mean is ms.mean
    assert ms.interpolate.interp is ms.interp
    assert ms.interpolate.interp_grid is ms.interp_grid
    assert ms.integrate.trapezoid is ms.trapezoid
    for name in ms.operators.registered():
        op = ms.operators.lookup(name)
        assert op.precision.storage == op.dtype
        if op.graph_spec:
            assert op.graph_spec.name == name
            assert op.graph_spec.backend in op.resident
            with pytest.raises(FrozenInstanceError):
                op.graph_spec.opcode = 0
    assert (
        ms.operators.lookup("mean").precision.accumulation == "compensated-f32"
    )
    x = ms.ones((2, 3), dtype=np.float32)
    assert ms.result_type(x, x.view(), 1, np.float64(0.5)) == ms.float32
    for dtype in (np.float16, np.float64, int, complex, None):
        with pytest.raises(TypeError):
            ms.ones(2, dtype=dtype)
    for value in (np.array([1.0]), 1j, np.float64):
        with pytest.raises(TypeError):
            ms.result_type(x, value)


def test_cse_and_fusion():
    def expression(a):
        return ((a + 2) * (a + 2)).mean(1)

    for shape, expected in [((8, 16384), 3), ((512, 256), 2)]:
        x = ms.tensor(np.random.default_rng(9).normal(size=shape))
        with (
            ms.compile_graph(expression, x, optimize=False) as baseline,
            ms.compile_graph(expression, x) as auto,
            ms.compile_graph(expression, x, fusion="off") as cse,
            ms.compile_graph(expression, x, fusion="force") as fused,
        ):
            assert (
                baseline.node_count,
                auto.node_count,
                cse.node_count,
                fused.node_count,
            ) == (4, expected, 3, 2)
            ref = baseline.execute()
            for graph in (auto, cse, fused):
                assert_same_bits(graph.execute(), ref)
            assert fused.scratch_bytes < cse.scratch_bytes


def test_optimizer_negative_controls():
    x = ms.ones((4, 3))
    with ms.compile_graph(lambda a: (a * -0.0) - (a * 0.0), x) as graph:
        assert_same_bits(graph.execute(), np.full(x.shape, -0.0, "f"))
    with ms.compile_graph(lambda a: (a * 0.0) / (a * -0.0), x) as graph:
        assert graph.node_count == 3
    with ms.compile_graph(
        lambda a: (a * a) + (a * a).sum(1, keepdims=True), x, fusion="force"
    ) as graph:
        assert graph.node_count == 3
        assert_same_bits(graph.execute(), np.full(x.shape, 4.0, "f"))
    with pytest.raises(ValueError):
        ms.compile_graph(lambda a: a + a, x, fusion="bad")
    with pytest.raises(ms.errors.ShapeError):
        ms.compile_graph(lambda a, b: a + b, x, ms.ones(5))


@pytest.mark.parametrize(
    "op,ref",
    [
        (ms.add, np.add),
        (ms.sub, np.subtract),
        (ms.mul, np.multiply),
        (ms.div, np.divide),
        (ms.fmin, np.fmin),
        (ms.fmax, np.fmax),
    ],
)
def test_layout_broadcast(op, ref, monkeypatch):
    a = np.arange(1, 31, dtype="f").reshape(2, 3, 5)
    b = np.arange(1, 16, dtype="f").reshape(3, 5)
    x, y = ms.tensor(a), ms.tensor(b)
    left, right = x[::-1, :, 2:3], y[::-1, ::-1]
    out = ms.empty(a.shape)
    with monkeypatch.context() as patch:
        patch.setattr(
            ms._capi.lib,
            "metal_buffer_alloc",
            lambda *_: pytest.fail("unexpected allocation"),
        )
        patch.setattr(
            ms.StridedView,
            "contiguous",
            lambda *_: pytest.fail("unexpected gather"),
        )
        assert op(left, right, out=out) is out
    ms.testing.assert_close(
        out, ref(a[::-1, :, 2:3], b[::-1, ::-1]), rtol=2e-7, atol=0
    )
    ms.testing.assert_close(
        op(x, right), ref(a, b[::-1, ::-1]), rtol=2e-7, atol=0
    )
    ms.testing.assert_close(
        op(12.0, right), ref(12.0, b[::-1, ::-1]), rtol=2e-7, atol=0
    )
    with pytest.raises(ms.errors.ShapeError):
        op(left, right, out=x)


@pytest.mark.parametrize("ta,tb", [(True, False), (False, True), (True, True)])
def test_matrix_layouts(ta, tb, monkeypatch):
    a = np.arange(15, dtype="f").reshape(3, 5)
    b = np.arange(35, dtype="f").reshape(5, 7)
    x = ms.tensor(a.T).view().T if ta else ms.tensor(a)
    y = ms.tensor(b.T).view().T if tb else ms.tensor(b)
    out = ms.empty((3, 7))
    with monkeypatch.context() as patch:
        patch.setattr(
            ms._capi.lib,
            "metal_buffer_alloc",
            lambda *_: pytest.fail("allocation"),
        )
        assert ms.matmul(x, y, out=out) is out
    assert_same_bits(out, a @ b)
    assert_same_bits(x @ y, a @ b)
    assert ms.linalg.explain_matmul(x, y)["backend"] == "mps"
    with pytest.raises(ms.errors.BackendError):
        ms.matmul(x, y, device="metal")
    with pytest.raises(ms.errors.ShapeError):
        ms.matmul(x[::-1], y)


def test_numpy_scipy_copies():
    a = np.arange(12, dtype="f").reshape(3, 4)
    x = ms.interop.from_numpy(a)
    copy = ms.interop.to_numpy(x)
    copy[:] = 0
    assert_same_bits(x, a)
    scipy = pytest.importorskip("scipy.linalg")
    assert ms.interop.scipy_call(scipy.norm, x.view().T) == scipy.norm(
        a.T.copy()
    )


def test_jax_copy():
    jax = pytest.importorskip("jax")
    x = ms.ones(7)
    a = ms.interop.to_jax(x)
    assert_same_bits(ms.interop.from_jax(a), x)
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(ms.interop.from_jax)(a)


def test_mlx_copy():
    mx = pytest.importorskip("mlx.core")
    x = ms.tensor([1, 2, 3])
    assert_same_bits(ms.interop.from_mlx(ms.interop.to_mlx(x)), x)
    with pytest.raises(TypeError):
        ms.interop.from_mlx(mx.array([1j]))

"""Shared resident operator contracts, including shape, alias and transfer controls."""

import operator

import numpy as np
import pytest

import metalsci as ms
from metalsci import errors


@pytest.mark.parametrize(
    "op,ref",
    [
        (ms.add, np.add),
        (ms.sub, np.subtract),
        (ms.mul, np.multiply),
        (ms.div, np.divide),
        (ms.fmax, np.fmax),
        (ms.fmin, np.fmin),
    ],
)
def test_binary_contract(op, ref):
    rng = np.random.default_rng(9)
    a, b = (rng.uniform(0.1, 3, (7, 31)).astype("f") for _ in range(2))
    x, y, out = ms.tensor(a), ms.tensor(b), ms.empty(a.shape)
    for lhs, rhs, expected in (
        (x, y, ref(a, b)),
        (x, 2.0, ref(a, 2.0)),
        (2.0, x, ref(2.0, a)),
    ):
        assert op(lhs, rhs, out=out) is out
        np.testing.assert_allclose(out.numpy(), expected, atol=1e-6, rtol=0)
    with pytest.raises(errors.ShapeError):
        op(x, y.ravel())
    with pytest.raises(errors.ShapeError, match="alias"):
        op(x, y, out=y.reshape(y.shape))
    with pytest.raises(TypeError, match="upload"):
        op(x, b)
    np.testing.assert_array_equal(x.numpy(), a)


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv]
)
def test_scalar_order(op):
    a = np.arange(1, 9, dtype="f")
    x = ms.tensor(a)
    np.testing.assert_allclose(
        op(np.float32(3), x).numpy(), op(3.0, a), rtol=1e-6
    )
    np.testing.assert_allclose(op(x, 3).numpy(), op(a, 3.0), rtol=1e-6)
    np.testing.assert_allclose(op(x, x).numpy(), op(a, a), rtol=1e-6)


@pytest.mark.parametrize(
    "op,ref",
    [
        (ms.neg, np.negative),
        (ms.abs, np.abs),
        (ms.sqrt, np.sqrt),
        (ms.exp, np.exp),
    ],
)
def test_unary_contract(op, ref):
    a = np.linspace(0.01 if op is ms.sqrt else -2, 2, 513, dtype="f")
    x, out = ms.tensor(a), ms.empty(a.shape)
    assert op(x, out=out) is out
    np.testing.assert_allclose(
        out.numpy(), ref(a.astype(float)), rtol=1e-6, atol=1e-6
    )
    with pytest.raises(errors.ShapeError, match="alias"):
        op(x, out=x)
    x.close()
    with pytest.raises(errors.ClosedTensorError):
        op(x)


def test_shared_view_lifetime_and_aliasing():
    x = ms.tensor(np.arange(12))
    y = x.reshape(3, -1)
    assert y.shape == (3, 4) and y.size == 12 and y.ndim == 2
    assert y._buffer() is x._buffer()
    ms.add(ms.ones(y.shape), 1, out=y)
    np.testing.assert_array_equal(x.numpy(), np.full(12, 2))
    x.close()
    z = y.ravel()
    y.close()
    assert z.sum() == 24
    for dims in ((3, 5), (-1, -1), (0, 2), (5, -1), (-2, -6)):
        with pytest.raises(errors.ShapeError):
            z.reshape(dims)
    with pytest.raises(errors.ClosedTensorError):
        y.ravel()
    a = z.reshape(3, 4)
    with pytest.raises(errors.ShapeError, match="alias"):
        ms.matmul(a, ms.eye(4), out=z.reshape(3, 4))


def test_constructors_and_transpose():
    for shape in [(1, 1), (9, 5), (3, 17)]:
        a = ms.eye(*shape)
        np.testing.assert_array_equal(a.numpy(), np.eye(*shape))
        np.testing.assert_array_equal(a.T.numpy(), np.eye(*shape).T)
    np.testing.assert_array_equal(ms.zeros(3).numpy(), np.zeros(3))
    np.testing.assert_array_equal(abs(-ms.ones(3)).numpy(), np.ones(3))
    np.testing.assert_array_equal(
        ms.full((2, 3), -2.5).numpy(), np.full((2, 3), -2.5)
    )
    with pytest.raises(errors.ShapeError):
        ms.transpose(ms.ones(4))
    with pytest.raises(errors.ShapeError, match="alias"):
        ms.transpose(a, out=a.reshape(a.shape[::-1]))


def test_preallocated_residual_no_host_roundtrip(monkeypatch):
    def unexpected(*args):
        pytest.fail("unexpected array allocation or transfer")

    a = np.arange(15, dtype="f").reshape(5, 3)
    x, b = np.ones((3, 1), "f"), np.arange(5, dtype="f")[:, None]
    A, X, B = map(ms.tensor, (a, x, b))
    product, residual, squared, transposed = (
        ms.empty(s) for s in [(5, 1)] * 3 + [(3, 5)]
    )
    with monkeypatch.context() as patch:
        for name in (
            "metal_buffer_alloc",
            "metal_buffer_upload",
            "metal_buffer_download",
        ):
            patch.setattr(ms._capi.lib, name, unexpected)
        ms.transpose(A, out=transposed)
        ms.matmul(A, X, out=product)
        ms.sub(B, product, out=residual)
        ms.mul(residual, residual, out=squared)
        rss = squared.ravel().sum(mode="reproducible")
    assert rss == np.sum((b - a @ x) ** 2)
    np.testing.assert_array_equal(transposed.numpy(), a.T)
    np.testing.assert_array_equal(residual.numpy(), b - a @ x)


def test_nonfinite_contract():
    a = np.array([0.0, -1.0, np.nan, np.inf], dtype="f")
    x = ms.tensor(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.testing.assert_array_equal(ms.sqrt(x).numpy(), np.sqrt(a))
        np.testing.assert_array_equal((1 / x).numpy(), 1 / a)
    for op, ref in [(ms.fmax, np.fmax), (ms.fmin, np.fmin)]:
        np.testing.assert_array_equal(op(x, 1.0).numpy(), ref(a, 1.0))
        np.testing.assert_array_equal(op(x, ms.ones(4)).numpy(), ref(a, 1.0))


def test_native_capacity_and_alias_guards():
    from metalsci._capi import tensor as native

    with ms.DeviceBuffer(4) as a, ms.DeviceBuffer(5) as b:
        with pytest.raises(errors.ExecutionError):
            native.elementwise(0, a, a, b)
        with pytest.raises(errors.ExecutionError):
            native.elementwise(0, a, b, a)
        with pytest.raises(errors.ExecutionError):
            native.transpose(a, b, 2)
        with pytest.raises(errors.ExecutionError):
            native.fill(a, 1.0, 3)

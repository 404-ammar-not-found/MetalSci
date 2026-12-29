"""Cross-operation resident contracts, with transfer and allocation negative controls."""

import numpy as np
import pytest

import metalsci as ms
from metalsci._capi import tensor as native
from metalsci.testing import assert_close, assert_same_bits, relative_error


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
def test_broadcast(op, ref):
    a = np.arange(1, 13, dtype="f").reshape(2, 1, 3, 2)
    b = np.arange(1, 9, dtype="f").reshape(4, 1, 2)
    x, y = ms.tensor(a), ms.tensor(b)
    for left, right, expected in [(x, y, ref(a, b)), (y, x, ref(b, a))]:
        out = ms.empty(expected.shape)
        assert op(left, right, out=out) is out
        assert_close(out, expected, rtol=1e-6, atol=0)
    with pytest.raises(ms.errors.ShapeError):
        op(x, ms.ones((7, 5)))
    with pytest.raises(ms.errors.ShapeError, match="alias"):
        op(x, ms.ones(2), out=x)


@pytest.mark.parametrize("axis", [0, 1, -1, -3])
@pytest.mark.parametrize("keep", [True, False])
def test_axis_reductions(axis, keep):
    a = np.random.default_rng(7).normal(size=(3, 17, 31)).astype("f")
    x = ms.tensor(a)
    for fn, ref in ((x.sum, np.sum), (x.mean, np.mean)):
        expected = ref(a.astype(float), axis=axis, keepdims=keep)
        out = ms.empty(expected.shape)
        assert fn(axis, keepdims=keep, out=out) is out
        assert_close(out, expected, rtol=2e-7, atol=1e-8)


def test_cancellation_and_axis_guards():
    a = np.array([1e8, 1, -1e8], dtype="f")
    assert np.sum(a) == 0
    x = ms.tensor(a)
    assert_same_bits(x.sum(0), np.array([1], "f"))
    with pytest.raises(ValueError, match="compensated"):
        x.sum(0, mode="reproducible")
    with pytest.raises(ms.errors.ShapeError):
        x.mean(1)
    with pytest.raises(ms.errors.ExecutionError):
        native.axis(x._buffer(), ms.empty(2)._buffer(), 3, 1, False)
    with pytest.raises(ms.errors.ExecutionError):
        native.broadcast(
            0, x._buffer(), x._buffer(), ms.empty(3)._buffer(), (2,), (3,)
        )


@pytest.mark.parametrize("length", [1, 2, 3, 4, 17])
def test_plan_reuse_and_lifetime(length):
    x = ms.tensor(np.linspace(-2, 2, 77, dtype="f"))
    y = ms.ones(x.shape)
    steps = [("add", y), ("mul", 0.5), "neg", "abs"] * 5
    out = ms.empty(x.shape)
    with ms.PointwisePlan(x.shape, *steps[:length]) as plan:
        assert plan.scratch_bytes == (x.size * 4 if length > 1 else 0)
        for value in [1, 2]:
            ms.mul(ms.ones(y.shape), value, out=y)
            ref = x
            for step in steps[:length]:
                ref = (
                    getattr(ms, step[0])(ref, step[1])
                    if isinstance(step, tuple)
                    else getattr(ms, step)(ref)
                )
            assert plan.execute(x, out=out) is out
            assert_same_bits(out, ref)
        with pytest.raises(ms.errors.ShapeError, match="alias"):
            plan.execute(x, out=y.ravel())
        y.close()
        with pytest.raises(ms.errors.ClosedTensorError):
            plan.execute(x)
    assert plan.scratch_bytes == 0
    with pytest.raises(ms.errors.ClosedTensorError):
        plan.execute(x)


def test_no_submission_on_late_encoding_error():
    x, out = ms.ones(3), ms.zeros(3)
    steps = (native.Step * 2)()
    steps[0] = native.Step(
        x._buffer().handle, None, out._buffer().handle, 0, 1
    )
    steps[1] = native.Step(
        x._buffer().handle, None, out._buffer().handle, 99, 0
    )
    with pytest.raises(ms.errors.ExecutionError):
        native.batch(steps)
    assert_same_bits(out, np.zeros(3, "f"))


def test_no_buffer_abi_calls_in_replay(monkeypatch):
    x, bias = ms.ones((5, 3)), ms.ones(3)
    tmp, out, avg = ms.empty(x.shape), ms.empty(x.shape), ms.empty(5)
    with ms.PointwisePlan(x.shape, ("mul", 2), "neg", "abs") as plan:
        with monkeypatch.context() as patch:
            for name in (
                "metal_buffer_alloc",
                "metal_buffer_upload",
                "metal_buffer_download",
            ):
                patch.setattr(
                    ms._capi.lib,
                    name,
                    lambda *_: pytest.fail("unexpected transfer/allocation"),
                )
            ms.add(x, bias, out=tmp)
            plan.execute(tmp, out=out)
            out.mean(axis=1, out=avg)
    assert_same_bits(avg, np.full(5, 4, "f"))


def test_resident_solvers(monkeypatch):
    a = np.array([[4, 1], [1, 3]], "f")
    x, b = ms.tensor(a), ms.ones((1, 2))
    factor, sol = ms.empty(a.shape), ms.empty(b.shape)
    with monkeypatch.context() as patch:
        for name in ("metal_buffer_upload", "metal_buffer_download"):
            patch.setattr(
                ms._capi.lib,
                name,
                lambda *_: pytest.fail("unexpected transfer"),
            )
        assert ms.linalg.cholesky(x, out=factor) is factor
        got, piv = ms.linalg.batched_solve(
            x.reshape(1, 2, 2), b, True, True, out=sol
        )
        assert got is sol
    assert_same_bits(x, a)
    assert relative_error(factor @ factor.T, a) < 1e-6
    assert relative_error(x @ sol.T, b.T) < 1e-6
    assert piv.numpy()[0] > 0
    with pytest.raises(ms.errors.BackendError):
        ms.cholesky(x, device="cpu")
    with pytest.raises(ms.errors.ShapeError):
        ms.cholesky(x, out=x)
    with pytest.raises(np.linalg.LinAlgError):
        ms.cholesky(ms.tensor([[1, 2], [2, 1]]))
    with pytest.raises(TypeError):
        ms.batched_solve(x.reshape(1, 2, 2), np.ones((1, 2)))
    _, piv = ms.batched_solve(ms.zeros((1, 2, 2)), b, return_pivmin=True)
    assert piv.numpy()[0] == 0


def test_precision_negative_controls():
    with pytest.raises(AssertionError):
        assert_same_bits(np.float32(-0.0), np.float32(0.0))
    with pytest.raises(AssertionError):
        assert_close(np.ones(3), 1.0, rtol=0, atol=0)
    assert relative_error([1], [0]) == np.inf
    assert relative_error([0], [0]) == 0

"""Resident operator contracts. Use real Metal paths and independent host oracles."""

from dataclasses import FrozenInstanceError
import pickle

import numpy as np
import pytest

import metalsci as ms
from metalsci import errors


@pytest.mark.parametrize("device", ms.devices(resident=True))
@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 19, 3), (65, 32, 71)])
def test_matmul_implementations(device, shape):
    m, k, n = shape
    rng = np.random.default_rng(42)
    a = rng.standard_normal((k, m), dtype=np.float32).T
    b = rng.standard_normal((k, n), dtype=np.float32)
    ref = a.astype(float) @ b.astype(float)
    with ms.tensor(a) as x, ms.tensor(b) as y, ms.empty((m, n)) as out:
        plan = ms.linalg.matmul_plan(shape, device=device)
        report = ms.linalg.explain_matmul(x, y, device=device)
        assert report["backend"] == plan.backend == device
        assert report["shape"] == shape
        assert plan.execute(x, y, out=out) is out
        np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=1e-5)
        direct = ms.matmul(x, y, device=device)
        np.testing.assert_array_equal(
            out.numpy().view("u4"), direct.numpy().view("u4")
        )
        assert ms.matmul(x, y, device, out=out) is out
        assert direct.dtype == np.float32 and direct.device == "gpu"


def test_preallocated_plan_never_transfers_or_allocates(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail(
            "unexpected transfer, allocation or second dispatch resolution"
        )

    x = ms.tensor(np.eye(3))
    out = ms.empty((3, 3))
    plan = ms.linalg.matmul_plan((3, 3, 3))
    assert plan.backend == "mps"
    with monkeypatch.context() as patch:
        for fn in (
            "metal_buffer_alloc",
            "metal_buffer_download",
            "metal_buffer_upload",
        ):
            patch.setattr(ms._capi.lib, fn, unexpected)
        patch.setattr(ms.linalg, "plan_for", unexpected)
        for _ in range(3):
            plan.execute(x, x, out=out)
        assert out.sum() == 3
    np.testing.assert_array_equal(out.numpy(), np.eye(3))
    with pytest.raises(FrozenInstanceError):
        plan.shape = (1, 2, 3)


def test_explicit_copies_and_lifetime():
    a = np.eye(3)
    with ms.tensor(a) as x:
        with pytest.raises(TypeError, match="serialize"):
            pickle.dumps(x)
        a.fill(0)
        y = x @ x
        with pytest.raises(TypeError, match="implicit"):
            np.asarray(x)
        with pytest.raises(TypeError, match="mixed residency"):
            ms.matmul(x, a)
        with pytest.raises(errors.BackendError):
            ms.matmul(x, x, device="cpu")
    x.close()
    with pytest.raises(errors.ClosedTensorError):
        x.numpy()
    with pytest.raises(errors.ClosedTensorError):
        x @ y
    y.numpy().fill(0)
    np.testing.assert_array_equal(y.numpy(), np.eye(3))


@pytest.mark.parametrize("shape", [(), (0, 2), (-1, 2), (2**62, 3)])
def test_invalid_allocation(shape):
    with pytest.raises(errors.ShapeError):
        ms.empty(shape)


def test_plan_rejects_invalid_calls():
    with pytest.raises(errors.ShapeError):
        ms.linalg.matmul_plan((2, 2))
    with pytest.raises(errors.BackendError):
        ms.tensor([1], device="cpu")
    with pytest.raises(TypeError, match="real numeric"):
        ms.tensor([1j])
    x, y = ms.tensor(np.eye(2)), ms.empty((3, 2))
    plan = ms.linalg.matmul_plan((2, 2, 2))
    with pytest.raises(errors.ShapeError):
        plan.execute(x, y)
    with pytest.raises(errors.ShapeError):
        plan.execute(x, x, out=y)
    with pytest.raises(ValueError, match="alias"):
        plan.execute(x, x, out=x)
    out = ms.empty((2, 2))
    out.close()
    with pytest.raises(errors.ClosedTensorError):
        plan.execute(x, x, out=out)


def test_native_failure_never_retries(monkeypatch):
    def fail(*args):
        return 1

    monkeypatch.setattr(ms._capi.lib, "metal_mps_matmul_resident", fail)
    x = ms.tensor(np.eye(2))
    with pytest.raises(errors.ExecutionError, match="mps"):
        x @ x


def test_reduction_modes_and_cancellation():
    a = np.array([2**25, 1, -(2**25), 2], dtype=np.float32)
    with ms.tensor(a) as x:
        assert x.sum() == ms.reduce_sum(a)
        assert x.sum(mode="tree") == ms.reduce_sum(a, compensated=False)
        assert x.sum(mode="reproducible") == 3
        assert np.sum(a) != 3  # negative control for ordinary f32 cancellation
        with pytest.raises(ValueError, match="mode"):
            x.sum(mode="fastest")
    with pytest.raises(errors.ClosedTensorError):
        x.sum()

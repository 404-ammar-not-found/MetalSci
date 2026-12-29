"""Regressions from the cross-backend audit. Never use auto as a GPU oracle."""

import operator

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("device", ["cpu", "gpu", "auto"])
def test_solve_contract(device):
    a = np.array(
        [[[4.0, np.nan], [1.0, 4.0]], np.diag([1.0, 4.0]), np.zeros((2, 2))]
    )
    b = np.ones((3, 2))
    for spd in (True, False):
        x, piv = ms.batched_solve(
            a, b, device=device, spd=spd, return_pivmin=True
        )
        np.testing.assert_allclose(piv, [0.9375 if spd else 0, 0.25, 0])
        if spd:
            np.testing.assert_allclose(x[0], [0.2, 0.2], rtol=2e-7)
    with pytest.raises(ValueError):
        ms.batched_solve(np.eye(9)[None], np.ones((1, 9)), device=device)
    with pytest.raises(ValueError):
        ms.df64_binop([1.0], [2.0, 3.0], device=device)


@pytest.mark.parametrize(
    "cmp",
    [
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ],
)
def test_symbolic_comparison(cmp):
    with pytest.raises(TypeError):
        ms.compile_graph(lambda a: a + 1 if cmp(a, 0) else a - 1, ms.zeros(1))


def test_capture_and_coercion():
    x = ms.ones((2, 2))
    with pytest.raises(TypeError):
        ms.compile_graph(lambda a: a @ x, x)
    with pytest.raises(TypeError):
        ms.compile_graph(lambda a: np.asarray(a).item() + 1, x)
    with pytest.raises(ValueError):
        ms.df64_stencil3([1.0, 2.0, 3.0], coef=[1.0, 2.0])
    plan = ms.fft.FFTPlan(x.shape, axes=(0,))
    with pytest.raises(AttributeError):
        plan.axes = (1,)


def test_cholesky_production_environment(monkeypatch):
    monkeypatch.setenv("METALSCI_CHOL_PHASES", "tg")
    monkeypatch.setenv("METALSCI_CHOL_NB", "0")
    a = ms.tensor(np.diag([4.0, 9.0]))
    np.testing.assert_array_equal(
        ms.linalg.cholesky(a).numpy(), np.diag([2.0, 3.0])
    )


def test_df64_resident_capacity():
    with (
        ms.DeviceBuffer(4) as a,
        ms.DeviceBuffer(4) as b,
        ms.DeviceBuffer(4) as out,
    ):
        for n in (-1, 3, 2**64 + 1):
            with pytest.raises(ValueError):
                ms.df64_binop_resident(a, b, out, n)
        with pytest.raises(ValueError):
            ms.df64_binop_resident(a, b, a, 2)


@pytest.mark.parametrize(
    "symbol", ["metal_matmul_resident", "metal_mps_matmul_resident"]
)
def test_checked_native_matrix_product(symbol):
    from metalsci._capi import lib

    multiply = getattr(lib, symbol)
    with ms.DeviceBuffer(4) as x, ms.DeviceBuffer(4) as out:
        assert multiply(x.handle, x.handle, x.handle, 2, 2, 2) != 0
        assert multiply(x.handle, x.handle, out.handle, 2, 3, 2) != 0
        assert multiply(x.handle, x.handle, out.handle, 2**32 + 2, 2, 2) != 0


def test_range():
    for data, expected in [
        ([np.inf], np.inf),
        ([1, -np.inf], -np.inf),
        ([3e38] * 2, np.inf),
    ]:
        assert ms.tensor(data).sum() == expected
    assert np.isnan(ms.tensor([np.inf, -np.inf]).sum())
    assert ms.variance(ms.tensor([2e38] * 3), axis=0).numpy().item() == 0
    assert (
        ms.interp_grid(
            ms.zeros(1), ms.tensor([-2e38, 2e38]), ms.tensor([0, 1])
        )
        .numpy()
        .item()
        == 0.5
    )
    a = ms.sparse.CSR([1.0], [0], [0, 1], (1, 1))
    for value in (0.0, 1e-25, 1e20):
        b = ms.tensor([value])
        np.testing.assert_array_equal(ms.sparse.cg(a, b).numpy(), b.numpy())


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mlp_state(device):
    model = ms.Mlp(2, 3, 2, 4, device=device)
    with pytest.raises(RuntimeError):
        model.train_step(0.1)
    model.set_params(
        np.ones((2, 3)), np.zeros(3), np.ones((3, 2)), np.zeros(2)
    )
    with pytest.raises(ValueError):
        model.upload_batch(np.ones((1, 2)), [2])
    model.upload_batch(np.ones((1, 2)))
    with pytest.raises(RuntimeError):
        model.train_step(0.1)

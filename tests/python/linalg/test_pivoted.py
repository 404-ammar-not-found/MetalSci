"""Independent residuals for resident pivoted and sparse factors."""

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("n", [1, 7, 17, 35, 65, 129, 257, 512])
def test_block_lu(n):
    rng = np.random.default_rng(102 + n)
    a = rng.standard_normal((2, n, n), dtype="f")
    a += 3 * np.sqrt(n) * np.eye(n)
    a = a[:, ::-1].copy()
    x = ms.tensor(a)
    out = ms.empty(x.shape)
    for panel in (8, 16):
        packed, p = ms.linalg.batched_lu(x, panel=panel, out=out)
        assert packed is out
        lu = packed.numpy().astype("d")
        perm = p.numpy()
        np.testing.assert_array_equal(
            np.sort(perm), np.tile(np.arange(n), (2, 1))
        )
        approx = (np.tril(lu, -1) + np.eye(n)) @ np.triu(lu)
        ref = np.take_along_axis(a, perm[..., None], axis=1)
        assert np.linalg.norm(approx - ref) / np.linalg.norm(ref) < 2e-6
    assert ms.linalg.batched_inv(x, out=out) is out
    eye = a.astype("d") @ out.numpy()
    np.testing.assert_allclose(
        eye, np.broadcast_to(np.eye(n), eye.shape), atol=6e-6
    )
    np.testing.assert_array_equal(x.numpy(), a)


@pytest.mark.parametrize("fn", [ms.linalg.batched_inv, ms.linalg.batched_lu])
def test_pivot_failure(fn):
    for x in (
        ms.ones((2, 2)),
        ms.tensor([[1, np.nan], [0, 1]]),
        ms.zeros((2, 4, 4)),
    ):
        with pytest.raises(ArithmeticError):
            fn(x)
    x = ms.eye(4)
    with pytest.raises(ms.errors.ShapeError):
        fn(x, out=x)
    with pytest.raises(ValueError):
        fn(x, panel=0)
    with pytest.raises(ms.errors.ShapeError):
        fn(ms.eye(513))


@pytest.mark.parametrize("n", [9, 12, 16])
def test_general_schur(n):
    a = np.random.default_rng(541 + n).standard_normal((24, n, n), dtype="f")
    w, v = [t.numpy().astype("D") for t in ms.linalg.general_eig(ms.tensor(a))]
    assert np.max(np.abs(a @ v - v * w[:, None])) < 2e-5
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=4e-7)
    from scipy.optimize import linear_sum_assignment

    for ref, values in zip(np.linalg.eigvals(a.astype("d")), w):
        d = np.abs(ref[:, None] - values)
        assert d[linear_sum_assignment(d)].max() < 1e-4


def test_ilu_no_fill():
    from scipy.sparse import csr_matrix

    a = np.array([[5.0, 1, 0, 2], [1, 4, 2, 0], [0, 2, 3, 1], [2, 0, 1, 6]])
    host = csr_matrix(a)
    x = ms.sparse.CSR(host.data, host.indices, host.indptr, a.shape)
    lu = csr_matrix(
        (x.ilu0().numpy(), host.indices, host.indptr), a.shape
    ).toarray()
    product = (np.eye(4) + np.tril(lu, -1)) @ np.triu(lu)
    np.testing.assert_allclose(product[a != 0], a[a != 0], atol=1e-6)
    assert np.any(product[a == 0] != 0)
    np.testing.assert_array_equal((x @ ms.ones(4)).numpy(), a.sum(1))
    with pytest.raises(ArithmeticError):
        ms.sparse.CSR([2, 3], [1, 0], [0, 1, 2], (2, 2)).ilu0()
    with pytest.raises(ms.errors.ShapeError):
        ms.sparse.CSR([1, 2, 3], [0, 0, 1], [0, 2, 3], (2, 2)).ilu0()


def test_panel_policy(tmp_path):
    policy, reports = ms.scheduling.calibrate(4, 33, 3, lu=True)
    assert set(reports["lu"]["median_us"]) == {"panel8", "panel16"}
    assert "lu8" not in policy.parallel_ops
    policy.save(tmp_path / "lu.json")
    fleet = ms.scheduling.ScheduleSet(tmp_path)
    for x in (ms.eye(5), ms.randn(4, 33, 33, seed=2)):
        ms.testing.assert_same_bits(fleet.lu(x)[0], ms.linalg.batched_lu(x)[0])

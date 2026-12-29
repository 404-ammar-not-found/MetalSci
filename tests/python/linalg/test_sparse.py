import numpy as np
import pytest

import metalsci as ms


def test_sparse_duplicates_and_empty_rows():
    a = ms.sparse.coo([2, 3, 1], [2, 0, 2], [1, 0, 1], (3, 2))
    assert a.index_dtype == np.int32 and a.nnz == 3
    v = np.arange(10, dtype="f").reshape(2, 5)
    out = ms.empty((3, 5))
    assert a.matmul(ms.tensor(v), out=out) is out
    ms.testing.assert_same_bits(
        out, np.array([[3, 0], [0, 0], [0, 3]], "f") @ v
    )
    assert (ms.sparse.coo([], [], [], (4, 2)) @ ms.ones(2)).sum() == 0


@pytest.mark.parametrize("jacobi", [False, True])
def test_cg(jacobi):
    n = 781
    matrix = (
        np.diag(np.linspace(3.0, 5.0, n)) - np.eye(n, k=1) - np.eye(n, k=-1)
    )
    rows, cols = matrix.nonzero()
    a = ms.sparse.coo(matrix[rows, cols], rows, cols, matrix.shape)
    b = np.random.default_rng(43).standard_normal(n, dtype="f")
    x = ms.sparse.cg(a, ms.tensor(b), jacobi=jacobi, rtol=2e-6).numpy()
    assert np.linalg.norm(matrix @ x - b) < 3e-6 * np.linalg.norm(b)
    assert ms.sparse.cg(a, ms.zeros(n)).sum() == 0
    with pytest.raises(ms.errors.ExecutionError, match="converge"):
        ms.sparse.cg(a, ms.tensor(b), maxiter=1)


@pytest.mark.parametrize("scale", [1e-25, 1.0, 1e20])
def test_cg_info(scale):
    a = ms.sparse.CSR([4, 1, 1, 3], [0, 1, 0, 1], [0, 2, 4], (2, 2))
    b = ms.tensor([scale, 2 * scale])
    for cap, converged in [(1, False), (100, True)]:
        info = ms.sparse.cg(a, b, maxiter=cap, return_info=True)
        assert info.converged == converged and info.iterations <= cap
        assert info.status == ("converged" if converged else "maxiter")
        residual = (
            b.numpy().astype(float)
            - np.array([[4.0, 1.0], [1.0, 3.0]]) @ info.solution.numpy()
        )
        assert (
            abs(np.linalg.norm(residual) - info.residual_norm) < 1e-6 * scale
        )


@pytest.mark.parametrize("width", [3, 4, 8, 16, 32, 33])
def test_sparse_packed_order(width):
    rng = np.random.default_rng(39)
    rows = np.repeat([1, 3, 5], [2, 128, 1])
    a = ms.sparse.coo(
        rng.normal(size=len(rows)),
        rows,
        rng.integers(0, 17, len(rows)),
        (8, 17),
    )
    x = rng.normal(size=(17, width)).astype("f")
    actual = (a @ ms.tensor(x)).numpy()
    serial = np.stack([(a @ ms.tensor(col)).numpy() for col in x.T], axis=1)
    ms.testing.assert_same_bits(actual, serial)


def test_invalid_sparse():
    for ptr, col in [
        ([0, 2, 1], [1]),
        ([0, 0, 1], [2]),
        ([0, 0, 1], [2**32]),
        ([1, 1, 1], [1]),
    ]:
        with pytest.raises(ms.errors.ShapeError):
            ms.sparse.CSR([1], col, ptr, (2, 2))
    with pytest.raises(ms.errors.ExecutionError):
        ms.sparse.cg(ms.sparse.coo([-1], [0], [0], (1, 1)), ms.ones(1))

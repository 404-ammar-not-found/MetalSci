import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize(
    "shape", [(4, 7), (12, 5, 32), (7, 32, 16), (4, 1, 4)]
)
def test_thin_multi_rhs(shape):
    rng = np.random.default_rng(2026)
    a = rng.standard_normal(shape, dtype="f")
    b = rng.standard_normal((*shape[:-1], 4), dtype="f")
    b[..., 1] *= 1e-20
    b[..., 2] *= 1e20
    if a.ndim == 3:
        a[0] = 0
        a[1] = 1
    x = ms.tensor(a)
    if shape[-2] >= shape[-1]:
        q, r = [z.numpy().astype("d") for z in ms.linalg.reduced_qr(x)]
        np.testing.assert_allclose(q @ r, a, rtol=5e-6, atol=5e-6)
        gram = q.swapaxes(-1, -2) @ q
        np.testing.assert_allclose(
            gram, np.broadcast_to(np.eye(shape[-1]), gram.shape), atol=3e-6
        )
    u, s, vh = [z.numpy().astype("d") for z in ms.linalg.thin_svd(x)]
    np.testing.assert_allclose(
        (u * s[..., None, :]) @ vh, a, rtol=8e-6, atol=1e-5
    )
    np.testing.assert_allclose(
        s, np.linalg.svd(a.astype("d"), compute_uv=False), rtol=1e-5, atol=1e-5
    )
    result = ms.linalg.batched_lstsq(x, ms.tensor(b)).numpy()
    expected = np.linalg.pinv(
        a.astype("d"), rcond=max(shape[-2:]) * 2**-23
    ) @ b.astype("d")
    error = np.linalg.norm(result - expected, axis=-2)
    assert (
        np.max(error / np.maximum(np.linalg.norm(expected, axis=-2), 1e-30))
        < 2e-5
    )
    with pytest.raises(ms.errors.ShapeError):
        ms.linalg.batched_lstsq(x, ms.ones((*shape[:-1], 4, 2)))


@pytest.mark.parametrize("n", range(1, 9))
def test_general_eigenvectors(n):
    a = np.random.default_rng(n).normal(size=(24, n, n)).astype("f")
    a[0] = 0
    a[1] = np.eye(n)
    a[2] = np.triu(a[2])
    if n >= 2:
        a[3] = np.roll(np.eye(n), 1, axis=0)
    w, v = [z.numpy().astype("D") for z in ms.linalg.general_eig(ms.tensor(a))]
    np.testing.assert_allclose(a @ v, v * w[:, None], atol=1e-5, rtol=5e-6)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=3e-7)
    from scipy.optimize import linear_sum_assignment

    for ref, values in zip(np.linalg.eigvals(a.astype("d")), w):
        distance = np.abs(ref[:, None] - values)
        assert np.max(distance[linear_sum_assignment(distance)]) < 3e-5
    with pytest.raises(ArithmeticError):
        ms.linalg.general_eig(ms.full((n, n), np.nan))


@pytest.mark.parametrize("m,n", [(1, 1), (6, 2), (12, 7), (16, 16)])
@pytest.mark.parametrize("scale", [1.0, 1e-20, 1e20])
def test_rectangular(m, n, scale):
    rng = np.random.default_rng(251 + m)
    host = rng.normal(size=(12, m, n)).astype("f")
    host[0] = 0
    host[1] = 1
    if n > 1:
        host[2, :, 0] = host[2, :, 1]
    x = ms.tensor(host * scale)
    a = x.numpy().astype("d") / scale
    q, r = [z.numpy().astype("d") for z in ms.linalg.reduced_qr(x)]
    u, s, vt = [z.numpy().astype("d") for z in ms.linalg.batched_svd(x)]
    assert q.shape == u.shape == a.shape and not np.any(np.tril(r, -1))
    for basis in (q, u, vt):
        err = basis.transpose(0, 2, 1) @ basis - np.eye(n)
        assert abs(err).max() < 5e-6
    np.testing.assert_allclose((q @ r) / scale, a, atol=8e-6, rtol=5e-6)
    np.testing.assert_allclose(
        s / scale, np.linalg.svd(a, compute_uv=False), atol=1e-5, rtol=5e-6
    )
    np.testing.assert_allclose(
        ((u * s[:, None]) @ vt) / scale, a, atol=1e-5, rtol=5e-6
    )
    b = rng.normal(size=(12, m)).astype("f") * scale
    actual = ms.linalg.batched_lstsq(x, ms.tensor(b)).numpy()
    expected = np.stack(
        [
            np.linalg.lstsq(mat, y, rcond=m * 2**-23)[0]
            for mat, y in zip(a, b.astype("d") / scale)
        ]
    )
    error = np.linalg.norm(actual - expected, axis=1) / np.maximum(
        1.0, np.linalg.norm(expected, axis=1)
    )
    assert error.max() < 8e-5


def test_eigenpairs_and_cutoff():
    a = np.array(
        [
            [[0, -1], [1, 0]],
            [[3, 2], [1, 4]],
            [[2, 1], [0, 2]],
            np.eye(2),
            np.zeros((2, 2)),
        ]
    )
    w, v = [
        z.numpy().astype("complex128")
        for z in ms.linalg.batched_eig(ms.tensor(a))
    ]
    np.testing.assert_allclose(a @ v, v * w[:, None], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=2e-7)
    np.testing.assert_allclose(np.sort_complex(w[0]), [-1j, 1j])
    x = ms.tensor(np.diag([1.0, 0.0001]))
    y = ms.linalg.batched_lstsq(x, ms.ones(2), rcond=0.01)
    np.testing.assert_array_equal(y.numpy(), [1.0, 0.0])
    with pytest.raises(ValueError):
        ms.linalg.batched_lstsq(x, ms.ones(2), rcond=-1.0)
    with pytest.raises(ArithmeticError):
        ms.linalg.batched_lstsq(x, ms.tensor([1.0, np.nan]))
    with pytest.raises(ArithmeticError):
        ms.linalg.batched_svd(ms.tensor([[np.inf]]))
    with pytest.raises(ms.errors.ShapeError):
        ms.linalg.batched_svd(ms.ones((2, 3)))
    with pytest.raises(ms.errors.ShapeError):
        ms.linalg.reduced_qr(ms.ones((33, 1)))
    with pytest.raises(ms.errors.ShapeError):
        ms.linalg.batched_eig(ms.eye(3))


@pytest.mark.parametrize("n", range(2, 9))
@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
def test_small_factors(n, scale):
    rng = np.random.default_rng(2026 + n)
    a = rng.standard_normal((35, n, n))
    a[0] = 0
    a[1] = np.eye(n)
    a[2] = 1
    a = (a * scale).astype("f")
    x = ms.tensor(a)
    q, r = [v.numpy().astype("d") for v in ms.linalg.batched_qr(x)]
    np.testing.assert_array_equal(np.tril(r, -1), 0)
    np.testing.assert_allclose(
        q @ r / scale, a.astype("d") / scale, atol=5e-6, rtol=5e-6
    )
    np.testing.assert_array_equal(x.numpy(), a)
    lower = np.tril(a.astype("d"))
    ref = (lower + np.tril(lower, -1).transpose(0, 2, 1)) / scale
    rows, cols = np.triu_indices(n, 1)
    a[:, rows, cols] = np.nan
    w, v = [
        z.numpy().astype("d") for z in ms.linalg.batched_eigh(ms.tensor(a))
    ]
    assert np.all(np.diff(w, axis=-1) >= 0)
    np.testing.assert_allclose(
        w / scale, np.linalg.eigvalsh(ref), atol=5e-6, rtol=5e-6
    )
    np.testing.assert_allclose(
        ref @ v, v * (w[:, None, :] / scale), atol=6e-6, rtol=5e-6
    )
    for matrix in (q, v):
        assert (
            np.max(np.abs(matrix.transpose(0, 2, 1) @ matrix - np.eye(n)))
            < 5e-6
        )


@pytest.mark.parametrize("fn", [ms.linalg.batched_eigh, ms.linalg.batched_qr])
def test_factor_guards(fn):
    with pytest.raises(TypeError):
        fn(np.eye(3))
    for shape in [(1,), (1, 1), (2, 3), (9, 9)]:
        with pytest.raises(ms.errors.ShapeError):
            fn(ms.ones(shape))
    with pytest.raises(ArithmeticError):
        fn(ms.tensor([[1, 0], [np.inf, 1]]))
    x = ms.eye(3)
    assert fn(x)[1].shape == (3, 3)
    x.close()
    with pytest.raises(ms.errors.ClosedTensorError):
        fn(x)

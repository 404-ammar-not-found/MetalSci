import numpy as np
import pytest

import metalsci as ms


def no_read(*args):
    pytest.fail("unexpected host read")


@pytest.mark.parametrize(
    "n,d,outputs,bias",
    [
        (257, 19, 3, True),
        (61, 7, 1, False),
        (4103, 32, 2, False),
        (512, 255, 9, True),
    ],
)
def test_batched_cholesky(n, d, outputs, bias, monkeypatch):
    pytest.importorskip("sklearn", minversion="1.6")
    from metalsci import ml

    rng = np.random.default_rng(71)
    x = rng.normal(size=(3, n, d))
    y = rng.normal(size=(3, n, outputs))
    design = np.concatenate((x, np.ones((3, n, 1))), axis=2) if bias else x
    xt = design.swapaxes(1, 2)
    ref = np.linalg.solve(xt @ design + np.diag([2] * d + [0] * bias), xt @ y)
    a, b = ms.tensor(x), ms.tensor(y.squeeze(-1) if outputs == 1 else y)
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        patch.setattr(ms.DeviceBuffer, "upload", no_read)
        weights = ml.fit_resident(
            a, b, solver="cholesky", fit_intercept=bias, l2=2
        )
    np.testing.assert_allclose(weights.numpy(), ref, atol=3e-6)
    plan = ml.RidgePlan(x, y, fit_intercept=bias, l2=2)
    np.testing.assert_allclose(plan.fit(x, y, device="cpu"), ref, atol=3e-6)


def test_ridge_plan():
    pytest.importorskip("sklearn", minversion="1.6")
    from metalsci import ml

    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(513, 12)), rng.normal(size=513)
    plan = ml.RidgePlan(x, y)
    assert plan.device == "cpu"
    times = plan.calibrate(x, y, reps=3)
    assert plan.device == min(times, key=times.__getitem__)
    w = plan.fit(x, y, device="metal")
    np.testing.assert_allclose(plan.fit(x, 2 * y), 2 * w, atol=1e-6)
    with pytest.raises(ValueError):
        plan.fit(x.T, y)
    with pytest.raises(np.linalg.LinAlgError):
        ml.fit_resident(ms.zeros((10, 3)), ms.ones((10,)), solver="cholesky")
    with pytest.raises(ValueError):
        ml.fit_resident(ms.ones((10, 256)), ms.ones((10,)), solver="cholesky")


def test_jacobi_pcg():
    diag = np.logspace(-4, 4, 32, dtype="f")
    result = ms.optimize.conjugate_gradient(
        lambda x, a: x * a,
        ms.ones(diag.shape),
        ms.tensor(diag),
        steps=1,
        inverse_diagonal=ms.tensor(1 / diag),
    )
    np.testing.assert_allclose(result.numpy(), 1 / diag, rtol=1e-6)


def test_gradient_replay(monkeypatch):
    calls = []

    def gradient(p, target):
        calls.append(1)
        return (p - target) * (p * p + 1).sqrt()

    initial = ms.zeros((200, 2))
    target = ms.ones(initial.shape)
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        result = ms.optimize.gradient_descent(
            gradient, initial, target, learning_rate=0.1, steps=400
        )
    assert calls == [1]
    np.testing.assert_allclose(result.numpy(), 1, atol=1e-6)
    np.testing.assert_array_equal(initial.numpy(), 0)
    with pytest.raises(ValueError):
        ms.optimize.gradient_descent(
            lambda x: x.sum(0), initial, learning_rate=0.1, steps=2
        )
    with pytest.raises(ValueError):
        ms.optimize.gradient_descent(
            lambda x: x, initial, learning_rate=np.nan, steps=1
        )


@pytest.mark.parametrize(
    "loss,intercept",
    [("logistic", True), ("squared", True), ("squared", False)],
)
def test_resident_training(monkeypatch, loss, intercept):
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.linear_model import LogisticRegression, Ridge

    from metalsci import ml

    rng = np.random.default_rng(71)
    x = rng.normal(size=(512, 7))
    if loss == "logistic":
        y = (x[:, 0] + rng.normal(size=len(x)) > 0).astype(float)
        ref = LogisticRegression(tol=1e-10).fit(x, y)
    else:
        y = rng.normal(size=(512, 3)) + 0.25
        ref = Ridge(fit_intercept=intercept).fit(x, y)
    expected = ref.coef_.T
    if intercept:
        expected = np.vstack([expected, ref.intercept_])
    features, targets = ms.tensor(x), ms.tensor(y)
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        patch.setattr(ms.DeviceBuffer, "upload", no_read)
        w = ml.fit_resident(
            features,
            targets,
            loss=loss,
            l2=1,
            learning_rate=0.8,
            steps=200,
            fit_intercept=intercept,
        )
    np.testing.assert_allclose(w.numpy(), expected, atol=3e-6)
    assert w.shape == expected.shape


@pytest.mark.parametrize("n,d", [(17, 9), (512, 13), (1050, 256)])
def test_cg_ridge(n, d, monkeypatch):
    pytest.importorskip("sklearn", minversion="1.6")
    from metalsci import ml

    rng = np.random.default_rng(25)
    x = rng.normal(size=(n, d))
    y = rng.normal(size=(n, 3))
    y[:, 1] = 0
    design = np.column_stack((x, np.ones(n)))
    expected = np.linalg.solve(
        design.T @ design + np.diag([2] * d + [0]), design.T @ y
    )
    data, targets = ms.tensor(x), ms.tensor(y)
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        weights = ml.fit_resident(data, targets, solver="cg", l2=2, steps=30)
    np.testing.assert_allclose(weights.numpy(), expected, atol=6e-6)
    with pytest.raises(ValueError):
        ml.fit_resident(data, targets, loss="logistic", solver="cg")


def test_resident_solvers(monkeypatch):
    target = ms.randn(128, seed=9)
    diagonal = ms.tensor(np.linspace(1, 12, 128))
    rhs = target * diagonal
    initial = ms.zeros(target.shape)
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        cg = ms.optimize.conjugate_gradient(
            lambda p, a: p * a, rhs, diagonal, steps=32, rtol=1e-7
        )
        solution = ms.optimize.lbfgs_metal(
            lambda p, t, a: (p - t) * (p - t) * a * 0.5,
            lambda p, t, a: (p - t) * a,
            initial,
            target,
            diagonal,
            history=3,
        )
    for result in (cg, solution):
        np.testing.assert_allclose(result.numpy(), target.numpy(), atol=4e-6)
    np.testing.assert_array_equal(initial.numpy(), 0)
    with pytest.raises(ValueError):
        ms.optimize.conjugate_gradient(lambda x: x.sum(0), initial, steps=1)
    with pytest.raises(ValueError):
        ms.optimize.lbfgs_metal(
            lambda x: x * x, lambda x: x * 2, initial, history=0
        )


def test_wide_training_step():
    pytest.importorskip("sklearn", minversion="1.6")
    from metalsci import ml

    x = np.random.default_rng(1).normal(size=(5, 10))
    y = np.arange(5)
    weights = ml.fit_resident(
        ms.tensor(x), ms.tensor(y), steps=1, learning_rate=0.1
    )
    expected = 0.1 * np.column_stack([x, np.ones(5)]).T @ y / 5
    np.testing.assert_allclose(weights.numpy()[:, 0], expected, atol=2e-7)


def test_dynamic_unary_retrace():
    fn = ms.compile(lambda x: (x.exp() + 1).sqrt(), dynamic=True)
    for n in (3, 11):
        x = np.linspace(-3, 3, n)
        np.testing.assert_allclose(
            fn(ms.tensor(x)).numpy(), np.sqrt(np.exp(x) + 1), rtol=2e-6
        )


def test_ivf(monkeypatch):
    rng = np.random.default_rng(49)
    x = rng.normal(size=(513, 12))
    q = x[:25].copy()
    expected = ms.neighbors.FlatIndex(x).search(q, 10)
    idx = ms.neighbors.IVFIndex(x, n_lists=8, seed=3)
    x[:] = 0
    assert np.array_equal(idx.search(q, 3)[1][:, 0], np.arange(len(q)))
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        dist, ids = idx.search(ms.tensor(q), 10, n_probe=8)
    np.testing.assert_array_equal(ids.numpy(), expected[1])
    np.testing.assert_array_equal(dist.numpy(), expected[0])
    with pytest.raises(ValueError):
        idx.search(q, n_probe=9)
    tiny = ms.neighbors.IVFIndex([[1], [2], [2], [3]], n_lists=4)
    np.testing.assert_array_equal(tiny.search([[2]], 4)[1], [[1, 2, 0, 3]])


@pytest.mark.parametrize(
    "eps,minimum", [(0.05, 1), (0.45, 5), (1.1, 10), (10, 400)]
)
def test_gpu_connected_components(eps, minimum):
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.cluster import DBSCAN

    from metalsci import manifold

    x = np.random.default_rng(17).normal(size=(320, 2))
    x[0] = x[1]
    ref = DBSCAN(eps=eps, min_samples=minimum).fit(x)
    fit = manifold.DBSCAN(eps=eps, min_samples=minimum).fit_metal(x)
    np.testing.assert_array_equal(
        fit.core_sample_indices_, ref.core_sample_indices_
    )
    np.testing.assert_array_equal(fit.labels_, ref.labels_)


@pytest.mark.parametrize("method", ["leaf", "eom"])
def test_metal_tree(method):
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.cluster import HDBSCAN
    from sklearn.datasets import make_blobs
    from sklearn.metrics import adjusted_rand_score

    from metalsci import manifold

    x, _ = make_blobs(n_samples=544, n_features=5, centers=5, random_state=5)
    kwargs = dict(
        min_cluster_size=30, min_samples=6, cluster_selection_method=method
    )
    fit = manifold.HDBSCAN(**kwargs).fit_metal(x)
    ref = HDBSCAN(**kwargs).fit(x)
    assert adjusted_rand_score(fit.labels_, ref.labels_) == 1
    np.testing.assert_allclose(
        fit.probabilities_, ref.probabilities_, atol=2e-6
    )
    with pytest.raises(ValueError):
        manifold.HDBSCAN(min_samples=33).fit_metal(x)


def test_sparse_density_overflow_and_tree(monkeypatch):
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.cluster import DBSCAN

    from metalsci import manifold

    x = np.repeat([[0.0], [1.0], [2.0], [8.0]], [100, 5, 100, 2], axis=0)
    monkeypatch.setattr(manifold, "cdist", no_read)
    ref = DBSCAN(eps=1, min_samples=75).fit(x)
    fit = manifold.DBSCAN(eps=1, min_samples=75).fit_metal(x)
    np.testing.assert_array_equal(fit.labels_, ref.labels_)
    np.testing.assert_array_equal(
        fit.core_sample_indices_, ref.core_sample_indices_
    )
    fit = manifold.HDBSCAN(min_samples=3).fit_metal(x)
    assert len(fit.labels_) == len(x)


def test_tree_traversal_with_ties():
    pytest.importorskip("sklearn", minversion="1.6")
    from metalsci.manifold import _tree_order

    edges = np.array([[2, 3, 2], [3, 4, 1], [0, 2, 2], [1, 0, 2]])
    for order in (edges, edges[::-1]):
        np.testing.assert_array_equal(_tree_order(order), edges[[3, 2, 0, 1]])


@pytest.mark.parametrize("width", [4, 64, 128])
@pytest.mark.parametrize("k", [1, 10, 32])
def test_l2_tiles(width, k):
    rng = np.random.default_rng(45)
    x = rng.integers(-1, 2, size=(517, width)).astype("f")
    x[500:] = x[0]
    q = x[:11]
    d = np.linalg.norm(q[:, None] - x, axis=2)
    values, ids = ms.neighbors.FlatIndex(x).search(q, k)
    np.testing.assert_array_equal(ids, np.argsort(d, kind="stable")[:, :k])
    np.testing.assert_allclose(
        values, np.take_along_axis(d, ids, 1), rtol=1e-6
    )


def test_ivf_resident_training(monkeypatch):
    x = np.random.default_rng(67).normal(size=(2081, 16))
    data = ms.tensor(x)
    with monkeypatch.context() as patch:
        patch.setattr(ms.DeviceBuffer, "download", no_read)
        idx = ms.neighbors.IVFIndex(data, n_lists=17, max_iter=4)
    data.close()
    expected = ms.neighbors.FlatIndex(x).search(x[:9], 32)
    result = idx.search(x[:9], 32, n_probe=17)
    for a, b in zip(result, expected):
        np.testing.assert_array_equal(a, b)


def test_metal_layout():
    pytest.importorskip("umap")
    from sklearn.datasets import make_blobs
    from sklearn.manifold import trustworthiness

    from metalsci import manifold

    x, _ = make_blobs(n_samples=300, n_features=6, centers=4, random_state=7)
    coords = manifold.umap_metal(x, random_state=2)
    assert coords.shape == (300, 2)
    assert trustworthiness(x, coords) > 0.9
    np.testing.assert_array_equal(
        manifold.umap_metal(x, random_state=2), coords
    )
    with pytest.raises(ValueError):
        manifold.umap_metal(x, negative_sample_rate=0)

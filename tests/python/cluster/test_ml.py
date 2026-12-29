import numpy as np
import pytest

import metalsci as ms

pytest.importorskip("sklearn", minversion="1.6")
from sklearn import (
    cluster,
    decomposition,
    linear_model,
    metrics,
    neighbors,
    preprocessing,
)
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.random_projection import GaussianRandomProjection

from metalsci import manifold, ml


@pytest.fixture
def x():
    return np.random.default_rng(5).normal(size=(64, 6))


@pytest.mark.parametrize(
    "estimator,reference",
    [
        (ml.StandardScaler(), preprocessing.StandardScaler()),
        (
            ml.MinMaxScaler((-2, 2), clip=True),
            preprocessing.MinMaxScaler((-2, 2), clip=True),
        ),
        (ml.Normalizer(), preprocessing.Normalizer()),
        (ml.PCA(3, whiten=True), decomposition.PCA(3, whiten=True)),
        (
            ml.IncrementalPCA(3, batch_size=12),
            decomposition.IncrementalPCA(3, batch_size=12),
        ),
        (
            ml.GaussianRandomProjection(3, random_state=4),
            GaussianRandomProjection(3, random_state=4),
        ),
    ],
)
def test_transforms(estimator, reference, x):
    x[0] = 0
    np.testing.assert_allclose(
        clone(estimator).fit(x).transform(x),
        reference.fit(x).transform(x),
        atol=3e-6,
    )


@pytest.mark.parametrize(
    "name", ["LinearRegression", "Ridge", "LogisticRegression"]
)
def test_regression(name, x):
    y = (
        (x[:, 0] > 0).astype(int)
        if name == "LogisticRegression"
        else x[:, :2] * 2
    )
    model = getattr(ml, name)().fit(x, y)
    ref = getattr(linear_model, name)().fit(x, y)
    np.testing.assert_allclose(model.predict(x), ref.predict(x), atol=2e-6)
    if name == "LogisticRegression":
        np.testing.assert_allclose(
            model.predict_proba(x), ref.predict_proba(x), atol=2e-6
        )


@pytest.mark.parametrize("classes", [2, 3])
def test_logistic_metal(x, classes):
    labels = np.arange(len(x)) % classes
    model = ml.LogisticRegression(tol=1e-5).fit_metal(x, labels)
    ref = linear_model.LogisticRegression(tol=1e-7).fit(x, labels)
    np.testing.assert_allclose(
        model.predict_proba(x), ref.predict_proba(x), atol=2e-4
    )


@pytest.mark.parametrize("name", ["LinearRegression", "Ridge"])
@pytest.mark.parametrize("intercept", [False, True])
def test_linear_metal(x, name, intercept):
    y = x[:, :2] * 3 + 2
    model = getattr(ml, name)(fit_intercept=intercept).fit_metal(x, y)
    ref = getattr(linear_model, name)(fit_intercept=intercept).fit(x, y)
    np.testing.assert_allclose(model.predict(x), ref.predict(x), atol=5e-6)


def test_pipeline_and_metrics(x):
    y = x[:, 0] > 0
    train, test, a, b = ml.train_test_split(x, y, random_state=5, stratify=y)
    model = make_pipeline(
        ml.StandardScaler(), ml.PCA(4), ml.LogisticRegression()
    )
    search = GridSearchCV(
        model, {"pca__n_components": [3, 4]}, cv=2, error_score="raise"
    ).fit(train, a)
    report = ml.classification_metrics(b, search.predict(test))
    assert report["accuracy"] == search.score(test, b)
    assert report["confusion_matrix"].sum() == len(b)
    assert ml.regression_metrics(x, x) == dict(mse=0, mae=0, r2=1)


def test_randomized_low_rank_and_tall_qr(x):
    q, r = ms.linalg.tall_qr(x, block_rows=9)
    np.testing.assert_allclose(q.T @ q, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(q @ r, x, atol=1e-12)
    a = x[:, :3] @ x[:12, :3].T
    u, s, v = ml.randomized_svd(a, 3, oversamples=1, random_state=8)
    np.testing.assert_allclose((u * s) @ v, a, atol=5e-6)
    np.testing.assert_allclose(ms.linalg.lstsq(q, x)[0], r, atol=1e-12)


def test_kernel_estimators(x):
    a = ml.KernelPCA(3, gamma=0.2).fit_transform(x)
    b = decomposition.KernelPCA(3, gamma=0.2, kernel="rbf").fit_transform(x)
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=3e-6)
    y = np.sin(x[:, 0])
    gp = ml.GaussianProcessRegressor(
        alpha=0.02, length_scale=1.5, normalize_y=True
    ).fit(x, y)
    ref = GaussianProcessRegressor(
        RBF(1.5), alpha=0.02, normalize_y=True, optimizer=None
    ).fit(x, y)
    for kw in (dict(return_std=True), dict(return_cov=True)):
        for actual, expected in zip(
            gp.predict(x[:6], **kw), ref.predict(x[:6], **kw)
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_density_graph_and_clusters(x):
    x[32:] += 10
    x[1] = x[0]
    graph = manifold.radius_graph(x, 0, block_size=7)
    assert graph.nnz == len(x) + 2
    for cls, kw in [
        ("DBSCAN", dict(eps=3)),
        ("HDBSCAN", dict(min_cluster_size=6)),
    ]:
        expected = getattr(cluster, cls)(**kw).fit_predict(x)
        actual = getattr(manifold, cls)(**kw).fit_predict(x)
        assert metrics.adjusted_rand_score(expected, actual) == 1
    a = manifold.LocalOutlierFactor(7).fit(x)
    b = neighbors.LocalOutlierFactor(7).fit(x)
    np.testing.assert_allclose(
        a.negative_outlier_factor_, b.negative_outlier_factor_, rtol=2e-6
    )
    options = dict(n_components=2, covariance_type="spherical", random_state=2)
    np.testing.assert_array_equal(
        manifold.GaussianMixture(**options).fit(x).predict(x),
        GaussianMixture(**options).fit(x).predict(x),
    )


def test_tsne(x):
    coords = manifold.tsne(x, perplexity=5, max_iter=250, random_state=1)
    assert coords.shape == (64, 2) and np.isfinite(coords).all()


def test_umap_duplicate_neighbors(monkeypatch):
    umap = pytest.importorskip("umap")
    x = np.array([[0], [0], [0], [0], [1], [2]], dtype=np.float32)
    monkeypatch.setattr(
        umap.UMAP, "fit_transform", lambda self, data: self.precomputed_knn
    )
    ids, distances, _ = manifold.umap(x, n_neighbors=3)
    expected = np.array(
        [[0, 1, 2], [1, 0, 2], [2, 0, 1], [3, 0, 1], [4, 0, 1], [5, 4, 0]]
    )
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(
        distances, np.abs(x[:, 0, None] - x[expected, 0])
    )


def test_umap_and_approximate(x):
    pytest.importorskip("umap")
    coords = manifold.umap(x, n_neighbors=8, random_state=8, n_epochs=15)
    assert coords.shape == (64, 2) and np.isfinite(coords).all()
    idx = manifold.ApproximateIndex(x, n_neighbors=12, random_state=3)
    scores, ids = idx.search(x[:6], k=3)
    np.testing.assert_array_equal(ids[:, 0], np.arange(6))
    np.testing.assert_allclose(
        scores, np.linalg.norm(x[:6, None] - x[ids], axis=2), atol=1e-6
    )

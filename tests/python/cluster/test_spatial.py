import numpy as np
import pytest
from scipy.spatial.distance import cdist

import metalsci as ms
from metalsci.errors import ShapeError
from metalsci.neighbors import (
    FlatIndex,
    KNeighborsClassifier,
    KNeighborsRegressor,
)


@pytest.mark.parametrize(
    "metric", ["sqeuclidean", "euclidean", "cosine", "inner_product"]
)
@pytest.mark.parametrize("count", [7, 1025])
def test_pairs_and_search(metric, count):
    rng = np.random.default_rng(17)
    q = rng.normal(size=(9, 27)).astype("f")
    db = rng.normal(size=(count, 27)).astype("f")
    reverse = metric == "inner_product"
    expected = q.astype(float) @ db.T if reverse else cdist(q, db, metric)
    np.testing.assert_allclose(
        ms.spatial.cdist(q, db, metric), expected, rtol=2e-6, atol=3e-6
    )
    scores, ids = FlatIndex(db, metric=metric).search(q, k=7)
    order = np.argsort(-expected if reverse else expected, kind="stable")[
        :, :7
    ]
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_allclose(
        scores, np.take_along_axis(expected, order, 1), rtol=3e-6
    )
    assert scores.dtype == np.float32 and ids.dtype == np.int32


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize(
    "n,k", [(1, 1), (32, 32), (256, 3), (257, 32), (4099, 9)]
)
def test_stable_selection(largest, n, k):
    x = np.random.default_rng(9).integers(-4, 5, size=(2, 3, n))
    values, ids = ms.topk(x, k, largest=largest)
    order = np.argsort(-x if largest else x, kind="stable")[..., :k]
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_array_equal(values, np.take_along_axis(x, order, -1))


def test_resident_snapshot_and_ties(monkeypatch):
    db = ms.tensor(np.ones((513, 5)))
    q = ms.ones((2, 5))
    with monkeypatch.context() as patch:

        def no_download(self):
            pytest.fail("resident search read back a tensor")

        patch.setattr(ms.Tensor, "numpy", no_download)
        patch.setattr(ms.IntTensor, "numpy", no_download)
        idx = FlatIndex(db)
        db.close()
        values, ids = idx.search(q, 4)
        pairs = ms.spatial.cdist(q, np.ones((6, 5)))
        _, selected = ms.topk(pairs, 4, largest=False)
    np.testing.assert_array_equal(values.numpy(), np.zeros((2, 4)))
    np.testing.assert_array_equal(ids.numpy(), np.tile(np.arange(4), (2, 1)))
    np.testing.assert_array_equal(selected.numpy(), ids.numpy())


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean"])
@pytest.mark.parametrize("shift", [0, 1e5, 1e19])
def test_screened_search(metric, shift):
    rng = np.random.default_rng(4099)
    db = (rng.standard_normal((4099, 128)) + shift).astype("f")
    db[255:279] = db[0]
    q = db[:37].copy()
    q[1:] += rng.standard_normal(q[1:].shape).astype("f") * 0.01
    index = FlatIndex(ms.tensor(db), metric=metric)
    expected = ms.spatial.cdist(q, db, metric)
    for rows, k in ((1, 32), (37, 1), (37, 10), (37, 16)):
        scores, ids = index.search(ms.tensor(q[:rows]), k)
        order = np.argsort(expected[:rows], kind="stable")[:, :k]
        np.testing.assert_array_equal(ids.numpy(), order)
        np.testing.assert_array_equal(
            scores.numpy(), np.take_along_axis(expected[:rows], order, 1)
        )


def test_screened_invalid_candidate():
    db = np.zeros((4096, 128), dtype="f")
    db[-1, -1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        FlatIndex(db).search(np.zeros((32, 128)), 5)


@pytest.mark.parametrize(
    "metric", ["euclidean", "sqeuclidean", "cosine", "inner_product"]
)
@pytest.mark.parametrize(
    "rows,count,width", [(1, 33, 7), (9, 519, 12), (37, 4099, 128)]
)
def test_search_replay(metric, rows, count, width):
    rng = np.random.default_rng(9)
    x = rng.standard_normal((count, width), dtype=np.float32)
    database = FlatIndex(x, metric=metric)
    plan = database.plan(rows, k=7)
    q = x[:rows].copy()
    expected = database.search(q, 7)
    del database
    ms.memory.empty_cache()
    original = plan.search(q)
    plan.search(-q)
    for split in (False, True):
        result, t = plan.profile(q, split=split)
        assert 0 <= t["gpu_ms"] and t["total_ms"] >= t["native_ms"]
        if split:
            assert t["gpu_ms"] == pytest.approx(
                sum(
                    t[key]
                    for key in (
                        "norms_ms",
                        "product_ms",
                        "selection_ms",
                        "merge_ms",
                    )
                )
            )
            if count < 256:
                assert t["merge_ms"] == 0
        else:
            assert "merge_ms" not in t
        for a, b, c in zip(result, original, expected):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, c)


def test_plan_reuses_outputs(monkeypatch):
    q = ms.ones((4, 3))
    plan = FlatIndex(np.ones((600, 3))).plan(4, 3)
    out = plan.search(q)
    with monkeypatch.context() as patch:

        def unexpected(*args, **kwargs):
            pytest.fail("unexpected transfer or allocation")

        for cls in (ms.Tensor, ms.IntTensor):
            patch.setattr(cls, "__init__", unexpected)
            patch.setattr(cls, "numpy", unexpected)
        patch.setattr(ms.DeviceBuffer, "upload", unexpected)
        result, times = plan.profile(q, out=out)
        assert times["download_ms"] == 0
        assert result[0] is out[0] and result[1] is out[1]
    np.testing.assert_array_equal(
        out[1].numpy(), np.tile(np.arange(3), (4, 1))
    )
    with pytest.raises(ShapeError):
        plan.search(q, out=(q, out[1]))
    with pytest.raises(ShapeError):
        plan.search(q, out=out[::-1])
    with pytest.raises(TypeError):
        plan.search(q.numpy(), out=out)


def test_plan_shared_across_threads():
    from concurrent.futures import ThreadPoolExecutor

    x = np.random.default_rng(8).standard_normal((1024, 16), dtype=np.float32)
    plan = FlatIndex(x).plan(4)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(plan.search, np.split(x[:64], 16)))
    np.testing.assert_array_equal(
        np.concatenate([ids[:, 0] for _, ids in results]), np.arange(64)
    )


def test_plan_errors_and_recovery():
    database = FlatIndex(np.ones((6, 3)), metric="cosine")
    for rows, k in ((0, 1), (1, 0), (2**31, 1), (1, 7)):
        with pytest.raises(ShapeError):
            database.plan(rows, k)
    plan = database.plan(2)
    with pytest.raises(ShapeError):
        plan.search(np.ones((3, 2)))
    with pytest.raises(ValueError, match="zero cosine"):
        plan.profile(np.zeros((2, 3)))
    np.testing.assert_array_equal(plan.search(np.ones((2, 3)))[1], [[0], [0]])


def test_nearest_prediction():
    x = [[-3], [-1], [1], [3]]
    labels = np.array(["b", "b", "a", "c"])
    model = KNeighborsClassifier(2).fit(x, labels)
    labels[:] = "x"
    np.testing.assert_array_equal(
        model.predict([[-2], [0], [2]]), ["b", "a", "a"]
    )
    model = KNeighborsRegressor(2).fit(x, [1, 2, 5, 9])
    np.testing.assert_allclose(
        model.predict(ms.tensor([[-2], [0], [2]])), [1.5, 3.5, 7]
    )


def test_lloyd_updates_and_final_reassignment():
    data = np.random.default_rng(53).normal(size=(1011, 7)).astype("f")
    initial = data[:5].copy()
    centers = initial.astype(float)
    for _ in range(3):
        labels = cdist(data, centers).argmin(1)
        centers = np.array(
            [data[labels == i].mean(0, dtype=float) for i in range(5)]
        )
    result = ms.cluster.kmeans(data, 5, initial=initial, max_iter=3, tol=0)
    assert result.iterations == 3
    np.testing.assert_array_equal(initial, data[:5])
    np.testing.assert_allclose(result.centers, centers, atol=2e-6)
    distances = cdist(data, centers, "sqeuclidean")
    np.testing.assert_array_equal(result.labels, distances.argmin(1))
    assert result.inertia == pytest.approx(distances.min(1).sum(), rel=1e-6)


def test_empty_cluster_and_seed_replay():
    result = ms.cluster.kmeans([[1], [1], [1]], 2, initial=[[1], [5]])
    np.testing.assert_array_equal(result.centers, [[1], [5]])
    assert result.inertia == 0 and result.iterations == 1
    x = [[1], [3], [1], [1], [3]]
    a, b = [ms.cluster.kmeans(x, 3, seed=7) for _ in range(2)]
    np.testing.assert_array_equal(a.labels, b.labels)
    assert a.inertia == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_scores(bad):
    with pytest.raises(ValueError):
        ms.topk([2, bad], 1)
    with pytest.raises(ValueError):
        FlatIndex([[1], [bad]]).search([[1]])
    with pytest.raises(ValueError):
        ms.spatial.cdist([[bad]], [[1]])


@pytest.mark.parametrize("k", [0, -1, 33, 100])
def test_selection_limits(k):
    with pytest.raises(ValueError):
        ms.topk(np.arange(65), k)
    with pytest.raises(ValueError):
        FlatIndex([[1], [2]]).search([[1]], k)


def test_kmeans_more_than_32_centers():
    x = np.arange(40, dtype=np.float32)[:, None]
    result = ms.cluster.kmeans(x, 40, initial=x[::-1])
    np.testing.assert_array_equal(result.labels, np.arange(39, -1, -1))
    assert result.inertia == 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        ms.spatial.cdist([[1]], [[1, 2]])
    with pytest.raises(ValueError):
        ms.spatial.cdist([[0]], [[1]], metric="cosine")
    with pytest.raises(ValueError):
        FlatIndex([[1]], metric="unknown")
    with pytest.raises(RuntimeError):
        KNeighborsClassifier().predict([[2]])
    with pytest.raises(ValueError):
        KNeighborsRegressor(1).fit([[2]], [1, 2])
    with pytest.raises(ValueError):
        ms.cluster.kmeans([[0], [1]], 2, initial=[[0]])
    with pytest.raises(ValueError):
        ms.cluster.kmeans([[0], [1]], 2, max_iter=0)

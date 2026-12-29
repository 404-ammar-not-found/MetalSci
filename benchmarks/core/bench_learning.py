"""End-to-end dense ML comparisons: python -m benchmarks.core.bench_learning."""

from argparse import ArgumentParser
from time import perf_counter

import faiss
import numpy as np
import scipy
import sklearn
from benchmarks._timing import measure
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.datasets import make_blobs
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

import metalsci as ms
from metalsci import manifold, ml


def report(calls, check):
    for name, fn in calls.items():
        start = perf_counter()
        result = fn()
        elapsed = (perf_counter() - start) * 1000
        print(f"{name}: first {elapsed:.3f} ms, {check(result, name)}")
    for name, row in measure(calls, 7).items():
        print(
            f"{name}: {row['median_us'] / 1000:.3f} ms median, {row['mad_us'] / 1000:.3f} ms MAD"
        )


def retrieval(clustered):
    n, d, q, k, lists = 16384, 64, 128, 10, 32
    rng = np.random.default_rng(48)
    data = rng.standard_normal((n + q, d), dtype=np.float32)
    if clustered:
        centers = rng.standard_normal((lists, d), dtype=np.float32)
        data += centers[rng.integers(lists, size=len(data))] * 2
    x, queries = data[:n], data[n:]
    search(x, queries, lists, k, "clustered" if clustered else "unstructured")


def search(x, queries, lists, k, dataset):
    n, d = x.shape
    q = len(queries)
    print(f"\nSearch {dataset}: {q} x {n} x {d}, {k=}, {lists=}")

    def scipy_search():
        values = cdist(queries, x)
        ids = np.argpartition(values, k - 1, axis=1)[:, :k]
        scores = np.take_along_axis(values, ids, axis=1)
        order = np.argsort(scores, axis=1)
        return np.take_along_axis(scores, order, 1), np.take_along_axis(
            ids, order, 1
        )

    def build(index):
        if not index.is_trained:
            index.train(x)
        index.add(x)
        return index

    factories = {
        "Metal flat": lambda: ms.neighbors.FlatIndex(x),
        "Metal IVF": lambda: ms.neighbors.IVFIndex(x, n_lists=lists),
        "sklearn": lambda: NearestNeighbors(algorithm="brute").fit(x),
        "FAISS flat": lambda: build(faiss.IndexFlatL2(d)),
        "FAISS IVF": lambda: build(
            faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, lists)
        ),
    }
    indexes = {}
    for name, factory in factories.items():
        start = perf_counter()
        indexes[name] = factory()
        print(f"{name} construction {(perf_counter() - start) * 1000:.3f} ms")

    def faiss_search(index):
        squared, ids = index.search(queries, k)
        return np.sqrt(squared), ids

    def probe_faiss(p):
        idx = indexes["FAISS IVF"]
        idx.nprobe = p
        return faiss_search(idx)

    calls = {
        "Metal flat": lambda: indexes["Metal flat"].search(queries, k),
        "FAISS flat": lambda: faiss_search(indexes["FAISS flat"]),
        "sklearn": lambda: indexes["sklearn"].kneighbors(queries, k),
        "SciPy+NumPy": scipy_search,
    }
    for p in (1, 4, 16):
        calls[f"Metal IVF/{p}"] = lambda p=p: indexes["Metal IVF"].search(
            queries, k, n_probe=p
        )
        calls[f"FAISS IVF/{p}"] = lambda p=p: probe_faiss(p)
    _, truth = scipy_search()

    def check(pair, name):
        scores, ids = pair
        assert ids.shape == (q, k) and (ids >= 0).all() and (ids < n).all()
        assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        assert (np.diff(scores, axis=1) >= 0).all()
        expected = np.linalg.norm(
            queries[:, None].astype(float) - x[ids], axis=2
        )
        # FAISS flat subtracts dot products of much larger magnitude than near-zero L2.
        atol = 2e-5 if name == "FAISS flat" else 0
        np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=atol)
        recall = (ids[:, :, None] == truth[:, None, :]).any(axis=2).mean()
        return f"recall@{k} {recall:.4f}, max distance error {np.max(abs(expected - scores)):.2g}"

    report(calls, check)


def wide_search():
    rng = np.random.default_rng(48)
    x = rng.standard_normal((16384, 256), dtype=np.float32)
    q = rng.standard_normal((128, 256), dtype=np.float32)
    start = perf_counter()
    idx = ms.neighbors.FlatIndex(x, metric="sqeuclidean")
    print(f"Metal wide construction {(perf_counter() - start) * 1000:.3f} ms")
    start = perf_counter()
    cpu = faiss.IndexFlatL2(x.shape[1])
    cpu.add(x)
    print(f"FAISS wide construction {(perf_counter() - start) * 1000:.3f} ms")
    print("\nWide search 128 queries, 16384 x 256, squared L2")
    direct = ms.neighbors.FlatIndex(x, metric="sqeuclidean")
    direct._norms = None  # Same query batch and merge, without MPS screening.
    exact = direct.search(q, 10)[1]

    def check(pair, name):
        scores, ids = pair
        expected = ((q[:, None].astype(float) - x[ids]) ** 2).sum(axis=2)
        np.testing.assert_allclose(scores, expected, rtol=1e-5)
        if name != "FAISS flat":
            np.testing.assert_array_equal(ids, exact)
        recall = (ids[:, :, None] == exact[:, None, :]).any(axis=2).mean()
        return f"recall@10 {recall:.4f}"

    report(
        {
            "Metal flat": lambda: idx.search(q, 10),
            "Metal direct": lambda: direct.search(q, 10),
            "FAISS flat": lambda: cpu.search(q, 10),
        },
        check,
    )


def ridge_calls(x, y, bias):
    plan = ml.RidgePlan(x, y, fit_intercept=bias)
    print("calibration (ms)", plan.calibrate(x, y), "selected", plan.device)
    return {
        "Metal Cholesky": lambda: plan.fit(x, y, device="metal"),
        "auto": lambda: plan.fit(x, y),
    }


def batched_ridge():
    rng = np.random.default_rng(48)
    x = rng.standard_normal((128, 512, 16), dtype=np.float32)
    y = rng.standard_normal((128, 512, 4), dtype=np.float32)
    print("\n128 independent ridge fits, 512 x 16, 4 targets, no bias")

    def cpu():
        xt = x.swapaxes(1, 2)
        return np.linalg.solve(xt @ x + np.eye(16, dtype=np.float32), xt @ y)

    ref = cpu()

    def check(w, name):
        np.testing.assert_allclose(w, ref, atol=1e-6)
        return f"max coefficient error {np.max(abs(w - ref)):.2g}"

    report({**ridge_calls(x, y, False), "NumPy batched": cpu}, check)


def regression():
    rng = np.random.default_rng(48)
    x = rng.standard_normal((16384, 128), dtype=np.float32)
    y = rng.standard_normal((len(x), 8), dtype=np.float32)
    print(
        f"\nRidge {x.shape} -> {y.shape}, including uploads and weight download"
    )

    def reference():
        model = Ridge().fit(x, y)
        return np.vstack([model.coef_.T, model.intercept_])

    def resident():
        return ml.fit_resident(
            ms.tensor(x), ms.tensor(y), l2=1, steps=12, learning_rate=1
        ).numpy()

    ref = reference()

    def check(w, name):
        np.testing.assert_allclose(w, ref, atol=1e-6)
        return f"max coefficient error {np.max(abs(w - ref)):.2g}"

    report(
        {
            **ridge_calls(x, y, True),
            "Metal GD": resident,
            "sklearn Ridge": reference,
        },
        check,
    )


def clustering(x, eps):
    for cpu, gpu in [
        (DBSCAN(eps=eps), manifold.DBSCAN(eps=eps)),
        (HDBSCAN(), manifold.HDBSCAN()),
    ]:
        print(
            f"\n{type(cpu).__name__} {x.shape}, including host postprocessing"
        )
        ref = cpu.fit_predict(x)

        def check(labels, name):
            return f"ARI {adjusted_rand_score(ref, labels):.4f}, noise {(labels < 0).mean():.2%}"

        report(
            {
                "Metal": lambda: gpu.fit_metal(x).labels_,
                "sklearn": lambda: cpu.fit_predict(x),
            },
            check,
        )


def mnist():
    from sklearn.decomposition import PCA

    from metalsci.data import load_mnist

    train, labels, test, truth = load_mnist()
    projection = PCA(64, svd_solver="randomized", random_state=48).fit(train)
    features = np.ascontiguousarray(projection.transform(train))
    queries = np.ascontiguousarray(projection.transform(test))
    search(features, queries[:128], 128, 10, "MNIST PCA-64")
    clustering(features[:10000, :16].copy(), 1.5)
    print("\nMNIST PCA-64 ridge, 60000 train, 10000 test")
    targets = np.eye(10, dtype=np.float32)[labels]
    ref = Ridge(fit_intercept=False).fit(features, targets).coef_.T

    def fit():
        return ml.fit_resident(
            ms.tensor(features),
            ms.tensor(targets),
            l2=1,
            solver="cg",
            fit_intercept=False,
            steps=25,
        ).numpy()

    def check(w, name):
        accuracy = ((queries @ w).argmax(1) == truth).mean()
        return f"accuracy {accuracy:.2%}, max coefficient error {np.max(abs(w - ref)):.2g}"

    report(
        {
            **ridge_calls(features, targets, False),
            "Metal PCG": fit,
            "sklearn": lambda: (
                Ridge(fit_intercept=False).fit(features, targets).coef_.T
            ),
        },
        check,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mnist",
        action="store_true",
        help="download/cache MNIST and run the real-data comparisons",
    )
    args = parser.parse_args()
    print(
        ms.device_name(),
        np.__version__,
        scipy.__version__,
        sklearn.__version__,
        faiss.__version__,
        "FAISS threads",
        faiss.omp_get_max_threads(),
    )
    if args.mnist:
        mnist()
    else:
        retrieval(False)
        retrieval(True)
        wide_search()
        regression()
        batched_ridge()
        x, _ = make_blobs(
            n_samples=2048, n_features=16, centers=8, random_state=48
        )
        clustering(x.astype(np.float32), 5)

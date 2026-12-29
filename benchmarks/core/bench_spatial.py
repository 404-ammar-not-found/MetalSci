"""Run with python -m benchmarks.core.bench_spatial from the repository root."""

from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from benchmarks._timing import measure
from metalsci.neighbors import FlatIndex


def compare(rows, count, width, k=10):
    rng = np.random.default_rng(17)
    data = rng.standard_normal((count, width), dtype=np.float32)
    queries = rng.standard_normal((rows, width), dtype=np.float32)

    def scipy_search():
        distances = cdist(queries, data)
        ids = np.argpartition(distances, k - 1, axis=1)[:, :k]
        scores = np.take_along_axis(distances, ids, axis=1)
        order = np.argsort(scores, axis=1)
        return np.take_along_axis(scores, order, 1), np.take_along_axis(
            ids, order, 1
        )

    start = perf_counter()
    index = FlatIndex(data)
    built = perf_counter()
    scores, ids = index.search(queries, k)
    first = perf_counter()
    reference, expected = scipy_search()
    np.testing.assert_allclose(scores, reference, rtol=3e-6)
    recall = np.mean([np.isin(i, j).mean() for i, j in zip(ids, expected)])
    print(
        f"{rows} queries, {count} vectors, {width} features, k={k}, recall={recall:.4f}"
    )
    print(
        f"index {(built - start) * 1e3:.3f} ms, first search {(first - built) * 1e3:.3f} ms"
    )
    calls = {
        "Metal": lambda: index.search(queries, k),
        "SciPy + NumPy": scipy_search,
    }
    for name, stats in measure(calls, 9).items():
        print(
            f"{name}: {stats['median_us']:.1f} us median, {stats['mad_us']:.1f} us MAD"
        )


if __name__ == "__main__":
    compare(1024, 16, 32)
    compare(64, 8192, 128)
    compare(1, 65536, 384)

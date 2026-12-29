"""Profile exact retrieval in isolation and interleaved with CPU search."""

from argparse import ArgumentParser
from time import perf_counter_ns, sleep

import faiss
import numpy as np
from scipy.spatial.distance import cdist

import metalsci as ms


def compare(x, q, reps, k=10):
    print(f"\n{len(q)} queries against {x.shape}, k={k}, milliseconds")
    index = ms.neighbors.FlatIndex(x)
    cpu = faiss.IndexFlatL2(x.shape[1])
    cpu.add(x)
    start = perf_counter_ns()
    plan = index.plan(len(q), k)
    print(f"plan setup {(perf_counter_ns() - start) / 1e6:.3f}")
    first, timing = plan.profile(q)
    print("first replay", timing)
    expected = index.search(q, k)
    device = ms.tensor(q)
    out = plan.search(device)
    for result in (
        first,
        plan.profile(q, split=True)[0],
        tuple(t.numpy() for t in out),
    ):
        for actual, reference in zip(result, expected):
            np.testing.assert_array_equal(actual, reference)
    _, ids = cpu.search(q, k)
    print(
        f"FAISS overlap {(ids[:, :, None] == first[1][:, None, :]).any(axis=2).mean():.4f}"
    )

    def faiss_search():
        distances, indices = cpu.search(q, k)
        return np.sqrt(distances), indices

    def scipy_search():
        scores = cdist(q, x)
        return np.argpartition(scores, k - 1, axis=1)[:, :k].copy()

    calls = {
        "ordinary": lambda: index.search(q, k),
        "planned": lambda: plan.search(q),
        "resident out": lambda: plan.search(device, out=out),
        "FAISS": faiss_search,
    }
    for fn in calls.values():
        fn()
    for mixed in (False, True):
        print(
            "interleaved with SciPy" if mixed else "isolated", "(median / p90)"
        )
        samples = {name: [] for name in calls}
        order = list(calls)
        times = []
        for _ in range(reps):
            for name in order:
                if mixed:
                    scipy_search()
                start = perf_counter_ns()
                calls[name]()
                samples[name].append((perf_counter_ns() - start) / 1e6)
            order = order[1:] + order[:1]
            if mixed:
                scipy_search()
            _, t = plan.profile(q)
            t["outside_gpu_ms"] = t["total_ms"] - t["gpu_ms"]
            times.append(t)
        for key in times[0]:
            samples[key] = [t[key] for t in times]
        for name, values in samples.items():
            median, p90 = np.percentile(values, [50, 90])
            print(f"  {name:16} {median:.3f} / {p90:.3f}")
    # Match the preceding CPU workload's duration without doing its memory traffic.
    gaps = []
    idle = []
    busy = []
    for _ in range(reps):
        plan.search(q)
        start = perf_counter_ns()
        scipy_search()
        gap = (perf_counter_ns() - start) / 1e9
        gaps.append(gap * 1000)
        busy.append(plan.profile(q)[1]["gpu_ms"])
        plan.search(q)
        sleep(gap)
        idle.append(plan.profile(q)[1]["gpu_ms"])
    print(
        f"matched gap {np.median(gaps):.3f} ms: GPU after CPU {np.median(busy):.3f}, after sleep {np.median(idle):.3f}"
    )
    stages = [plan.profile(q, split=True)[1] for _ in range(reps)]
    print("split GPU medians (separate submissions)")
    for key in ("norms_ms", "product_ms", "selection_ms", "merge_ms"):
        print(f"  {key:16} {np.median([t[key] for t in stages]):.3f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mnist", action="store_true")
    parser.add_argument("--reps", type=int, default=15)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions required")
    print(ms.device_name(), "FAISS threads", faiss.omp_get_max_threads())
    if args.mnist:
        from sklearn.decomposition import PCA

        from metalsci.data import load_mnist

        train, _, test, _ = load_mnist()
        projection = PCA(64, svd_solver="randomized", random_state=48).fit(
            train
        )
        compare(
            np.ascontiguousarray(projection.transform(train)),
            np.ascontiguousarray(projection.transform(test)[:128]),
            args.reps,
        )
    else:
        rng = np.random.default_rng(48)
        for rows, count, width in [(1, 8192, 64), (128, 16384, 256)]:
            data = rng.standard_normal((count + rows, width), dtype=np.float32)
            compare(data[:count], data[count:], args.reps)

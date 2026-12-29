"""Checked, completed workloads. Optional competitors are never package dependencies."""

import argparse
import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def report(title, calls, reps):
    print(title, flush=True)
    for name, row in measure(calls, reps).items():
        print(
            f"{name:22} {row['median_us']:10.2f} ± {row['mad_us']:7.2f} us",
            flush=True,
        )


def grouping(rng, reps):
    for n, k in [(4096, 16), (65536, 256)]:
        a = rng.standard_normal((n, 16), dtype="f")
        ids = rng.integers(k, size=n)
        x, labels, out = ms.tensor(a), ms.tensor(ids), ms.empty((k, 16))
        ref = np.zeros((k, 16), dtype=float)
        np.add.at(ref, ids, a)
        calls = {
            "scan": lambda: ms.segment_sum(x, labels, k, out=out),
            "tiled": lambda: ms.segment_sum(x, labels, k, tiled=True, out=out),
        }
        expected = calls["scan"]().numpy()
        ms.testing.assert_close(expected, ref, rtol=1e-6, atol=1e-5)
        ms.testing.assert_same_bits(calls["tiled"](), expected)
        report(f"resident groups {n=} {k=}", calls, reps)


def graphs(rng, reps):
    a = rng.standard_normal((512, 256), dtype="f")
    x = ms.tensor(a)

    def gram(u):
        return u.T @ u

    g = ms.compile_graph(gram, x)
    plain = ms.compile_graph(gram, x, optimize=False)
    other = ms.compile_graph(lambda u: u + 1, x)

    def sync():
        return g.execute(), other.execute()

    def queued():
        one, two = g.submit(), other.submit()
        return one.wait(), two.wait()

    expected = plain.execute().numpy()
    assert ms.testing.relative_error(expected, gram(a.astype(float))) < 1e-5
    for f in (sync, queued):
        first, second = f()
        ms.testing.assert_same_bits(first, expected)
        ms.testing.assert_same_bits(second, a + 1)
    report(
        "resident gram",
        {
            "materialize": plain.execute,
            "MPS transpose": g.execute,
            "rebind": lambda: g.execute(x),
        },
        reps,
    )
    report("independent graphs", {"blocking": sync, "queued": queued}, reps)


def science(rng, reps):
    import scipy.fft
    import scipy.sparse as sp

    a = rng.standard_normal((16, 48, 64), dtype="f")
    x = ms.tensor(a)
    plan = ms.fft.FFTPlan(a.shape, (-2, -1))
    calls = {
        "MetalSci FFT": lambda: plan.execute(x),
        "SciPy FFT": lambda: scipy.fft.fftn(a, axes=(-2, -1)),
    }
    expected = np.fft.fftn(a.astype(float), axes=(-2, -1))
    for f in calls.values():
        v = f()
        if hasattr(v, "numpy"):
            v = v.numpy()
        assert np.max(np.abs(v - expected)) / np.max(np.abs(expected)) < 2e-6
    report("batched FFT 16x48x64 (transfers excluded)", calls, reps)
    n = 32768
    matrix = sp.diags(
        [-1.0, 4.0, -1.0], [-1, 0, 1], (n, n), dtype="f", format="csr"
    )
    gpu = ms.sparse.CSR(
        matrix.data, matrix.indices, matrix.indptr, matrix.shape
    )
    b = rng.standard_normal((n, 16), dtype="f")
    rhs = ms.tensor(b)
    ms.testing.assert_close(gpu @ rhs, matrix @ b, rtol=1e-6, atol=2e-6)
    report(
        "CSR tridiagonal x 16 RHS (transfers excluded)",
        {"MetalSci": lambda: gpu @ rhs, "SciPy": lambda: matrix @ b},
        reps,
    )


def clustering(rng, reps):
    x = rng.standard_normal((5120, 32))
    train, test = x[:4096], x[4096:]

    def fit(device, shuffle=False):
        return ms.emeans(
            train,
            32,
            epochs=3,
            batch_size=512,
            seed=0,
            device=device,
            gpu_shuffle=shuffle,
        ).centers

    calls = {
        "native CPU": lambda: fit("cpu"),
        "hybrid": lambda: fit("metal"),
        "resident": lambda: fit("resident"),
        "device permutation": lambda: fit("resident", True),
    }
    try:
        from sklearn.cluster import KMeans, MiniBatchKMeans
    except ImportError:
        print("skip scikit-learn")
    else:
        init = train[
            np.random.default_rng(0).choice(len(train), 32, replace=False)
        ]

        def sklearn(cls, **kw):
            return (
                cls(
                    n_clusters=32,
                    n_init=1,
                    init=init,
                    random_state=0,
                    max_iter=3,
                    **kw,
                )
                .fit(train)
                .cluster_centers_
            )

        calls["Lloyd"] = lambda: sklearn(KMeans, algorithm="lloyd", tol=0.0)
        calls["MiniBatchKMeans"] = lambda: sklearn(
            MiniBatchKMeans, batch_size=512, max_no_improvement=None
        )
    for name, f in calls.items():
        centers = f()
        assert centers.shape == (32, 32) and np.isfinite(centers).all()

        def mse(rows):
            return np.square(rows[:, None] - centers).sum(2).min(1).mean()

        print(f"{name}: train={mse(train):.6f} heldout={mse(test):.6f}")
    report(
        "host clustering 4096x32, k=32, 3 epochs/iteration cap", calls, reps
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=11)
    args = parser.parse_args()
    if args.reps < 3:
        parser.error("at least three repetitions required")
    for workload in (grouping, graphs, science, clustering):
        workload(np.random.default_rng(13), args.reps)

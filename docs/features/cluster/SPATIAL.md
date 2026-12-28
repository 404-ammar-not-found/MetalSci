# Pairwise distances, vector search and classical ML

Use `cdist` when you need every pair. Use `FlatIndex` when you need only the nearest rows, especially for repeated queries against a fixed database. Both run on Metal, including when given NumPy inputs. Neither silently switches to the CPU.

```python
import numpy as np
import metalsci as ms

vectors = np.array([[1, 0], [0, 1], [0, -1]], dtype=np.float32)
queries = np.array([[2, 1], [1, -2]], dtype=np.float32)

pairs = ms.spatial.cdist(queries, vectors, metric="cosine")
distances, rows = ms.topk(pairs, 2, largest=False)
index = ms.neighbors.FlatIndex(vectors, metric="cosine")
scores, ids = index.search(queries, k=2)
np.testing.assert_array_equal(ids, rows)  # [[0, 1], [2, 0]]
np.testing.assert_allclose(scores, distances)
```

## Scores and selection

Inputs are nonempty dense matrices with one vector per row and equal feature counts. `cdist` returns `(queries, vectors)`; search returns two `(queries, k)` arrays. `topk` also works on a vector or a higher-rank array. It replaces the last dimension by `k` and defaults to largest first.

| Metric | Score | Search order |
|---|---|---|
| `euclidean` (default) | Square root of the sum of squared differences | Smallest first |
| `sqeuclidean` | Sum of squared differences | Smallest first |
| `cosine` | One minus the normalised dot product, clamped to [0, 2] | Smallest first |
| `inner_product` | Raw dot product, not a distance | Largest first |

Selection accepts `1 <= k <= min(32, candidates)`. Equal float32 scores prefer the lower original index. IDs are zero-based int32. Exact means exhaustive, not float64 arithmetic: conversion, accumulation and rounding can change near ties. Nonfinite scores and zero cosine norms raise `ValueError` during scoring. Scale extreme inputs to keep squared norms and products representable. Dimensions must fit signed 32-bit integers and buffers must have fewer than 2^32 elements.

## Residency and memory

`FlatIndex` snapshots its input once. Rebuild it to change the database. Pass a float32 `Tensor` as the query to keep both outputs on Metal. For `cdist`, either resident operand keeps the result resident. `topk` follows its input. Host-only calls return NumPy arrays.

```python
q = ms.tensor(queries)
scores_gpu, ids_gpu = index.search(q, k=1)
print(ids_gpu.numpy())  # Explicit download
```

A dense float32 matrix of 10,000 queries against 100,000 vectors needs 4 GB just for scores. Search instead selects winners per tile and merges them, using at most 8 MiB for partial scores and IDs in addition to inputs, outputs and runtime overhead. It still evaluates every pair. It is not an approximate index or a tree.

## Approximate vector search

For repeated Euclidean queries, train an inverted file (IVF) on a host matrix or a resident tensor. The host samples distinct initial row IDs using the seed. Metal performs fixed-count Lloyd updates, stable tiled counting sort, list offsets and vector packing. The host reads list offsets once to discard empty lists and determine how many probes suffice. This initialisation differs from k-means++ below. Coarse centroid selection, candidate scoring and merging take place on Metal. Only the chosen lists are scanned. Returned IDs refer to the original rows.

```python
rng = np.random.default_rng(8)
database = rng.normal(size=(4096, 64))
index = ms.neighbors.IVFIndex(database, n_lists=32, seed=7)
values, ids = index.search(ms.tensor(database[:8]), k=10, n_probe=4)
print(ids.numpy()[:, 0])
```

Use 1–32 neighbours and probe at most 32 nonempty lists. Empty lists are discarded. The index increases the probe count when the smallest lists could not supply k candidates. Tensor queries return resident scores and IDs. Probing every nonempty list recovers exhaustive results when there are at most 32 lists. Otherwise measure recall against FlatIndex on representative held-out queries. Coarse training can cost more than many exhaustive searches. See [comparisons with FAISS](ML.md#workload-comparisons).

## K-nearest neighbours

```python
model = ms.neighbors.KNeighborsClassifier(n_neighbors=1)
model.fit(vectors, ["right", "up", "down"])
print(model.predict(queries))  # ['right' 'down']

regressor = ms.neighbors.KNeighborsRegressor(n_neighbors=2)
regressor.fit(vectors, [1, 2, 4])
print(regressor.predict(queries))  # [1.5 2.5]
```

Both estimators use the same metrics and limits as search. Supply one host target per training row. Metal finds the neighbours; NumPy votes or averages on the host. Classes can be numeric or strings. The smallest label wins a tied vote. Regression returns float64 means. Predictions are NumPy arrays. These are uniform-weight estimators, not drop-in scikit-learn replacements.

## Standard k-means

```python
x = np.array([[0, 0], [0, 2], [8, 9], [8, 11]])
fit = ms.cluster.kmeans(x, 2, initial=[[0, 0], [8, 9]])
print(fit.centers, fit.labels, fit.inertia, fit.iterations)
```

Unlike [e-means](EMEANS.md), Lloyd k-means uses all observations at every update. Pass a host matrix with at most 2^24 rows and `1 <= k <= rows`. Here `k` counts clusters, not search results; there is no 32-cluster limit. Omit `initial` for one seeded k-means++ run. Seeding computes distances on Metal and samples on the host.

Metal assigns rows by squared Euclidean distance and computes grouped sums and counts. The host updates centers, retaining the previous center of an empty group. Stop when the maximum center displacement is at most `tol` or after `max_iter` updates. A final assignment makes labels and inertia (total squared error) correspond to the returned centers, even at the iteration limit. The result contains NumPy arrays and scalar diagnostics.

## Measuring search

Run `python -m benchmarks.core.bench_spatial` from the checkout with SciPy installed. It separates index construction and first search, then alternates warm Metal and SciPy `cdist` plus NumPy partial selection. Metal timings include uploading queries and returning both arrays. SciPy materialises float64 distances. The script checks scores and reports top-k overlap; it does not establish a speedup over specialised indexes. Small inputs may be faster on the CPU.

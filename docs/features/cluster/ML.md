# Classical ML, sequence analysis and inference

Install from a checkout with `python -m pip install '.[ml]'`. This adds SciPy, scikit-learn, UMAP and PyNNDescent. The base import does not load them. Import `ml` and `manifold` explicitly. Use `.[fit]` for just the SciPy optimisers.

## A scikit-learn pipeline

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from metalsci import ml

rng = np.random.default_rng(8)
x = rng.normal(size=(512, 12))
y = (x[:, 0] + x[:, 1] > 0).astype(int)
train, test, labels, truth = ml.train_test_split(x, y, stratify=y, random_state=7)
model = make_pipeline(ml.StandardScaler(), ml.PCA(8), ml.LogisticRegression())
model.fit(train, labels)
print(ml.classification_metrics(truth, model.predict(test)))
```

The estimators accept finite dense host matrices, one row per sample. They support cloning, fitted attributes and parameter selection through `GridSearchCV`. The pipeline has a host array between stages. It is not a resident graph. GPU products use float32, including when the source was float64. Small fits and predictions can be faster directly in scikit-learn.

- `StandardScaler` and `MinMaxScaler` learn feature statistics on the host and apply them on Metal. `Normalizer()` uses L2 row norms and preserves zero rows. Transforms return new arrays.
- `LinearRegression`, `Ridge` and `LogisticRegression` use scikit-learn for ordinary `fit` and Metal for dense prediction scores. For explicit hybrid training use `ml.Ridge(alpha=1).fit_metal(train, labels)` or `ml.LogisticRegression().fit_metal(train, labels, l2=1)`. This is a separate method, not a switch applied by Pipeline.
- Linear `fit_metal` uses host QR, a Metal projected right-hand side and host least squares. Ridge with positive scalar alpha uses float32 Gram products and host Cholesky. Use ordinary `fit` on poorly conditioned data; normal equations square the condition number. The hybrid paths do not implement positive constraints or sample weighting.
- Logistic `fit_metal` uses Metal scores and gradient products, with host log-sum-exp and L-BFGS. Its objective is summed log loss plus `l2 / 2` times squared weights, excluding the intercept. It reads `fit_intercept`, `tol` and `max_iter`, not scikit-learn's penalty or solver options. Use the default class settings for binary or multinomial prediction.
- `classification_metrics` returns accuracy, precision, recall, F1 and a confusion matrix. `regression_metrics` returns MSE, MAE and R². Splitting and metrics run on the host.

## Direct ridge and repeated fits

Use `ml.fit_resident(X, Y, solver="cholesky", l2=1)` for resident float32 squared loss. X can be (samples, features) or (batch, samples, features); Y shares the sample and optional batch axes, with an optional target axis. Weights end in (features + bias, targets) with the batch axis preserved. The unpenalised intercept is last. Both design width including bias and target count are limited to 256. A failed factorisation raises rather than retrying on CPU. Prefer a float64 host solver for ill-conditioned data.

SIMD-group tiles form the lower Gram triangle and target products together without packing a bias column. Tall designs without an intercept use two MPS products in the same command buffer instead. Both paths solve on Metal and reuse native scratch storage.

For repeated host fits, construct `plan = ml.RidgePlan(train, labels, l2=1)` and call `plan.calibrate(train, labels)` once on representative data. It checks agreement and returns warm median milliseconds including transfers. `plan.fit(train, labels)` then uses the faster measured device for this shape. Calibration is local to the plan; before calibration auto uses CPU. Force `device="metal"` or `device="cpu"` to bypass routing. CPU uses scikit-learn for one problem and vectorised NumPy for batches. Use separate plans for concurrent fits.

## Resident training and optimisation

Use resident tensors when the next operation also runs on Metal. Unlike the estimator methods above, this path starts from zero, by default performs the requested number of full-batch gradient steps and returns the weight matrix on Metal. No training examples, parameters or per-step losses are downloaded. With an intercept the last row is the unpenalised bias; each output occupies one column.

```python
import metalsci as ms

weights = ml.fit_resident(
    ms.tensor(train), ms.tensor(labels), loss="logistic", l2=1,
    learning_rate=0.5, steps=200,
)
design = ms.concatenate([ms.tensor(test), ms.ones((len(test), 1))], axis=1)
logits = design @ weights
print((logits.numpy()[:, 0] >= 0).mean())
```

Supply finite data and 0/1 labels for logistic loss. Multiple logistic targets are independent, not a multinomial classifier. Squared loss gives linear regression, or ridge for positive l2. The gradient divides the summed data derivative plus l2 times the non-bias weights by sample count. For tall squared-loss problems (at least four rows per design column and at most 2048 columns), Metal forms XᵀX and Xᵀy once. Use host QR or SVD for ill-conditioned data. The default gradient descent path does not inspect values or test convergence. Scale features, tune the step size and check held-out error; an excessive step can diverge.

For other objectives, supply the gradient directly. The function traces once with symbolic arguments and returns an expression of the same shape as the initial parameters. Use explicit tensor arguments, matrix products, scalar-right arithmetic, axis reductions and symbolic `.exp()` / `.sqrt()`. There is no automatic differentiation, data-dependent Python control flow, line search or implicit CPU retry.

```python
# Minimise half the squared distance to each target row.
solution = ms.optimize.gradient_descent(
    lambda p, target: p - target,
    ms.zeros((1024, 3)), ms.ones((1024, 3)), learning_rate=0.25, steps=60,
)
np.testing.assert_allclose(solution.numpy(), 1, atol=1e-6)
```

### Conjugate gradient and L-BFGS

Use `ml.fit_resident(X, Y, solver="cg", l2=1, steps=30)` for squared loss. CG uses no learning rate. It solves one system per output, starting from zero. For tall problems with up to 256 design columns including bias, each Metal threadgroup keeps one Jacobi-preconditioned recurrence in shared memory. Its stopping norm is preconditioned. For general SPD systems, pass a positive resident `inverse_diagonal` matching the right-hand side to `ms.optimize.conjugate_gradient`. Other shapes use a compiled matrix product and resident reductions. The relative recursive residual threshold is 1e-5. The result is the last iterate, not a convergence certificate. Use positive regularisation for rank-deficient designs.

For a matrix-free symmetric positive-definite operator, pass the product and any resident arguments explicitly. Each column of a matrix right-hand side is independent. The generic loop schedules all steps but masks converged columns. Check the final residual independently.

```python
diagonal = ms.tensor([1., 2., 4.])
rhs = ms.tensor([2., 4., 8.])
x = ms.optimize.conjugate_gradient(lambda p, d: p * d, rhs, diagonal, steps=5)
np.testing.assert_allclose(x.numpy(), 2, atol=1e-5)

solution = ms.optimize.lbfgs_metal(
    lambda p, t: (p - t) * (p - t) * 0.5,
    lambda p, t: p - t,
    ms.zeros(rhs.shape), rhs,
)
np.testing.assert_allclose(solution.numpy(), rhs.numpy())
```

L-BFGS sums the objective tensor. Supply the gradient of that sum, not its mean. Parameters, gradient and limited history stay on Metal; Python reads scalar reductions for the two-loop coefficients, gradient norm and Armijo line search. It returns the last iterate at the iteration limit and raises on line-search failure. For bounds, high precision or small vectors, use the SciPy-backed `ms.optimize.lbfgs` instead.

## Decomposition

```python
import metalsci as ms

q, r = ms.linalg.tall_qr(train, block_rows=128)
coefficients, residuals, rank, singular = ms.linalg.lstsq(train, labels)
u, s, vt = ml.randomized_svd(train, 5, random_state=7)
features = ml.GaussianRandomProjection(6, random_state=7).fit_transform(train)
cov = ms.stats.covariance(ms.tensor(train)).numpy()
corr = ms.stats.correlation(train)
```

`lstsq` is host minimum-norm least squares. `tall_qr` performs block QR and reduces stacked R factors on the host; it returns explicit Q and R, not an out-of-core factorisation. `randomized_svd` keeps the data matrix on Metal for range products, with host reorthogonalisation and a smaller SVD. PCA and incremental PCA use host training, Metal projection and optional whitening. Use `IncrementalPCA.partial_fit` with batches at least as large as the component count. `KernelPCA` uses Metal squared distances for its dense RBF kernel and a host eigensolver. `correlation` follows input residency and returns NaN for constant columns.

## Neighbourhoods, clusters and embeddings

```python
from metalsci import manifold

graph = manifold.radius_graph(train, radius=2.5, block_size=64)
clusters = manifold.DBSCAN(eps=2.5, min_samples=4).fit_predict(train)
outliers = manifold.LocalOutlierFactor(10).fit_predict(train)
embedding = manifold.umap(train, n_neighbors=15, random_state=7)
```

| Interface | Metal work | Other work and limits |
|---|---|---|
| `radius_graph` / `DBSCAN` | Blocked pair distances | Host CSR construction and expansion; includes self and zero distances. Dense graphs can still be quadratic. |
| `ApproximateIndex` | None | CPU NN-descent, approximate Euclidean results. Use [FlatIndex](SPATIAL.md) for exhaustive Metal search. |
| `HDBSCAN` | Pairwise distances | Host reachability hierarchy; dense quadratic storage. |
| `GaussianMixture` | Spherical `predict` distances | Host EM and other covariance types. Use `covariance_type='spherical'` for the Metal path. |
| `LocalOutlierFactor` | Exact neighbour search | Host density ratios; 1–31 neighbours, training samples only. |
| `umap` | Exact Euclidean neighbours | Host layout, 2–32 neighbours, fewer than sample count. Returns coordinates, not an out-of-sample transformer. UMAP may warn about this and compile on first use. |
| `tsne` | Dense distances | Host optimisation with random initialisation. Perplexity must be smaller than sample count. |

### GPU graph processing

- `manifold.DBSCAN(eps=2.5).fit_metal(train)` stores up to 64 neighbour IDs per row (64 MiB total cap) and rescans overflowing rows rather than truncating them. It finds core points, joins adjacent cores with atomic union operations and attaches border points to the component with the smallest core row. The host compacts IDs and collects core samples. No sample weights; use ordinary fit for weighted or blocked graphs.
- `manifold.HDBSCAN(min_cluster_size=8).fit_metal(train)` computes float32 core distances and a parallel Borůvka minimum spanning tree of mutual reachability on Metal. Each round reads an edge count. The host traverses the completed tree in Prim order for linkage, condensation and cluster selection using scikit-learn's internal HDBSCAN routines. Use 1–32 samples for the core distance, including self. Tied edges and rounded distances can change the hierarchy. Both estimators expose `labels_`. Neither Metal graph path allocates a square distance matrix. DBSCAN still scores all pairs; Borůvka can repeat a quadratic scan per round.
- `manifold.umap_metal(train, n_neighbors=15, random_state=7)` finds neighbours on Metal and builds the fuzzy graph, curve coefficients and initial random coordinates on the host. The two-dimensional layout uses parallel synchronous attraction and negative sampling with a decaying learning rate on Metal. This is not the sequential umap-learn optimiser. Compare neighbourhood preservation, not exact coordinates. Returns a NumPy matrix, not a transformer.
- For approximate GPU retrieval without a graph, see [IVFIndex](SPATIAL.md#approximate-vector-search).

Do not materialise dense distances, kernel matrices or GP covariances when they will not fit in memory. A 50,000-row square matrix alone is 10 GB at float32, before host copies and solver workspace.

## Sequences

```python
p = [0.6, 0.4]
transition = [[0.9, 0.1], [0.2, 0.8]]
emissions = [[0.1, 0.8], [0.9, 0.2], [0.6, 0.3]]
log_evidence, posterior = ms.sequence.forward_backward(p, transition, emissions)
log_joint, path = ms.sequence.viterbi(p, transition, emissions)
distance = ms.sequence.dtw([1, 2, 3], [1, 2, 2, 3])
```

HMM inference takes initial probabilities, row-stochastic transitions and emission likelihoods `(steps, states)`, not log inputs or raw observations. Forward-backward and Viterbi operate in log space on the CPU. They do not train emission models. DTW uses Metal squared Euclidean costs, host dynamic programming and the square root of the minimum accumulated cost. A nonnegative `window` limits alignment displacement, not allocation. See [state estimation](../control/KALMAN.md) for filters and smoothing.

## Optimisation and statistics

```python
fit = ms.optimize.least_squares(lambda p: p[0] * np.arange(3) - [0, 2, 4], [0.0])
minimum = ms.optimize.lbfgs(lambda p: (p[0] - 2)**2, [0.0], bounds=[(-1, 1)])
mean, se = ms.stats.monte_carlo(lambda rng, count: rng.normal(size=count), 5000, seed=2)
lo, hi = ms.stats.bootstrap_ci(train, lambda rows: rows.mean(0), seed=2)
density = ms.stats.gaussian_kde(train[:, 0], test[:, 0], bandwidth=0.3)
```

`least_squares`, `lbfgs` (unbounded or bounded L-BFGS-B) and `differential_evolution` are SciPy host adapters returning `OptimizeResult`. Check `success` and `message`. Arbitrary Python callbacks are not compiled for Metal. For fixed supported models use the [native fitters](../optimize/CURVE_FITTING.md).

`batched_least_squares(residual, jacobian, x0)` fits independent rows of `(batch, parameters)`. Return `(batch, samples)` residuals and `(batch, samples, parameters)` Jacobians, with at least as many samples as parameters. Damping is adjusted per row. The result is `(parameters, half_squared_costs, converged)`. Host float64 is the default; `device='metal'` uses float32 batched Cholesky solves for 2–8 parameters. Derivatives, normal products and acceptance tests remain on the host. Inspect the convergence flags before using estimates.

`monte_carlo_metal` accepts a callback returning a resident float32 tensor with one row per trial. Metal computes batch moments and combines them with the between-batch correction. Both outputs remain resident. Python schedules batches, not individual draws. `ms.random.MetalGenerator` uses Philox4x32-10 with a uint32 seed and a new stream per call. Uniform draws are in (0, 1); normal draws use Box–Muller. Reproduce a run with the same seed, batch sizes and call sequence.

```python
mean, stderr = ms.stats.monte_carlo_metal(
    lambda rng, count: ms.exp(rng.normal((count,)) * 0.2), 100000, seed=7
)
print(mean.numpy(), stderr.numpy())
```

`monte_carlo` combines independent trial batches on the host without storing the full run. `bootstrap_ci` resamples rows and returns percentile intervals. `permutation_test(a, b, statistic)` assumes exchangeable independent observations and returns the observed statistic and plus-one Monte Carlo p-value. Its two-sided test compares absolute statistics about zero. These are distinct from the existing curve-fit bootstrap.

`gaussian_kde` uses blocked Metal distances and reductions for an isotropic bandwidth. `ml.GaussianProcessRegressor(length_scale=1, alpha=0.01)` fits a fixed RBF model for one target on the host. Prediction uses Metal cross-distances; `return_std=True` adds posterior standard deviations. Float32 distances can affect very small uncertainties. Use a full float64 reference for ill-conditioned or precision-sensitive models.

## Workload comparisons

Install `python -m pip install '.[ml,bench]'` and run `python -m benchmarks.core.bench_learning`. The following are one M4 Pro run, not crossover rules. NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, FAISS CPU 1.16.1 with 12 threads. Seven alternating warm measurements after three warm-ups; medians include query transfers or fit inputs and host results. The script reports MAD, construction and first-call costs separately.

| Synthetic workload | MetalSci | CPU comparison | Quality |
|---|---:|---:|---|
| DBSCAN, 2048 × 16 | 1.98 ms | sklearn 5.10 ms | Adjusted Rand index 1.0 |
| HDBSCAN, 2048 × 16 | 9.27 ms | sklearn 14.14 ms | Adjusted Rand index 1.0 |
| Ridge, 16384 × 128, 8 targets | 5.72 ms | sklearn 2.04 ms | 12 GD steps, max coefficient difference 1.2e-7 |
| Exact search, unstructured | 1.09 ms | FAISS 0.67 ms, sklearn 2.06 ms, SciPy + NumPy 34.33 ms | All recall@10 100% |
| IVF, 4 probes, unstructured | 1.38 ms | FAISS 1.28 ms | Recall@10 36.56% vs 36.48% |
| IVF, 4 probes, clustered | 1.72 ms | FAISS 1.27 ms | Both recall@10 100% |

Search used 128 held-out queries against 16,384 vectors of width 64, with 32 lists for IVF. Each index trains its own coarse partition. IVF construction took 24–27 ms versus 5–6 ms for FAISS. On this small database exhaustive Metal search was both faster and more accurate than probing four lists.

### MNIST

Run `python -m benchmarks.core.bench_learning --mnist` to download and cache the official train/test split. CPU PCA is fitted only on the 60,000 training images and excluded from timings. Search uses the first 128 test queries and 128 coarse lists. Clustering uses the first 10,000 training rows and first 16 principal components. Ridge uses 64 components, ten one-hot targets, no intercept and up to 25 CG iterations. The same M4 Pro and warm measurement protocol gave:

| Workload | MetalSci | CPU comparison | Quality |
|---|---:|---:|---|
| DBSCAN, eps 1.5 | 12.82 ms | sklearn 32.64 ms | ARI 1.0000; 87.37% noise |
| HDBSCAN | 89.96 ms | sklearn 325.48 ms | ARI 1.0000; 76.88% noise |
| Ridge training | 3.32 ms | sklearn 1.99 ms | Both 85.82% test accuracy |
| Exact search, 64 features | 7.07 ms | FAISS 1.34 ms, sklearn 4.01 ms, SciPy + NumPy 132.21 ms | All recall@10 100% |
| IVF, 4 probes | 1.47 ms | FAISS 1.28 ms | Recall@10 95.39% vs 95.31% |
| IVF, 16 probes | 5.17 ms | FAISS 1.19 ms | Both recall@10 99.45% |

ARI measures agreement with scikit-learn, not the digit labels. High noise fractions mean these parameters leave most digits unclustered. IVF construction cost 101 ms on Metal versus 24 ms for FAISS. Include that cost for one-off searches. These measurements do not establish speedups for UMAP, simulation or general optimisation.

### Direct ridge and wide search follow-up

On the same M4 Pro, a subsequent seven-repeat run measured 1.35 ms with MPS screening versus 2.28 ms direct and 0.85 ms FAISS CPU for 128 queries against 16,384 random 256-feature vectors (squared L2, k=10, identical Metal IDs). Construction took 3.52 ms versus 0.34 ms FAISS. At 64 features the direct path remained preferable: MNIST exact search was 7.24 ms versus 1.44 ms FAISS in the mixed benchmark. Timings vary with workload order and GPU load.

With reusable buffers, MNIST Cholesky took 1.84 ms versus 3.26 ms preconditioned CG and 2.48 ms scikit-learn, all at 85.82% accuracy. For 128 independent 512 × 16 fits with four targets and no intercept, Metal took 0.38 ms versus 0.37 ms batched NumPy. For the single 16,384 × 128 design with bias, Cholesky took 2.97 ms versus 1.85 ms scikit-learn. These timings exclude plan construction and calibration, not transfers. Remeasure before choosing a backend.

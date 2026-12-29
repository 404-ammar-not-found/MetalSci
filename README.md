# MetalSci 1.1

MetalSci is a scientific computing library for Apple Silicon Macs. It uses Metal to run numerical calculations on the GPU, with APIs for Python and C++.

Use it to solve batches of linear systems, fit curves to experimental data, analyse signals or cluster datasets. You can keep arrays on the GPU between operations and replay a calculation with new inputs.

[Documentation](https://404-ammar-not-found.github.io/MetalSci/) · [Examples](examples/) · [Python API](docs/API.md) · [Contributing](CONTRIBUTING.md)

## Performance on an Apple M4 Pro

| Workload | MetalSci | Comparison |
|---|---:|---:|
| [Solve 100,000 independent 6×6 systems](docs/features/linalg/REFINED_BATCH.md) | **2.26 ms** with iterative refinement | 70.1 ms with NumPy float64 (**31× faster**) |
| [Multiply large float32 matrices](docs/features/linalg/LINALG.md) | **5.4 TFLOP/s** on the GPU | 3.0 TFLOP/s with CPU Accelerate, excluding transfers |
| [Sum 16.8 million float32 values](docs/features/core/COMPENSATED_REDUCTIONS.md) | **127× lower relative error** with compensation | Compared with a plain GPU tree sum on data mixing large and tiny values |

Batch size matters. For just 1,000 of the same 6×6 systems, NumPy was faster: 0.72 ms versus 1.03 ms. The GPU is most useful when many operations share the cost of submitting work or moving data.

## Install

For a source install, use an Apple Silicon Mac running macOS 14 or later, Python 3.10–3.12 and the Xcode Command Line Tools (`xcode-select --install`). With Python 3.12:

```bash
git clone https://github.com/404-ammar-not-found/MetalSci.git
cd MetalSci
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

This builds and bundles the native library. NumPy is the only required Python runtime dependency. See the [wheel guide](docs/features/engineering/WHEELS.md) for prebuilt packages and optional JAX FFI support.

## Quickstart

Upload a matrix, multiply it by its transpose and copy the result back to NumPy:

```python
import metalsci as ms

x = ms.tensor([[0, 1, 2], [3, 4, 5]])
print((x @ x.T).numpy())
# [[ 5. 14.]
#  [14. 50.]]
```

For repeated calculations, compile a fixed-shape expression once. This one computes the sum of squared differences for each pair of rows:

```python
y = ms.ones(x.shape)
with ms.compile_graph(lambda a, b: ((a - b) * (a - b)).sum(1), x, y) as plan:
    print(plan.execute().numpy())      # [ 2. 29.]
    print(plan.execute(x, x).numpy())  # [0. 0.]
```

The plan reuses its output buffer. Call `.numpy()` before the next replay if you need to keep a snapshot.

## Classical machine learning

Install the optional estimators with `python -m pip install '.[ml]'`. See [classical ML and statistical inference](docs/features/cluster/ML.md) for scikit-learn pipelines, regression, PCA, density clustering, UMAP, t-SNE and the CPU/Metal split for each algorithm.

```python
from metalsci import ml

model = ml.Ridge(alpha=1.0).fit_metal([[0, 1], [1, 0], [2, 1]], [1, 2, 5])
print(model.predict([[3, 1]]))
```

For training without per-step host transfers, use `ml.fit_resident` (including `solver="cg"` for ridge) or supply a gradient to `ms.optimize.gradient_descent`. `ms.optimize.lbfgs_metal` keeps vectors on Metal and reads scalar reductions for line search. `DBSCAN.fit_metal`, `HDBSCAN.fit_metal` and `manifold.umap_metal` opt into GPU graph processing. See [workload comparisons](docs/features/cluster/ML.md#workload-comparisons) before choosing a backend.

## State estimation

[Kalman filtering](docs/features/control/KALMAN.md) tracks a single noisy signal or a batch of independent trajectories. `ms.kalman_filter` shares covariance calculations across tracks and runs the state updates on Metal without JAX.

## Vector search

Use [IVFIndex](docs/features/cluster/SPATIAL.md#approximate-vector-search) to trade recall for fewer distance evaluations. For exhaustive results, use `FlatIndex`.

Keep the database on Metal and search it repeatedly. The index scans every row but only keeps the best matches, not the full distance matrix.

```python
import metalsci as ms

index = ms.neighbors.FlatIndex([[1, 0], [0, 1], [-1, 0]], metric="cosine")
distances, ids = index.search([[1, 1]], k=2)
print(ids)  # [[0 1]]
```

See [pairwise distances, top-k, KNN and Lloyd k-means](docs/features/cluster/SPATIAL.md) for usage and numerical limits.

## How it works

- **Python** provides tensor operations and scientific functions. `compile_graph` records an expression and identifies intermediate results that can share storage.
- **The C++17 runtime** manages GPU buffers, schedules operations and keeps data alive until the GPU finishes. [C++ applications](tests/consumers/) can link `MetalSci::Runtime` directly without Python.
- **Metal kernels and Metal Performance Shaders** run the calculations. MetalSci uses Apple's tuned matrix multiplication and custom kernels for operations such as reproducible sums and batched solves.

Apple GPUs lack native float64 arithmetic. MetalSci uses techniques such as compensated summation and iterative refinement to improve accuracy where they apply. These are not general replacements for float64.

[Architecture](docs/ARCHITECTURE.md) · [Numerical guarantees and limits](docs/features/engineering/RELIABILITY.md) · [Benchmark scripts](benchmarks/) · [MIT licence](LICENSE) · [Security policy](SECURITY.md)

To cite MetalSci, use [CITATION.cff](CITATION.cff) or GitHub's "Cite this repository" button.

"""Compute per-workload residuals with one reusable set of GPU buffers.

Run: .venv/bin/python examples/intro/resident_residual.py
The final sum is reproducible over float32 squares; this is not a df64 residual.
"""

import numpy as np

import metalsci as ms


def main():
    rng = np.random.default_rng(42)
    a = rng.standard_normal((1024, 64), dtype=np.float32)
    b = rng.standard_normal((1024, 8), dtype=np.float32)
    candidates = [
        rng.standard_normal((64, 8), dtype=np.float32) for _ in range(4)
    ]
    matrix, rhs = ms.tensor(a), ms.tensor(b)
    weights = [ms.tensor(x) for x in candidates]
    plan = ms.linalg.matmul_plan((1024, 64, 8))
    product, residual = ms.empty(b.shape), ms.empty(b.shape)

    # Once inputs are resident only the scalar score returns to the host per fit.
    scores = []
    for x in weights:
        plan.execute(matrix, x, out=product)
        ms.sub(rhs, product, out=residual)
        ms.mul(
            residual, residual, out=product
        )  # prediction is no longer needed
        scores.append(product.sum(mode="reproducible"))

    reference = [
        np.sum((b.astype(float) - a.astype(float) @ x) ** 2)
        for x in candidates
    ]
    np.testing.assert_allclose(scores, reference, rtol=1e-6)
    print(
        f"Best candidate: {np.argmin(scores)}, squared residual: {min(scores):.3f}"
    )


if __name__ == "__main__":
    main()

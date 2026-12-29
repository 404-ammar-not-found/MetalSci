"""Normalise the rows of a batch of matrix products. Reuse a trace across batch sizes."""
import numpy as np

import metalsci as ms


@ms.compile(dynamic=True)
def project(x, weights):
    z = x @ weights
    return (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-6)


for batch in (2, 5, 2):
    x = ms.randn(batch, 8, 16, seed=7)
    weights = ms.randn(batch, 16, 12, seed=8)
    y = project(x, weights).numpy()
    z = x.numpy().astype('d') @ weights.numpy().astype('d')
    expected = (z - z.mean(-1, keepdims=True)) / (z.std(-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(y, expected, atol=2e-6)
    print(y.shape, 'cache hits:', project.cache_info()['hits'])

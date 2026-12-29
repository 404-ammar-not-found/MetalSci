"""Broadcast integer weights, share a producer, then select active rows."""
import numpy as np

import metalsci as ms


@ms.compile_pointwise(dag=True, broadcast=True)
def energy(x, weights):
    z = x * weights
    return (z * z).sum(-1)


x = ms.ones((3, 2), dtype=ms.int64)
x[[1, 1]] = [[2, 3], [4, 5]]
weights = ms.tensor([1, 2], dtype=ms.int64)
result = energy(x, weights)
active = ms.tensor([0, 1, 1]) > 0
selected = ms.masked_select(result, active).numpy()
np.testing.assert_array_equal(selected, [116, 5])
print(selected)

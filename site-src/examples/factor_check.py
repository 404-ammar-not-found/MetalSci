"""Factor a matrix whose first pivot requires a row swap."""
import numpy as np

import metalsci as ms

a = np.array([[0., 2., 1.], [4., 1., 0.], [1., 3., 2.]])
x = ms.tensor(a)
packed, order = ms.linalg.batched_lu(x)
f = packed.numpy().astype('d')
lower = np.tril(f, -1) + np.eye(3)
upper = np.triu(f)
np.testing.assert_allclose(lower @ upper, a[order.numpy()], atol=1e-6)
inverse = ms.linalg.batched_inv(x).numpy()
residual = np.linalg.norm(a @ inverse - np.eye(3))
assert residual < 1e-5
print('row order:', order.numpy(), 'inverse residual:', residual)

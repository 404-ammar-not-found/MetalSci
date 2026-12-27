"""Solve a tridiagonal positive definite system and recompute the residual."""
import numpy as np
import metalsci as ms


a = ms.sparse.CSR([2, -1, -1, 2, -1, -1, 2], [0, 1, 0, 1, 2, 1, 2],
                  [0, 2, 5, 7], (3, 3))
b = ms.tensor([1, 0, 1])
fit = ms.sparse.cg(a, b, return_info=True)
assert fit.converged
x = fit.solution.numpy().astype('d')
dense = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])
np.testing.assert_allclose(dense @ x, b.numpy(), atol=1e-6)
np.testing.assert_allclose(a.ilu0().numpy(), [2, -1, -.5, 1.5, -1, -2/3, 4/3], atol=1e-6)
print('solution:', x, 'iterations:', fit.iterations)

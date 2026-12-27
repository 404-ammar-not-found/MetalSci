"""Check a final state and a definite integral against analytic answers."""
import numpy as np
import metalsci as ms


state = ms.integrate.rk23(lambda t, y: -y, ms.ones(1), 0., 1., rtol=1e-5)
grid = np.linspace(0., 1., 101)
area = ms.integrate.simpson(ms.tensor(np.exp(-grid)), dx=.01)
np.testing.assert_allclose(state.numpy(), np.exp(-1.), atol=1e-5)
np.testing.assert_allclose(area.numpy(), 1-np.exp(-1.), atol=1e-6)
print('final state:', state.numpy(), 'integral:', area.numpy())

# Kalman filtering and state estimation

`ms.kalman_filter` estimates hidden states from noisy observations. Use it for a single signal or independent tracks with the same dynamics and noise. It takes host arrays and returns NumPy arrays. No JAX installation is needed.

## Estimate velocity from position measurements

The state is `[position, velocity]`. One second elapses between observations. The sensor sees position only, with a standard deviation of 0.5. The initial state describes the time **before** the first observation.

```python
import numpy as np
import metalsci as ms

positions = np.array([1.1, 1.9, 3.2, 3.9, 5.1])[:, None]
model = dict(
    transition=[[1, 1], [0, 1]],
    observation=[[1, 0]],
    process_noise=np.diag([0.01, 0.01]),
    measurement_noise=[[0.25]],
)
fit = ms.kalman_filter(positions, **model, initial_state=[0, 0],
                       initial_covariance=np.eye(2), device="cpu")
print(fit.states[:, 1])                    # estimated velocity
print(np.sqrt(fit.covariances[:, 1, 1]))  # velocity standard deviation
```

Each step predicts the state using `F` and its covariance using `F P Fᵀ + Q`, then corrects both with the current measurement. `Q` and `R` are covariances, not standard deviations. A larger `R` reduces the influence of observations. A larger `Q` reflects less confidence in the motion model.

## Batch and resume

```python
tracks = np.stack([positions, -positions], axis=1)  # (5 times, 2 tracks, 1 sensor)
first = ms.kalman_filter(tracks[:3], **model, initial_state=[0, 0],
                         initial_covariance=np.eye(2))
rest = ms.kalman_filter(tracks[3:], **model, initial_state=first.states[-1],
                        initial_covariance=first.covariances[-1])
print(rest.states[-1])
```

| Argument | Shape |
|---|---|
| `observations` | `(T, m)` or `(T, B, m)` |
| `transition` (F) | `(n, n)` |
| `observation` (H) | `(m, n)` |
| `process_noise` (Q) | `(n, n)` |
| `initial_covariance` | `(n, n)` or `(B, n, n)` for a batch |
| `measurement_noise` (R) | `(m, m)` |
| `initial_state` | `(n,)` shared, or `(B, n)` |
| `result.states` | `(T, n)` or `(T, B, n)` |
| `result.covariances` | `(T, n, n)` shared or `(T, B, n, n)` for independent schedules |

All dimensions must be positive. Covariances must be symmetric positive semidefinite. Singular innovation covariance raises `ValueError` with the zero-based step. The linear model is fixed over time. By default all measurements must be finite. With `missing="skip"`, a NaN omits one sensor channel, using the corresponding submatrix of R. A fully missing time step predicts without correcting. Infinities are never accepted. Each track gets its own covariance history when given individual priors or when any measurement is skipped in a batch.

## Execution and precision

For this model the gain and posterior covariance are independent of the observed values. MetalSci computes them once per time step and distinct schedule in float64 on the CPU using Cholesky solves and the Joseph covariance update. It then applies `x[t] = (I - K[t] H) F x[t-1] + K[t] z[t]` independently to each track.

- `device="metal"` (default) uses one Metal dispatch for the float32 state histories, with up to 16 state variables and 32-bit buffer indexing. A failed dispatch does not retry on CPU.
- `device="cpu"` uses float64 throughout and has no 16-state limit. Prefer it for a single small track or when precision matters more than throughput.

## Smoothing and nonlinear models

These operations are host float64 and return the same state and covariance fields.

- `control.rts_smooth(fit, F, Q)` performs the backward Rauch–Tung–Striebel pass over a completed linear filter result. It uses future observations without changing the original arrays. Predicted covariances must be invertible.
- `control.extended_kalman` replaces the linear matrices F and H with functions of a state vector. Supply `transition_jacobian=` and `observation_jacobian=` functions returning the corresponding matrices. The observation Jacobian is evaluated at the predicted state.
- `control.unscented_kalman` takes the same functions without derivatives. Sigma points are regenerated after adding Q. It requires positive definite state covariances for Cholesky. Both nonlinear Kalman filters accept a single track, additive noise, finite measurements and Euclidean coordinates.
- `control.particle_filter(z, particles, transition, log_likelihood, seed=0)` takes initial particles shaped (count, states). The transition takes the entire particle matrix and a NumPy generator and returns propagated particles. The observation callback receives that matrix and one measurement and returns one log likelihood per particle. The filter reports weighted means and covariances before systematic resampling at each step.

```python
from metalsci import control

smooth = control.rts_smooth(fit, model["transition"], model["process_noise"])
ukf = control.unscented_kalman(
    positions, lambda x: np.array([x[0] + x[1], x[1]]), lambda x: x[:1],
    model["process_noise"], model["measurement_noise"], [0, 0], np.eye(2),
)
```

## Particle filtering on Metal

Use `control.particle_filter_metal` with float32 Tensor callbacks. Measurements are uploaded individually. Each transition receives the current particle matrix and a MetalGenerator; each likelihood receives the proposed matrix and one measurement tensor. Return one log weight per particle. Negative infinity excludes a particle, but at least one weight must have a finite logarithm. Use at most 2^24 particles.

```python
import metalsci as ms

def move(p, rng):
    return p + rng.normal(p.shape) * 0.3

def likelihood(p, z):
    error = p - z
    return (error * error).sum(1) * -0.5

result = ms.control.particle_filter_metal(
    [0.1, 0.4, 0.6], ms.zeros((8192, 1)), move, likelihood, seed=7
)
print(result.states[:, 0])
```

Python schedules each step. One Metal command buffer normalises weights, computes cumulative probabilities, gathers particles during systematic resampling and reduces posterior moments directly from the weighted proposals. Transition and likelihood callbacks run separately. The final mean and covariance histories return as NumPy float32 arrays. This stream is not NumPy's random sequence. Small populations or many very short steps can favour the CPU filter.

The forward filter returns every posterior, not a smoothed estimate using future observations. For the separate JAX tracker and statistical consistency tests see [differentiable batched solves](../linalg/DIFFERENTIABLE_BATCHED_SOLVE.md).

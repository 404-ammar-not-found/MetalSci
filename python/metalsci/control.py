"""Linear state estimation for one or many independent tracks."""

from dataclasses import dataclass

import numpy as np

from ._capi.kalman import scan
from ._validation import check_device, real_array, require_finite
from .errors import ShapeError

__all__ = (
    "KalmanResult",
    "kalman_filter",
    "extended_kalman",
    "unscented_kalman",
    "rts_smooth",
    "particle_filter",
    "particle_filter_metal",
)


@dataclass(frozen=True)
class KalmanResult:
    """State and covariance histories, with shared covariances when possible."""

    states: np.ndarray
    covariances: np.ndarray


def _array(value, name, shape):
    x = real_array(value).astype(np.float64, copy=False)
    if x.shape != shape:
        raise ShapeError(f"expected {name} shape {shape}, got {x.shape}")
    require_finite(x, name)
    return x


def _covariance(value, name, size):
    x = _array(value, name, (size, size))
    scale = np.max(np.abs(x))
    tolerance = size * np.finfo(float).eps * scale * 16
    if np.max(np.abs(x - x.T)) > tolerance:
        raise ValueError(f"{name} must be symmetric")
    x = x * 0.5 + x.T * 0.5
    if np.linalg.eigvalsh(x)[0] < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    return x


def _correct(prior, h, r, step):
    hp = h @ prior
    innovation = hp @ h.T + r
    try:
        lower = np.linalg.cholesky(innovation)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            f"innovation covariance is not positive definite at step {step}"
        ) from exc
    gain = np.linalg.solve(lower.T, np.linalg.solve(lower, hp)).T
    residual = np.eye(len(prior)) - gain @ h
    p = residual @ prior @ residual.T + gain @ r @ gain.T
    return gain, residual, (p + p.T) * 0.5


def _schedule(steps, f, h, q, r, p, observed):
    m, n = h.shape
    a = np.empty((steps, n, n))
    gains = np.zeros((steps, n, m))
    covariances = np.empty_like(a)
    for t in range(steps):
        prior = f @ p @ f.T + q
        if observed is None:
            gains[t], residual, p = _correct(prior, h, r, t)
            a[t] = residual @ f
        else:
            use = observed[t]
            if use.any():
                k, residual, p = _correct(
                    prior, h[use], r[np.ix_(use, use)], t
                )
                gains[t][:, use] = k
                a[t] = residual @ f
            else:
                p = prior
                a[t] = f
        covariances[t] = p
    require_finite(covariances, "posterior covariances")
    return a, gains, covariances


def kalman_filter(
    observations,
    transition,
    observation,
    process_noise,
    measurement_noise,
    initial_state,
    initial_covariance,
    *,
    device="metal",
    missing="raise",
) -> KalmanResult:
    """Predict then correct a linear Gaussian model with shared, fixed F, H, Q, R.

    Observations have shape (steps, m) or (steps, tracks, m). Supply a shared
    initial state (n,) or one per track (tracks, n). The covariance history
    is float64 (steps, n, n), or (steps, tracks, n, n) for per-track priors
    or skipped NaNs in batches. Set missing='skip' to omit missing channels.
    """
    check_device(device, ("metal", "cpu"))
    if missing not in ("raise", "skip"):
        raise ValueError("expected missing='raise' or 'skip'")
    z = real_array(observations)
    if z.ndim not in (2, 3) or not all(z.shape):
        raise ShapeError(
            "expected observations (steps, m) or (steps, tracks, m)"
        )
    single = z.ndim == 2
    if single:
        z = z[:, None, :]
    steps, batch, m = z.shape
    f = real_array(transition)
    if f.ndim != 2 or not f.shape[0] or f.shape[0] != f.shape[1]:
        raise ShapeError("expected a nonempty square transition matrix")
    n = f.shape[0]
    p = real_array(initial_covariance)
    absent = missing == "skip" and np.isnan(z).any()
    individual = not single and (p.ndim == 3 or absent)
    schedules = batch if individual else 1
    if device == "metal" and (
        n > 16
        or max(z.shape) >= 2**31
        or steps * max(n * schedules, batch) * max(n, m) >= 2**32
    ):
        raise ShapeError(
            "Metal requires at most 16 states and uint32 buffer sizes"
        )
    f = _array(f, "transition", (n, n))
    h = _array(observation, "observation", (m, n))
    q = _covariance(process_noise, "process_noise", n)
    r = _covariance(measurement_noise, "measurement_noise", m)
    x = real_array(initial_state)
    if x.shape == (n,):
        x = np.broadcast_to(x, (batch, n))
    x = _array(x, "initial_state", (batch, n))
    observed = ~np.isnan(z) if absent else None
    if observed is not None:
        z = np.where(observed, z, 0.0)
    require_finite(z, "observations")
    if individual:
        if p.shape not in ((n, n), (batch, n, n)):
            raise ShapeError("expected shared or per-track initial covariance")
        a = np.empty((steps, batch, n, n))
        gains = np.empty((steps, batch, n, m))
        covariances = np.empty_like(a)
        for i, prior in enumerate(np.broadcast_to(p, (batch, n, n))):
            mask = None if observed is None else observed[:, i]
            prior = _covariance(prior, "initial_covariance", n)
            a[:, i], gains[:, i], covariances[:, i] = _schedule(
                steps, f, h, q, r, prior, mask
            )
    else:
        p = _covariance(p, "initial_covariance", n)
        mask = None if observed is None else observed[:, 0]
        a, gains, covariances = _schedule(steps, f, h, q, r, p, mask)
    if device == "metal":
        states = scan(a, gains, z, x)
    else:
        states = np.empty((steps, batch, n))
        for t in range(steps):
            if individual:
                x = (a[t] @ x[..., None] + gains[t] @ z[t, ..., None])[..., 0]
            else:
                x = x @ a[t].T + z[t] @ gains[t].T
            states[t] = x
    require_finite(states, "posterior states")
    return KalmanResult(states[:, 0] if single else states, covariances)


def _nonlinear(
    observations,
    process_noise,
    measurement_noise,
    initial_state,
    initial_covariance,
    step,
):
    z = real_array(observations)
    x = real_array(initial_state).astype(float)
    if z.ndim != 2 or x.ndim != 1 or not all(z.shape) or not len(x):
        raise ShapeError(
            "expected observations (steps, m) and initial_state (n,)"
        )
    require_finite(x, "initial_state")
    require_finite(z, "observations")
    n = len(x)
    q = _covariance(process_noise, "process_noise", n)
    r = _covariance(measurement_noise, "measurement_noise", z.shape[1])
    p = _covariance(initial_covariance, "initial_covariance", n)
    states = np.empty((len(z), n))
    covariances = np.empty((len(z), n, n))
    for t, measurement in enumerate(z):
        x, p = step(x, p, measurement, q, r, t)
        states[t], covariances[t] = x, p
    require_finite(states, "states")
    require_finite(covariances, "covariances")
    return KalmanResult(states, covariances)


def extended_kalman(
    observations,
    transition,
    observation,
    process_noise,
    measurement_noise,
    initial_state,
    initial_covariance,
    *,
    transition_jacobian,
    observation_jacobian,
):
    """Host EKF for additive noise. Functions and Jacobians each take one state vector."""

    def step(x, p, z, q, r, t):
        f = _array(transition_jacobian(x), "transition Jacobian", p.shape)
        predicted = _array(transition(x), "transition", x.shape)
        h = _array(
            observation_jacobian(predicted),
            "observation Jacobian",
            (len(z), len(x)),
        )
        innovation = z - _array(observation(predicted), "observation", z.shape)
        gain, _, posterior = _correct(f @ p @ f.T + q, h, r, t)
        return predicted + gain @ innovation, posterior

    return _nonlinear(
        observations,
        process_noise,
        measurement_noise,
        initial_state,
        initial_covariance,
        step,
    )


def unscented_kalman(
    observations,
    transition,
    observation,
    process_noise,
    measurement_noise,
    initial_state,
    initial_covariance,
):
    """Host additive-noise UKF with alpha=1, beta=2, kappa=0 and fresh measurement points."""

    def transform(x, p, fn, size):
        n = len(x)
        roots = np.linalg.cholesky(n * p).T
        points = np.vstack((x, x + roots, x - roots))
        values = np.stack(
            [_array(fn(v), "sigma point output", (size,)) for v in points]
        )
        mean = values[1:].mean(axis=0)
        delta = values - mean
        weighted = delta / (2 * n)
        weighted[0] = 2 * delta[0]
        return mean, delta.T @ weighted, (points - x).T @ weighted

    def step(x, p, z, q, r, t):
        predicted, spread, _ = transform(x, p, transition, len(x))
        prior = spread + q
        mean, spread, cross = transform(predicted, prior, observation, len(z))
        gain = np.linalg.solve(spread + r, cross.T).T
        posterior = prior - gain @ cross.T
        return predicted + gain @ (z - mean), (posterior + posterior.T) * 0.5

    return _nonlinear(
        observations,
        process_noise,
        measurement_noise,
        initial_state,
        initial_covariance,
        step,
    )


def rts_smooth(filtered, transition, process_noise):
    """Host Rauch–Tung–Striebel backward pass for a fixed linear transition."""
    states = real_array(filtered.states).astype(float)
    cov = real_array(filtered.covariances).astype(float)
    if states.ndim not in (2, 3) or not all(states.shape):
        raise ShapeError("expected a nonempty filtered history")
    n = states.shape[-1]
    if cov.shape not in ((len(states), n, n), (*states.shape, n)):
        raise ShapeError("incompatible covariance history")
    f = _array(transition, "transition", (n, n))
    q = _covariance(process_noise, "process_noise", n)
    for t in range(len(states) - 2, -1, -1):
        p = cov[t]
        predicted = f @ p @ f.T + q
        gain = np.linalg.solve(predicted, f @ p).swapaxes(-1, -2)
        delta = states[t + 1] - states[t] @ f.T
        states[t] += (gain @ delta[..., None])[..., 0]
        p += gain @ (cov[t + 1] - predicted) @ gain.swapaxes(-1, -2)
        cov[t] = (p + p.swapaxes(-1, -2)) * 0.5
    require_finite(states, "smoothed states")
    require_finite(cov, "smoothed covariances")
    return KalmanResult(states, cov)


def particle_filter_metal(
    observations, initial_particles, transition, log_likelihood, *, seed=None
):
    """Resident bootstrap filter. Callbacks return tensors; download only posterior histories."""
    from ._capi.learning import resample
    from ._core.arrays import concatenate, stack
    from ._core.creation import tensor
    from ._core.tensor import Tensor
    from .random import MetalGenerator

    particles = (
        initial_particles
        if isinstance(initial_particles, Tensor)
        else tensor(initial_particles)
    )
    z = real_array(observations)
    if (
        particles.ndim != 2
        or particles.shape[0] > 2**24
        or not z.ndim
        or not all(z.shape)
    ):
        raise ShapeError(
            "expected up to 2**24 particle rows and nonempty observations"
        )
    require_finite(z, "observations")
    count, n = particles.shape
    rng = MetalGenerator(seed)
    if max(count * n, n * n) >= 2**32:
        raise ShapeError("particle matrix or covariance exceeds uint32 limits")
    states, cov = [], []
    for measurement in z:
        proposed = transition(particles, rng)
        if not isinstance(proposed, Tensor) or proposed.shape != (count, n):
            raise ShapeError(
                "transition must return a resident particle matrix"
            )
        logw = log_likelihood(proposed, tensor(np.atleast_1d(measurement)))
        if not isinstance(logw, Tensor) or logw.shape not in (
            (count,),
            (count, 1),
        ):
            raise ShapeError("expected one resident log weight per particle")
        particles, mean, covariance = (
            Tensor(proposed.shape),
            Tensor((n,)),
            Tensor((n, n)),
        )
        resample(
            count,
            n,
            logw._buffer(),
            proposed._buffer(),
            particles._buffer(),
            mean._buffer(),
            covariance._buffer(),
            *rng._next(),
        )
        states.append(mean)
        cov.append(covariance)

    def history(rows):
        blocks = [stack(rows[i : i + 1024]) for i in range(0, len(rows), 1024)]
        return (blocks[0] if len(blocks) == 1 else concatenate(blocks)).numpy()

    result = KalmanResult(history(states), history(cov))
    require_finite(result.states, "particle estimates")
    require_finite(result.covariances, "particle covariances")
    return result


def particle_filter(
    observations, initial_particles, transition, log_likelihood, *, seed=None
):
    """Host bootstrap particle filter with log weights and systematic resampling every step."""
    rng = np.random.default_rng(seed)
    particles = real_array(initial_particles).astype(float)
    z = real_array(observations)
    if (
        particles.ndim != 2
        or not all(particles.shape)
        or not z.ndim
        or not all(z.shape)
    ):
        raise ShapeError(
            "expected particles (count, n) and nonempty observations"
        )
    require_finite(z, "observations")
    require_finite(particles, "particles")
    count, n = particles.shape
    states = np.empty((len(z), n))
    cov = np.empty((len(z), n, n))
    for t, measurement in enumerate(z):
        particles = _array(
            transition(particles, rng), "particles", particles.shape
        )
        logw = real_array(log_likelihood(particles, measurement)).astype(float)
        if logw.shape != (count,) or not np.isfinite(logw.max()):
            raise ValueError(
                "expected one log weight per particle with finite maximum"
            )
        weights = np.exp(logw - logw.max())
        weights /= weights.sum()
        states[t] = weights @ particles
        centered = particles - states[t]
        cov[t] = (centered.T * weights) @ centered
        cdf = weights.cumsum()
        cdf[-1] = 1
        thresholds = (np.arange(count) + rng.random()) / count
        particles = particles[np.searchsorted(cdf, thresholds, side="right")]
    return KalmanResult(states, cov)

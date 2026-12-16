"""Batched constant-velocity Kalman filter with GPU innovation solves (Track B, B5).

2-D constant-velocity tracker: state [px, py, vx, vy], measurement [px, py]. Many
independent tracks are filtered in lock-step with lax.scan; at every step the
innovation covariance S = H P H^T + R (2x2, SPD) is inverted through
`jaxmetal.bsolve.solve(S, ., spd=True)` -- both for the gain (matrix RHS H P) and
for the normalised innovation squared (NIS, vector RHS).

Synthetic ground truth is generated with a fixed seed from the *same* model the
filter assumes, so the filter is consistent and NEES/NIS follow chi-square laws;
scaling the filter's Q away from the truth breaks that, which is how the tests
prove they have power (tests/python/test_kalman.py).

Run:  .venv/bin/python examples/control/kalman.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

DT = 0.1
Q_INTENSITY = 0.5       # white-acceleration spectral density (true process noise)
R_STD = 0.5             # measurement noise std per axis


def model(q=Q_INTENSITY, r_std=R_STD, dt=DT):
    """(F, Q, H, R) for the discrete white-noise-acceleration CV model, f64."""
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    q1 = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q1
    Q[np.ix_([1, 3], [1, 3])] = q1
    H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0
    R = np.eye(2) * r_std ** 2
    return F, Q, H, R


def simulate(n_tracks, steps, seed, q=Q_INTENSITY, r_std=R_STD):
    """Ground truth and measurements. Returns (x0_true, P0, xs [T,N,4], zs [T,N,2])."""
    F, Q, H, R = model(q, r_std)
    rng = np.random.default_rng(seed)
    P0 = np.diag([1.0, 1.0, 0.5, 0.5])
    x0_mean = np.zeros(4)
    x = x0_mean + rng.standard_normal((n_tracks, 4)) @ np.linalg.cholesky(P0).T
    Lq, Lr = np.linalg.cholesky(Q), np.linalg.cholesky(R)
    xs, zs = [], []
    for _ in range(steps):
        x = x @ F.T + rng.standard_normal((n_tracks, 4)) @ Lq.T
        z = x @ H.T + rng.standard_normal((n_tracks, 2)) @ Lr.T
        xs.append(x); zs.append(z)
    return x0_mean, P0, np.array(xs), np.array(zs)


def kf_jax(zs, x0, P0, F, Q, H, R, solver=None):
    """Batched KF in JAX, f32. zs [T,N,2]. Returns (xhat [T,N,4], P [T,N,4,4], nis [T,N]).

    Joseph-form covariance update keeps P symmetric positive definite in f32.
    """
    import jax
    import jax.numpy as jnp
    from jaxmetal import bsolve
    if solver is None:
        solver = lambda S, B: bsolve.solve(S, B, spd=True)      # noqa: E731

    f32 = jnp.float32
    F, Q, H, R = (jnp.asarray(m, f32) for m in (F, Q, H, R))
    zs = jnp.asarray(zs, f32)
    N = zs.shape[1]
    x = jnp.broadcast_to(jnp.asarray(x0, f32), (N, 4))
    P = jnp.broadcast_to(jnp.asarray(P0, f32), (N, 4, 4))
    I4 = jnp.eye(4, dtype=f32)

    def step(carry, z):
        x, P = carry
        x = x @ F.T                                         # predict
        P = F @ P @ F.T + Q
        nu = z - x @ H.T                                    # innovation [N,2]
        S = H @ P @ H.T + R                                 # [N,2,2] SPD
        HP = H @ P                                          # [N,2,4]
        Kt = solver(S, HP)                                  # S^-1 H P = K^T  (GPU)
        K = jnp.swapaxes(Kt, -1, -2)                        # [N,4,2]
        nis = jnp.sum(nu * solver(S, nu), axis=-1)          # nu^T S^-1 nu  (GPU)
        x = x + jnp.einsum("nij,nj->ni", K, nu)
        IKH = I4 - K @ H
        P = IKH @ P @ jnp.swapaxes(IKH, -1, -2) + K @ R @ jnp.swapaxes(K, -1, -2)
        P = 0.5 * (P + jnp.swapaxes(P, -1, -2))
        return (x, P), (x, P, nis)

    _, (xs, Ps, nis) = jax.lax.scan(step, (x, P), zs)
    return xs, Ps, nis


def kf_numpy(zs, x0, P0, F, Q, H, R):
    """Reference: the same filter in plain NumPy f64 (standard inverse-based form)."""
    T, N, _ = zs.shape
    x = np.broadcast_to(x0, (N, 4)).astype(np.float64)
    P = np.broadcast_to(P0, (N, 4, 4)).astype(np.float64)
    out_x, out_P = [], []
    for t in range(T):
        x = x @ F.T
        P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + np.einsum("nij,nj->ni", K, zs[t] - x @ H.T)
        IKH = np.eye(4) - K @ H
        P = IKH @ P @ np.swapaxes(IKH, -1, -2) + K @ R @ np.swapaxes(K, -1, -2)
        out_x.append(x); out_P.append(P)
    return np.array(out_x), np.array(out_P)


def nees(xs_true, xhat, P, solver=None):
    """Normalised estimation error squared per (t, track): e^T P^-1 e, via the GPU."""
    import jax.numpy as jnp
    from jaxmetal import bsolve
    e = jnp.asarray(xs_true - np.asarray(xhat, np.float64), jnp.float32)
    if solver is None:
        solver = lambda P, e: bsolve.solve(P, e, spd=True)      # noqa: E731
    return np.asarray(jnp.sum(e * solver(jnp.asarray(P, jnp.float32), e), axis=-1))


def chi2_interval(dof_total, n, alpha=0.05):
    """Two-sided (1-alpha) interval for the *average* of n chi2 terms totalling dof_total."""
    from scipy.stats import chi2
    lo, hi = chi2.ppf([alpha / 2, 1 - alpha / 2], dof_total)
    return lo / n, hi / n


def run(n_tracks=2048, steps=200, seed=0, q_filter_scale=1.0):
    F, Q, H, R = model()
    x0, P0, xs, zs = simulate(n_tracks, steps, seed)
    xhat, P, nis = kf_jax(zs, x0, P0, F, Q * q_filter_scale, H, R)
    return dict(F=F, Q=Q, H=H, R=R, x0=x0, P0=P0, xs=xs, zs=zs,
                xhat=np.asarray(xhat), P=np.asarray(P), nis=np.asarray(nis))


def main():
    N, T = 2048, 200
    for scale in (1.0, 100.0):
        r = run(N, T, q_filter_scale=scale)
        anees = nees(r["xs"], r["xhat"], r["P"]).mean(axis=1)
        anis = r["nis"].mean(axis=1)
        lo4, hi4 = chi2_interval(4 * N, N)
        lo2, hi2 = chi2_interval(2 * N, N)
        in4 = np.mean((anees >= lo4) & (anees <= hi4))
        in2 = np.mean((anis >= lo2) & (anis <= hi2))
        print(f"Q x{scale:g}: ANEES mean {anees.mean():.3f} (95% band [{lo4:.3f},{hi4:.3f}], "
              f"{in4:.0%} of steps inside); ANIS mean {anis.mean():.3f} "
              f"(band [{lo2:.3f},{hi2:.3f}], {in2:.0%} inside)")


if __name__ == "__main__":
    main()

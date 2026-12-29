"""Implicit-differentiation gradients of the Metal curve fit (JAX and MLX).

Reference: central finite differences of a float64 SciPy fit (independent of the
Metal solver and of the analytic Hessian). A Gauss–Newton-only gradient (no residual
curvature) is the negative control: it must miss the same tolerance on noisy data.
"""

import numpy as np
import pytest
from scipy.optimize import least_squares

jax = pytest.importorskip("jax")
jnp = jax.numpy
from metalsci import jax as mj  # noqa: E402

P0 = {"gaussian": [1.0, 0.2, 0.8, 0.1], "exponential": [1.0, 0.9, 0.1]}


def model(name, x, p):
    if name == "gaussian":
        return p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2) + p[3]
    return p[0] * np.exp(-x / p[1]) + p[2]


def grid(name, samples=48):
    return (
        np.linspace(-3, 3, samples)
        if name == "gaussian"
        else np.linspace(0, 4, samples)
    )


def problem(name, noise, batch=3, seed=5):
    rng = np.random.default_rng(seed)
    x = grid(name)
    y = np.stack([model(name, x, P0[name]) for _ in range(batch)])
    y += rng.normal(0, noise, y.shape)
    return (
        x,
        y,
        rng.normal(size=(batch, len(P0[name]))),
        rng.normal(size=y.shape),
    )


def ref_fit(name, x, y):
    return least_squares(
        lambda p: model(name, x, p) - y,
        P0[name],
        method="lm",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    ).x


def ref_directional(name, x, y, w, d, h=1e-5):
    """d/dt w·p*(y + t d), float64 central differences, per row."""
    return np.array(
        [
            w[i]
            @ (
                ref_fit(name, x, y[i] + h * d[i])
                - ref_fit(name, x, y[i] - h * d[i])
            )
            / (2 * h)
            for i in range(len(y))
        ]
    )


def gauss_newton_directional(name, x, y, w, d, eps=1e-7):
    out = []
    for i in range(len(y)):
        p = ref_fit(name, x, y[i])
        jac = np.stack(
            [
                (model(name, x, p + eps * e) - model(name, x, p - eps * e))
                / (2 * eps)
                for e in np.eye(len(p))
            ],
            1,
        )
        out.append(d[i] @ jac @ np.linalg.solve(jac.T @ jac, w[i]))
    return np.array(out)


def jax_rows(name, x, y, w, d):
    gy = jax.jit(
        jax.grad(lambda yy: jnp.sum(w * mj.fit_params(name, x, yy, P0[name])))
    )(y)
    return np.sum(np.asarray(gy, np.float64) * d, axis=-1)


@pytest.mark.parametrize("name", ["gaussian", "exponential"])
def test_jax_matches_float64_finite_differences_with_curvature(name):
    x, y, w, d = problem(name, noise=0.15)
    ref = ref_directional(name, x, y, w, d)
    got = jax_rows(name, x, y, w, d)
    np.testing.assert_allclose(
        got, ref, rtol=2e-3, atol=2e-3 * np.abs(ref).max()
    )
    # Negative control: dropping residual curvature must miss this tolerance.
    gn = gauss_newton_directional(name, x, y, w, d)
    assert np.max(np.abs(gn - ref)) > 10 * 2e-3 * np.abs(ref).max()


@pytest.mark.parametrize("name", ["gaussian", "exponential"])
def test_jax_matches_noisy_metal_finite_differences(name):
    """FD through the float32 Metal solver itself: noisy (convergence tol), so loose."""
    x, y, w, d = problem(name, noise=0.05, batch=1)
    h = 2e-2

    def fit(yy):
        return float(
            np.sum(w * np.asarray(mj.fit_params(name, x, yy, P0[name])))
        )

    fd = (fit(y + h * d) - fit(y - h * d)) / (2 * h)
    got = jax_rows(name, x, y, w, d).sum()
    assert abs(got - fd) <= 2e-2 * max(abs(fd), 1.0)


def test_jax_x_gradient_and_zero_initial_gradient():
    name = "gaussian"
    x, y, w, _ = problem(name, noise=0.1)
    dx = np.random.default_rng(9).normal(size=x.shape)

    def loss(xx, p0):
        return jnp.sum(w * mj.fit_params(name, xx, y, p0))

    gx, gp = jax.grad(loss, argnums=(0, 1))(x, jnp.asarray(P0[name]))
    h = 1e-5
    ref = sum(
        w[i]
        @ (ref_fit(name, x + h * dx, y[i]) - ref_fit(name, x - h * dx, y[i]))
        for i in range(len(y))
    ) / (2 * h)
    np.testing.assert_allclose(float(np.asarray(gx) @ dx), ref, rtol=3e-3)
    assert not np.any(np.asarray(gp))


def test_jax_vmap_and_jit_agree_with_eager():
    name = "exponential"
    x, y, _, _ = problem(name, noise=0.02, batch=4)
    eager = np.asarray(mj.fit_params(name, x, y, P0[name]))
    vm = jax.jit(jax.vmap(lambda yy: mj.fit_params(name, x, yy, P0[name])))(y)
    vxy = jax.vmap(lambda xx, yy: mj.fit_params(name, xx, yy, P0[name]))(
        np.stack([x] * 4), y
    )
    np.testing.assert_array_equal(np.asarray(vm), eager)
    np.testing.assert_array_equal(np.asarray(vxy), eager)


def test_jax_failures_are_nan_and_isolated():
    name = "gaussian"
    x, y, w, _ = problem(name, noise=0.05)
    y[1, 3] = np.nan
    p = np.asarray(mj.fit_params(name, x, y, P0[name]))
    assert np.isnan(p[1]).all() and np.isfinite(p[[0, 2]]).all()
    gy = np.asarray(
        jax.grad(lambda yy: jnp.sum(w * mj.fit_params(name, x, yy, P0[name])))(
            y
        )
    )
    assert np.isnan(gy[1]).all() and np.isfinite(gy[[0, 2]]).all()
    with pytest.raises(ValueError):
        mj.fit_params("lorentzian", x, y, P0[name])


@pytest.mark.parametrize("name", ["gaussian", "exponential"])
def test_mlx_matches_float64_reference_and_jax(name):
    mx = pytest.importorskip("mlx.core")
    from metalsci import mlx as mg

    x, y, w, d = problem(name, noise=0.15)
    ref = ref_directional(name, x, y, w, d)
    xm, wm = mx.array(x.astype(np.float32)), mx.array(w.astype(np.float32))
    gy, gx = mx.grad(
        lambda yy, xx: mx.sum(wm * mg.fit_params(name, xx, yy, P0[name])),
        argnums=(0, 1),
    )(mx.array(y.astype(np.float32)), xm)
    got = np.sum(np.array(gy, np.float64) * d, axis=-1)
    np.testing.assert_allclose(
        got, ref, rtol=2e-3, atol=2e-3 * np.abs(ref).max()
    )
    gxj = jax.grad(
        lambda xx: jnp.sum(w * mj.fit_params(name, xx, y, P0[name]))
    )(x)
    np.testing.assert_allclose(
        np.array(gx),
        np.asarray(gxj),
        rtol=2e-3,
        atol=2e-3 * np.abs(np.asarray(gxj)).max(),
    )


def test_mlx_failures_are_nan_and_isolated():
    mx = pytest.importorskip("mlx.core")
    from metalsci import mlx as mg

    name = "exponential"
    x, y, w, _ = problem(name, noise=0.05)
    y[2, 0] = np.nan
    ym, wm = mx.array(y.astype(np.float32)), mx.array(w.astype(np.float32))
    p = np.array(mg.fit_params(name, x, ym, P0[name]))
    assert np.isnan(p[2]).all() and np.isfinite(p[:2]).all()
    gy = np.array(
        mx.grad(lambda yy: mx.sum(wm * mg.fit_params(name, x, yy, P0[name])))(
            ym
        )
    )
    assert np.isnan(gy[2]).all() and np.isfinite(gy[:2]).all()

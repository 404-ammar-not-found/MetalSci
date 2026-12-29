"""Control checks: LQR, system identification, MPPI.

Everything is simulation against closed-form or library references, fixed seeds:
  * LQR gains vs scipy.linalg.solve_discrete_are, closed-loop stability, cost
  * sysid: recovered mass vs the known truth, gradient vs finite differences
  * MPPI: closed-loop stabilisation of a cart-pole

Run: .venv/bin/python -m pytest tests/python/control/test_control.py -q
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from metalsci import bsolve

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "examples", "control"))

pytestmark = pytest.mark.skipif(
    not bsolve.available(), reason="libmetalsci built without the FFI handler"
)

import lqr  # noqa: E402
import mppi  # noqa: E402
import sysid  # noqa: E402

HORIZON = 500


# ------------------------------------------------------------------------------ LQR
@pytest.fixture(scope="module")
def lqr_runs():
    """All 4 x 1024 = 4096 scenarios, Riccati on the GPU, computed once."""
    out = []
    for gi, (nx, nu) in enumerate(lqr.GROUPS):
        sc = lqr.make_scenarios(nx, nu, lqr.PER_GROUP, seed=gi)
        Ks, P0 = jax.jit(
            lambda A, B: lqr.riccati(A, B, sc["Q"], sc["R"], sc["Q"], HORIZON)
        )(sc["A"], sc["B"])
        out.append((sc, np.asarray(Ks), np.asarray(P0)))
    return out


def test_lqr_scenario_count_and_mix(lqr_runs):
    assert sum(sc["A"].shape[0] for sc, _, _ in lqr_runs) == 4096
    rho = np.concatenate(
        [
            np.max(np.abs(np.linalg.eigvals(sc["A"])), -1)
            for sc, _, _ in lqr_runs
        ]
    )
    assert (rho > 1).mean() > 0.4, (
        "scenario set must include open-loop unstable systems"
    )


def test_lqr_matches_dare(lqr_runs):
    for sc, Ks, _ in lqr_runs:
        K0 = Ks[0].astype(np.float64)
        rel = np.linalg.norm(K0 - sc["K_dare"], axis=(1, 2)) / np.linalg.norm(
            sc["K_dare"], axis=(1, 2)
        )
        assert rel.max() <= 1e-3, f"nx={K0.shape[2]}: max rel {rel.max():.2e}"


def test_lqr_short_horizon_does_not_match():
    """Power check: a 3-step horizon is far from steady state, and the comparison sees it."""
    sc = lqr.make_scenarios(4, 2, 256, seed=1)
    Ks, _ = lqr.riccati(sc["A"], sc["B"], sc["Q"], sc["R"], sc["Q"], 3)
    K0 = np.asarray(Ks[0], np.float64)
    rel = np.linalg.norm(K0 - sc["K_dare"], axis=(1, 2)) / np.linalg.norm(
        sc["K_dare"], axis=(1, 2)
    )
    assert rel.max() > 1e-3


def test_lqr_closed_loop_stable(lqr_runs):
    rng = np.random.default_rng(7)
    for sc, Ks, _ in lqr_runs:
        K0 = Ks[0].astype(np.float64)
        rad = np.max(
            np.abs(np.linalg.eigvals(sc["A"] - sc["B"] @ K0)), axis=-1
        )
        assert rad.max() < 1.0
        x0 = rng.standard_normal((sc["A"].shape[0], sc["A"].shape[1]))
        _, norms = lqr.rollout_cost(
            sc["A"],
            sc["B"],
            sc["Q"],
            sc["R"],
            sc["Q"],
            np.broadcast_to(K0, (200,) + K0.shape),
            x0,
        )
        worst = np.max(norms[200] / norms[0])  # norms[200] may underflow to 0
        assert worst <= 1e-3, f"worst decay only {1 / worst:.1f}x"


def test_lqr_cost_matches(lqr_runs):
    rng = np.random.default_rng(8)
    for sc, Ks, P0 in lqr_runs:
        x0 = rng.standard_normal((sc["A"].shape[0], sc["A"].shape[1]))
        cost, _ = lqr.rollout_cost(
            sc["A"], sc["B"], sc["Q"], sc["R"], sc["Q"], Ks, x0
        )
        pred = np.einsum("si,sij,sj->s", x0, P0.astype(np.float64), x0)
        rel = np.abs(cost - pred) / pred
        assert rel.max() <= 0.01, f"max cost mismatch {rel.max():.2e}"


# ------------------------------------------------------------------------------ System identification
def test_sysid_recovers_mass():
    data = sysid.make_data(sysid.M_TRUE, seed=0)
    m, hist = sysid.fit(data, m_init=0.5, iters=500)
    assert hist.shape[0] <= 500
    assert abs(m[0] - 1.3) < 1e-3, m


def test_sysid_grad_fd():
    data = sysid.make_data(sysid.M_TRUE, seed=0)
    f = jax.jit(lambda m: sysid.loss_fn(m, data))
    g = jax.jit(jax.grad(lambda m: sysid.loss_fn(m, data)))
    for m0 in (0.6, 0.9, 1.8):
        m = jnp.array([m0], jnp.float32)
        h = 1e-2
        fd = (float(f(m + h)) - float(f(m - h))) / (2 * h)
        ad = float(g(m)[0])
        assert abs(ad - fd) <= 1e-2 * abs(fd), (m0, ad, fd)


def test_sysid_grad_uses_bsolve(monkeypatch):
    """The gradient really goes through the GPU solver (forward and transposed)."""
    calls = []
    real = bsolve._ffi_solve

    def spy(A, b, *, spd, transpose):
        calls.append(transpose)
        return real(A, b, spd=spd, transpose=transpose)

    monkeypatch.setattr(bsolve, "_ffi_solve", spy)
    data = sysid.make_data(sysid.M_TRUE, steps=5, seed=0)
    jax.grad(lambda m: sysid.loss_fn(m, data))(jnp.array([0.7], jnp.float32))
    assert False in calls and True in calls


def test_sysid_batched():
    rng = np.random.default_rng(1)
    data = sysid.make_data(rng.uniform(0.8, 2.0, size=1024), seed=1)
    m, _ = sysid.fit(data, m_init=0.5, iters=500)
    err = np.abs(m - data["m_true"])
    assert err.max() < 1e-3, (
        f"max {err.max():.2e}, {np.sum(err >= 1e-3)} systems off"
    )


# ------------------------------------------------------------------------------ MPPI
def test_mppi_stabilises():
    r = mppi.run(n_episodes=20, ticks=300, n_samples=4096, seed=0)
    th = r["qs"][..., 1]  # [ticks, episodes]
    assert np.abs(r["q0"][:, 1]).max() > 0.3  # starts well outside the band
    assert np.all(np.isfinite(th))
    assert np.abs(th[-1]).max() <= 0.1, np.abs(th[-1])
    assert np.abs(th[-50:]).max() <= 0.1  # and stays there


@pytest.mark.slow
def test_mppi_dynamics_match_mujoco():
    """Optional cross-check of the cart-pole model's accelerations against MuJoCo.

    Skipped unless `mujoco` is importable (it is not a dependency). Verified passing
    with mujoco installed in a throwaway venv on 2026-12-17.
    """
    mujoco = pytest.importorskip("mujoco")
    xml = f"""
    <mujoco><option gravity="0 0 -{sysid.GRAVITY}" timestep="{mppi.DT}"/>
      <worldbody><body name="cart"><joint name="x" type="slide" axis="1 0 0"/>
        <geom type="box" size=".1 .1 .1" mass="{mppi.M_CART}"/>
        <body name="pole"><joint name="th" type="hinge" axis="0 1 0"/>
          <geom type="sphere" pos="0 0 {sysid.LENGTH}" size=".01" mass="{sysid.M_POLE}"/>
        </body></body></worldbody>
      <actuator><motor joint="x"/></actuator></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(20):
        th, xd, thd, u = rng.uniform(-1, 1, 4)
        data.qpos[:] = [0.0, th]
        data.qvel[:] = [xd, thd]
        data.ctrl[:] = [u]
        mujoco.mj_forward(model, data)
        q = jnp.array([[0.0, th]], jnp.float32)
        v = jnp.array([[xd, thd]], jnp.float32)
        M = sysid.mass_matrix(jnp.array([mppi.M_CART], jnp.float32), q[:, 1])
        f = sysid.forces(q, v, jnp.array([u], jnp.float32), gravity_sign=+1.0)
        f = f + jnp.array(
            [[sysid.C_X * xd, sysid.C_TH * thd]], jnp.float32
        )  # MuJoCo model is undamped
        acc = np.asarray(bsolve.solve(M, f, spd=True))[0]
        # Hinge about +y with the pole along +z: tip x = l sin(theta), our convention.
        np.testing.assert_allclose(acc, data.qacc, rtol=1e-3, atol=1e-3)

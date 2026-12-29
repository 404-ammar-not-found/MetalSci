"""Solver checks: forward, custom_vjp/vmap, bitwise determinism.

The forward reference is numpy's f64 LAPACK solve; the gradient references are
finite differences (check_grads) and jax.grad through jnp.linalg.solve on the CPU.
Every test is fixed-seed; none depends on timing except the `perf`-marked one,
which is skipped unless METALSCI_PERF=1.

Run: .venv/bin/python -m pytest tests/python/linalg/test_bsolve_grad.py -q
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.test_util import check_grads

from metalsci import bsolve

pytestmark = pytest.mark.skipif(
    not bsolve.available(), reason="libmetalsci built without the FFI handler"
)

BSOLVE_PATH = bsolve.__file__


# ----------------------------------------------------------------------------- data
def systems_with_cond(batch, n, max_cond, seed, spd=False):
    """A = U diag(s) V^T with log10(cond) ~ U[0, log10(max_cond)] per system (f64)."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((batch, n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((batch, n, n)))
    logc = rng.uniform(0, np.log10(max_cond), size=(batch, 1))
    s = 10.0 ** (-logc * np.linspace(0, 1, n)[None, :])  # 1 ... 1/cond
    if spd:
        A = np.einsum("bij,bj,bkj->bik", U, s, U)
    else:
        A = np.einsum("bij,bj,bkj->bik", U, s, V)
    b = rng.standard_normal((batch, n))
    return A, b


def rel_err(x, ref):
    return np.max(np.abs(x - ref), axis=-1) / np.max(np.abs(ref), axis=-1)


def np_solve(A, b):
    return np.linalg.solve(
        A.astype(np.float64), b.astype(np.float64)[..., None]
    )[..., 0]


# ------------------------------------------------------------------------------ Forward solve
@pytest.mark.parametrize("n", range(2, 9))
@pytest.mark.parametrize("spd", [False, True])
def test_forward_matches_numpy(n, spd):
    A, b = systems_with_cond(4096, n, 1e3, seed=100 + n, spd=spd)
    A32, b32 = A.astype(np.float32), b.astype(np.float32)
    x = np.asarray(bsolve.solve(A32, b32, spd=spd))
    err = rel_err(x, np_solve(A32, b32))
    assert err.max() <= 1e-4, f"n={n} spd={spd} max rel err {err.max():.2e}"


def test_forward_n1():
    a = np.array([[[2.0]], [[-4.0]], [[0.0]]], np.float32)
    b = np.array([[1.0], [2.0], [1.0]], np.float32)
    x, piv = bsolve.solve_with_pivmin(a, b)
    np.testing.assert_array_equal(np.asarray(x)[:2, 0], [0.5, -0.5])
    np.testing.assert_array_equal(np.asarray(piv), [1.0, 1.0, 0.0])


def test_forward_jit():
    A, b = systems_with_cond(256, 4, 1e2, seed=1)
    A32, b32 = A.astype(np.float32), b.astype(np.float32)

    @jax.jit
    def f(A, b):
        # composed with ordinary jnp ops on both sides of the custom call
        x = bsolve.solve(A * 2.0, b + 1.0)
        return jnp.tanh(x).sum(axis=-1)

    got = np.asarray(f(A32, b32))
    want = np.tanh(np_solve(2 * A32, b32 + 1)).sum(-1)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(
        got, np.asarray(f(A32, b32))
    )  # second call, cached


@pytest.mark.parametrize("n", [2, 5, 8])
def test_forward_transpose(n):
    A, b = systems_with_cond(512, n, 1e2, seed=7 + n)
    A32, b32 = A.astype(np.float32), b.astype(np.float32)
    x, _ = bsolve._ffi_solve(
        jnp.asarray(A32), jnp.asarray(b32), spd=False, transpose=True
    )
    ref = np_solve(np.swapaxes(A32, -1, -2), b32)
    assert rel_err(np.asarray(x), ref).max() <= 1e-4
    # and it is *not* the untransposed solve (the flag really does something)
    assert rel_err(np.asarray(x), np_solve(A32, b32)).max() > 1e-2


def test_forward_rejects_n9():
    A = np.eye(9, dtype=np.float32)[None]
    with pytest.raises(ValueError, match=r"n <= 8, got n=9"):
        bsolve.solve(A, np.ones((1, 9), np.float32))


def test_forward_rejects_bad_shapes():
    with pytest.raises(ValueError):
        bsolve.solve(
            np.ones((2, 3, 4), np.float32), np.ones((2, 3), np.float32)
        )
    with pytest.raises(ValueError):
        bsolve.solve(
            np.ones((2, 3, 3), np.float32), np.ones((2, 4), np.float32)
        )


def test_forward_matrix_rhs_and_broadcast():
    A, _ = systems_with_cond(64, 4, 1e2, seed=3)
    A32 = A.astype(np.float32)
    B = np.random.default_rng(3).standard_normal((64, 4, 3)).astype(np.float32)
    X = np.asarray(bsolve.solve(A32, B))
    np.testing.assert_allclose(
        X,
        np.linalg.solve(A32.astype(float), B.astype(float)),
        rtol=1e-4,
        atol=1e-5,
    )
    # one A ([1, n, n]) broadcast against a batch of b's ([10, n])
    bb = np.random.default_rng(4).standard_normal((10, 4)).astype(np.float32)
    x = np.asarray(bsolve.solve(A32[:1], bb))
    np.testing.assert_allclose(
        x,
        np_solve(np.broadcast_to(A32[0], (10, 4, 4)), bb),
        rtol=1e-4,
        atol=1e-5,
    )


def test_forward_singular_flagged_without_leakage():
    A, b = systems_with_cond(9, 3, 1e1, seed=5)
    A32, b32 = A.astype(np.float32), b.astype(np.float32)
    A32[4] = 0.0  # singular system in the middle
    A32[6, 0, 0] = np.nan  # NaN system
    x, piv = bsolve.solve_with_pivmin(A32, b32)
    x, piv = np.asarray(x), np.asarray(piv)
    assert piv[4] == 0.0 and piv[6] == 0.0
    ok = [i for i in range(9) if i not in (4, 6)]
    assert np.all(piv[ok] > 0) and np.all(np.isfinite(x[ok]))
    assert rel_err(x[ok], np_solve(A32[ok], b32[ok])).max() < 1e-5


def test_spd_reads_lower_triangle_only():
    A, b = systems_with_cond(128, 5, 1e2, seed=9, spd=True)
    A32, b32 = A.astype(np.float32), b.astype(np.float32)
    junk = A32.copy()
    iu = np.triu_indices(5, 1)
    junk[:, iu[0], iu[1]] = 1e30
    np.testing.assert_array_equal(
        np.asarray(bsolve.solve(A32, b32, spd=True)),
        np.asarray(bsolve.solve(junk, b32, spd=True)),
    )


def test_import_is_lazy():
    """bsolve.py must import without JAX, and must not load the dylib at import."""
    code = textwrap.dedent(f"""
        import importlib.util, sys
        sys.modules['jax'] = None            # make `import jax` fail
        spec = importlib.util.spec_from_file_location('bsolve_standalone', {BSOLVE_PATH!r})
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        assert 'metalsci._capi' not in sys.modules
        assert m.available() is False
        try:
            m.solve([[1.0]], [1.0])
        except ImportError as e:
            assert 'needs JAX' in str(e), e
            print('LAZY_OK')
    """)
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert "LAZY_OK" in out.stdout, out.stdout + out.stderr


# ------------------------------------------------------------------------------ Differentiation and batching
def _well_conditioned(batch, n, seed):
    """cond <= 10 and well scaled (singular values in [1, 10]), so that central
    differences in f32 are accurate: the FD truncation error grows with ||A^-1||^3."""
    A, b = systems_with_cond(batch, n, 10.0, seed=seed)
    return jnp.asarray(10.0 * A, jnp.float32), jnp.asarray(b, jnp.float32)


@pytest.mark.parametrize("n", [2, 4, 8])
def test_check_grads(n):
    A, b = _well_conditioned(3, n, seed=20 + n)
    check_grads(
        lambda A, b: bsolve.solve(A, b),
        (A, b),
        order=1,
        modes=["rev"],
        atol=1e-2,
        rtol=1e-2,
        eps=1e-2,
    )


def test_check_grads_matrix_rhs():
    A, _ = _well_conditioned(2, 3, seed=30)
    B = jnp.asarray(
        np.random.default_rng(30).standard_normal((2, 3, 2)), jnp.float32
    )
    check_grads(
        lambda A, B: bsolve.solve(A, B),
        (A, B),
        order=1,
        modes=["rev"],
        atol=1e-2,
        rtol=1e-2,
        eps=1e-2,
    )


@pytest.mark.parametrize("n", [2, 3, 6, 8])
def test_grad_matches_jnp_linalg(n):
    A, b = _well_conditioned(512, n, seed=40 + n)

    def ours(A, b):
        return jnp.sum(bsolve.solve(A, b) ** 2)

    def ref(A, b):
        return jnp.sum(jnp.linalg.solve(A, b[..., None])[..., 0] ** 2)

    gA, gb = jax.grad(ours, argnums=(0, 1))(A, b)
    rA, rb = jax.grad(ref, argnums=(0, 1))(A, b)
    for g, r in ((gA, rA), (gb, rb)):
        g, r = np.asarray(g), np.asarray(r)
        rel = np.max(np.abs(g - r)) / np.max(np.abs(r))
        assert rel <= 1e-3, f"n={n} grad rel err {rel:.2e}"


def test_grad_spd_matches_jnp_linalg():
    A, b = systems_with_cond(256, 4, 10.0, seed=50, spd=True)
    A, b = jnp.asarray(A, jnp.float32), jnp.asarray(b, jnp.float32)
    gA, gb = jax.grad(
        lambda A, b: jnp.sum(bsolve.solve(A, b, spd=True) ** 2), argnums=(0, 1)
    )(A, b)
    rA, rb = jax.grad(
        lambda A, b: jnp.sum(jnp.linalg.solve(A, b[..., None])[..., 0] ** 2),
        argnums=(0, 1),
    )(A, b)
    for g, r in ((gA, rA), (gb, rb)):
        assert np.max(np.abs(g - r)) / np.max(np.abs(r)) <= 1e-3


def test_vmap():
    rng = np.random.default_rng(60)
    V, B, n = 3, 17, 5
    A = (rng.standard_normal((V, B, n, n)) + 4 * np.eye(n)).astype(np.float32)
    b = rng.standard_normal((V, B, n)).astype(np.float32)
    got = np.asarray(jax.vmap(bsolve.solve)(A, b))
    want = np.stack([np.asarray(bsolve.solve(A[v], b[v])) for v in range(V)])
    np.testing.assert_array_equal(got, want)
    # mixed: batched A, shared b; and vmap of grad
    got2 = np.asarray(jax.vmap(bsolve.solve, in_axes=(0, None))(A, b[0]))
    np.testing.assert_array_equal(
        got2[1], np.asarray(bsolve.solve(A[1], b[0]))
    )
    g = jax.vmap(jax.grad(lambda A, b: jnp.sum(bsolve.solve(A, b))))(A, b)
    g1 = jax.grad(lambda A, b: jnp.sum(bsolve.solve(A, b)))(A[2], b[2])
    np.testing.assert_array_equal(np.asarray(g[2]), np.asarray(g1))


def test_jit_grad():
    A, b = _well_conditioned(64, 4, seed=70)
    f = jax.jit(
        jax.grad(
            lambda A, b: jnp.sum(jnp.sin(bsolve.solve(A, b))), argnums=(0, 1)
        )
    )
    gA, gb = f(A, b)
    rA, rb = jax.grad(
        lambda A, b: jnp.sum(
            jnp.sin(jnp.linalg.solve(A, b[..., None])[..., 0])
        ),
        argnums=(0, 1),
    )(A, b)
    assert np.max(np.abs(gA - rA)) / np.max(np.abs(rA)) <= 1e-3
    assert np.max(np.abs(gb - rb)) / np.max(np.abs(rb)) <= 1e-3


def test_backward_uses_gpu(monkeypatch):
    calls = []
    real = bsolve._ffi_solve

    def spy(A, b, *, spd, transpose):
        calls.append(transpose)
        return real(A, b, spd=spd, transpose=transpose)

    monkeypatch.setattr(bsolve, "_ffi_solve", spy)
    A, b = _well_conditioned(8, 3, seed=80)
    jax.grad(lambda A, b: jnp.sum(bsolve.solve(A, b)), argnums=(0, 1))(A, b)
    assert calls == [False, True], calls
    # And in the compiled program: two custom calls to our target, one transposed,
    # and no LAPACK solve (no jnp.linalg fallback anywhere in the backward pass).
    hlo = (
        jax.jit(jax.grad(lambda A, b: jnp.sum(bsolve.solve(A, b))))
        .lower(A, b)
        .as_text()
    )
    calls_hlo = [
        line
        for line in hlo.splitlines()
        if f"custom_call @{bsolve.FFI_TARGET}(" in line
    ]
    assert len(calls_hlo) == 2, hlo
    assert sum("transpose = true" in line for line in calls_hlo) == 1, (
        calls_hlo
    )
    assert "lapack" not in hlo.lower() and "getrf" not in hlo.lower()


# ------------------------------------------------------------------------------ Determinism
def _bits(a):
    return np.asarray(a).view(np.uint32)


@pytest.mark.parametrize("spd", [False, True])
def test_bitwise_batch_position_invariant(spd):
    n, big = 6, 100_000
    A, b = systems_with_cond(big, n, 1e3, seed=90, spd=spd)
    A, b = A.astype(np.float32), b.astype(np.float32)
    i = 4321
    pos = int(np.random.default_rng(91).integers(big))
    alone = _bits(bsolve.solve(A[i : i + 1], b[i : i + 1], spd=spd))[0]

    A10, b10 = A[:10].copy(), b[:10].copy()
    A10[7], b10[7] = A[i], b[i]
    in10 = _bits(bsolve.solve(A10, b10, spd=spd))[7]

    Ab, bb = A.copy(), b.copy()
    Ab[[i, pos]], bb[[i, pos]] = (
        Ab[[pos, i]],
        bb[[pos, i]],
    )  # move system i to `pos`
    inbig = _bits(bsolve.solve(Ab, bb, spd=spd))[pos]
    np.testing.assert_array_equal(alone, in10)
    np.testing.assert_array_equal(alone, inbig)


def test_bitwise_run_to_run():
    A, b = systems_with_cond(50_000, 8, 1e3, seed=92)
    A, b = A.astype(np.float32), b.astype(np.float32)
    r1 = _bits(bsolve.solve(A, b))
    r2 = _bits(bsolve.solve(A, b))
    r3 = _bits(jax.jit(bsolve.solve)(A, b))
    np.testing.assert_array_equal(r1, r2)
    np.testing.assert_array_equal(r1, r3)


def test_bitwise_gradients():
    n, big = 4, 100_000
    A, b = systems_with_cond(big, n, 1e2, seed=93)
    A, b = A.astype(np.float32), b.astype(np.float32)
    g = jax.jit(
        jax.grad(lambda A, b: jnp.sum(bsolve.solve(A, b) ** 2), argnums=(0, 1))
    )
    i, pos = 17, int(np.random.default_rng(94).integers(big))
    gA1, gb1 = g(A[i : i + 1], b[i : i + 1])
    A10, b10 = A[:10].copy(), b[:10].copy()
    A10[3], b10[3] = A[i], b[i]
    gA10, gb10 = g(A10, b10)
    Ab, bb = A.copy(), b.copy()
    Ab[[i, pos]], bb[[i, pos]] = Ab[[pos, i]], bb[[pos, i]]
    gAb, gbb = g(Ab, bb)
    gAb2, gbb2 = g(Ab, bb)
    for x, y in (
        (gA1[0], gA10[3]),
        (gA1[0], gAb[pos]),
        (gb1[0], gb10[3]),
        (gb1[0], gbb[pos]),
        (gAb, gAb2),
        (gbb, gbb2),
    ):
        np.testing.assert_array_equal(_bits(x), _bits(y))


# ------------------------------------------------------------------------------ Throughput
@pytest.mark.perf
def test_perf_gpu_beats_jnp_at_64k():
    B, n = 65536, 6
    A, b = systems_with_cond(B, n, 1e2, seed=95)
    A, b = jnp.asarray(A, jnp.float32), jnp.asarray(b, jnp.float32)
    ours = jax.jit(bsolve.solve)
    ref = jax.jit(lambda A, b: jnp.linalg.solve(A, b[..., None])[..., 0])

    def p50(f):
        f(A, b).block_until_ready()
        ts = []
        for _ in range(15):
            t = time.perf_counter()
            f(A, b).block_until_ready()
            ts.append(time.perf_counter() - t)
        return float(np.median(ts))

    t_ours, t_ref = p50(ours), p50(ref)
    assert t_ours < t_ref, (
        f"GPU {t_ours * 1e3:.3f} ms vs jnp {t_ref * 1e3:.3f} ms"
    )

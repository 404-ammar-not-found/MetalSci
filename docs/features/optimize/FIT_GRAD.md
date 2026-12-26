# Differentiable curve fitting (implicit gradients)

`metalsci.optimize.curve_fit` returns fitted parameters p*(x, y) but no
derivatives. Unrolling the Levenberg–Marquardt loop would be slow and would
differentiate the iteration path rather than the solution. `fit_params` provides
reverse-mode gradients of p* with respect to the data from one small linear solve
per curve at the fitted solution.

```python
from metalsci.jax import fit_params          # JAX: jit / vmap / grad
from metalsci.mlx import fit_params         # MLX: mx.grad

p = fit_params('gaussian', x, y, initial, max_iter=40)   # [..., 4]; NaN rows = failed fits
```

## Scope

- **Models:** only the two built-in models, `gaussian` (A, c, σ, b) and
  `exponential` (A, τ, b). Their validation matches `curve_fit`.
- **Differentiable inputs:** `y` and `x` support reverse mode only (`grad`,
  `vjp`). `initial` gets a **zero** cotangent because a strict local minimum does
  not depend on the starting point. Forward mode (`jvp`, `jacfwd`) and
  higher-order derivatives are **not defined**.
- **Output:** only `params`. Use `curve_fit` when you need rss, status or
  iteration counts.
- **Failures:** a non-converged row (status ≠ 0) is returned as **NaN** and its
  cotangents are NaN. Other rows are unaffected. The `x` cotangent sums over
  rows, so it becomes NaN if any row failed. A singular Hessian at the solution
  also gives NaN or inf cotangents. Invalid models or shapes raise `ValueError`.
  Native errors raise `RuntimeError`.
- **Precision:** float32 throughout, in both the forward solver and the
  backward pass. There is no float64 path or CPU fallback for the fit. The JAX
  backward pass runs as ordinary JAX code on the JAX device. The forward pass is
  a host callback into the Metal solver.

## How it works

At a converged fit, the stationarity condition holds:

    g(p, x, y) = ∇ₚ ½‖f(x, p) − y‖² = Jᵀ r = 0

By the implicit function theorem, `dp*/d(x,y) = −H⁻¹ ∂g/∂(x,y)`, where

    H = ∂g/∂p = JᵀJ + Σᵢ rᵢ ∇²fᵢ        (full Hessian, including residual curvature)

The VJP solves `H v = p̄` and pulls `−v` back through `∂g/∂(x, y)`. For `y`, the
result is `ȳ = J v`.

- **JAX** (`metalsci/jax.py`): `jax.pure_callback(..., vmap_method="expand_dims")`
  calls `metalsci.optimize.curve_fit` with `backend="metal"`. A vmapped `x`
  makes one solver call per distinct row. `jax.custom_vjp` forms `H` with
  `jax.jacfwd` of `jax.grad` and the cross terms with `jax.vjp`, all vmapped
  over curves.
- **MLX** (`metalsci/_integrations/mlx_grad.py`): `metalsci.mlx.curve_fit` is imported locally
  and wrapped in `mx.custom_function`. `g` uses analytic first derivatives. `H`
  comes from n `mx.jvp`s of `g`, so curvature is included without hand-written
  second derivatives. The n×n solve uses `stream=mx.cpu`, because
  `mx.linalg.solve` has no GPU kernel. Everything else remains lazy.

## Numbers (M4, 2026-12-17)

`.venv/bin/python -m pytest tests/python/optimize/test_fit_grad.py -q`: 10 passed.

These tests use noisy data with noise σ = 0.15 and 3 curves × 48 samples. The
reference is the directional derivative from central differences of a float64
SciPy LM fit with tolerances of 1e-15.

| model | full-Hessian VJP max error (relative to max) | Gauss–Newton only (JᵀJ) |
|---|---:|---:|
| gaussian    | 5.0e-4 | 4.6e-1 |
| exponential | 2.1e-4 | 1.3e-1 |

The tests use tolerance 2e-3. The Gauss–Newton gradient is a **negative
control**: on the same data, the tests require it to exceed that tolerance by
more than 10×. A float32 finite difference through the Metal solver itself, with
h = 2e-2, agrees within 2%. That is as close as the solver's 2e-5 relative
convergence test allows.

## Invariants

- Gradients are valid only at a stationary point. That is why failed rows are
  NaN and are not reported as the initial guess.
- Residual curvature is load-bearing on noisy or misfit data, as the table shows.
  Do not replace `H` with `JᵀJ`.
- `jax.py` must not import MLX, and `_integrations/mlx_grad.py` must not import JAX.
  `metalsci.mlx` is imported lazily to avoid a circular re-export.

## Refuted / not done

- Gauss–Newton `H ≈ JᵀJ`: measured above as 13–46% wrong at σ = 0.15. Rejected.
- Differentiating through the unrolled LM iterations was not implemented. It
  would require a differentiable on-device loop and would differentiate the
  iteration path rather than the solution.

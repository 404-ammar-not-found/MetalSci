# Prior art: high-precision computing on Apple Silicon

Other projects already demonstrate f64-quality solves on Apple Silicon. This comparison
focuses on M4 compatibility, reproducible residuals and batches of tiny systems.

Researched 2026-12-17 with `gh search repos`, `gh api` and direct reads of upstream sources.
Evidence is tagged **[verified]** when the source was fetched and read during this check, and
**[recalled]** when it comes from background knowledge and was not re-fetched. Treat [recalled]
items as leads to confirm. I did not install or run any third-party project, so every number
below is the project's own claim and has not been reproduced here.

---

## Verdict per §0 claim

| §0 claim | Verdict | One-line reason |
|---|---|---|
| **1. Reproducible (Track R):** bitwise-identical `sum`/`dot`/`gemv` across launch shape, permutation and split, and CPU == GPU bitwise | **Partially done** | The algorithm (ReproBLAS binned summation) is published and shipped on CPU. NVIDIA CUB now ships a `gpu_to_gpu` deterministic reduce built on it. I found **no** Apple-GPU/Metal implementation, and none claiming CPU == Metal-GPU bitwise. The port is new; the method is not. |
| **2. Accurate (Track S):** f64-accurate solves on the f32-only Apple GPU | **Already done** (with caveats) ⚠️ | `solvyxtech/f64gpu` ships GPU LU/Cholesky solves on Apple Silicon with certified iterative refinement (backward error ≤ 64 eps). `Tangtaizong-BUAA/mps-fp64` runs `torch.linalg.solve` in float64 on MPS through software binary64 Metal kernels. **This is the escalation trigger.** |
| **3. Useful (Track B):** a differentiable, jittable, batched tiny-system solver | **Partially done** | Differentiable batched linear solves are mature in JAX (`lineax`, `jaxopt`) and PyTorch (`Theseus`). None of them runs on the Apple GPU. JAX has no maintained Metal backend, and MLX runs its `linalg` on the CPU. Only the Apple-GPU kernel plus the JAX FFI/`custom_vjp` wiring is new. |

Bridges: **S6** (refined batched tiny solves fully on the GPU) and **R7** (a reproducible df64
residual feeding refinement) have no prior art that I found. Of everything left in the plan,
these two are the strongest novelty candidates.

---

## (a) Apple-GPU frameworks: reproducible reductions or f64-accurate solves?

### Mainstream frameworks: no
- **MLX** (Apple) **[verified]**
  - `float64` works only on the CPU: "Arrays with type `float64` only work with CPU operations.
    Using `float64` arrays on the GPU will result in an exception."
    ([docs/src/python/data_types.rst](https://github.com/ml-explore/mlx/blob/main/docs/src/python/data_types.rst))
  - `linalg::{qr, svd, inv, pinv, cholesky_inv}` call `check_cpu_stream`, and `linalg::cholesky`
    calls `check_cpu_or_cuda_stream`. So on Apple Silicon they don't run on the Metal GPU
    ([mlx/linalg.cpp](https://github.com/ml-explore/mlx/blob/main/mlx/linalg.cpp)).
  - No reproducible-reduction mode found.
- **jax-metal** (Apple) **[verified]**: the last PyPI release is `0.1.1`, uploaded 2024-10-08
  (<https://pypi.org/project/jax-metal/>). There's no float64 and no linalg solve support
  **[recalled]**.
- **PyTorch MPS** **[recalled]**
  - MPS has no float64 ("MPS framework doesn't support float64").
  - `torch.linalg.solve` on MPS is f32 only.
  - `torch.use_deterministic_algorithms` promises run-to-run determinism where it's implemented.
    It does not promise accuracy or CPU == GPU bit equality.
- **tinygrad** **[recalled]**: the Metal backend has no float64, and there's no linalg solve
  kernel. Not relevant to either claim.

### Third-party projects: yes, f64-accurate solves exist ⚠️
1. **`solvyxtech/f64gpu`**: <https://github.com/solvyxtech/f64gpu> **[verified, README + source read]**
   - Created 2026-12-15, Apache-2.0, 0 stars when checked.
   - Provides "`float64` linear algebra on Apple Silicon GPUs (M5+)": GEMM via the **Ozaki
     scheme II** on Metal 4 `int8` TensorOps, with CRT reconstruction.
   - `lu_factor`/`cho_factor` use **CPU panels** (Accelerate) overlapped with **GPU trailing
     updates**, plus "certified iterative refinement (backward error <= 64 eps)", and fall back
     to `dgesv` when the certificate fails (`src/f64gpu/_f64/lu.py` docstring and `_refine`).
   - Intercepts `dgesv`/`dposv`/`dpotrf` inside Accelerate, so `np.linalg.solve` gets offloaded
     with no code changes.
   - Claims `np.linalg.solve` is 2.2–2.4× faster than Accelerate at n = 4096–8192 on an M5 Max,
     with relative error 2.5e-12.
   - **Requires an M5-family GPU** (`applegpu_g17+`). It won't run on this repo's M4 Pro.
2. **`Tangtaizong-BUAA/mps-fp64`**: <https://github.com/Tangtaizong-BUAA/mps-fp64> **[verified, README + file list + `backend.py`]**
   - Created 2026-11-18, MIT.
   - Software IEEE binary64 in Metal kernels for PyTorch eager mode on MPS. Arithmetic was
     checked with Berkeley TestFloat.
   - `backend.py` dispatches `_linalg_solve_ex`, `linalg_lu_factor_ex`, `linalg_lu_solve`,
     `linalg_cholesky_ex`, `cholesky_solve` and `linalg_solve_triangular`.
   - The README example runs `torch.linalg.solve` in float64 on `mps:0` and asserts that no op
     fell back to the CPU.
   - Tested on an **M4 Max**, so it's applicable to M4-class hardware like ours.
   - Its own benchmarks show general Gaussian FP64 GEMM **6× slower than the CPU** (0.16×), so
     the solves are accurate but probably not fast.
3. **`philipturner/metal-float64`**: <https://github.com/philipturner/metal-float64> **[verified]**
   - IEEE FP64 emulation library for Metal. Its README says "Still in the planning stage — not a
     finished library". Last push 2023-05.
   - An arithmetic substrate only, with no solver. Prior art for "f64 on the Apple GPU", not for
     solves.

### What's still different about Track S (for the human's decision)
- **Method.** Neither project does the plan's *classic f32-factor + df64-residual mixed-precision
  IR on the GPU*. f64gpu factors in emulated f64 (Ozaki-II GEMMs, CPU panels) and refines on top.
  mps-fp64 factors in software binary64. The plan's approach is the Langou/Buttari/Carson–Higham
  recipe, using the GPU's fast f32 path for the O(n³) work.
- **Hardware.** f64gpu is M5+ only. On M1–M4, mps-fp64 is the only f64 solve found, and it's
  slow on dense GEMM.
- **Integration.** Neither is a JAX backend.
- **Maturity.** Both are weeks old and have 0–2 stars. Neither was reproduced here.
- **Not yet claimed by anyone found:** "never silently wrong" reporting (`converged=False`)
  across the whole conditioning sweep, and *reproducible* refinement (R7).

**Options for the human** (my reading, not a decision):
1. Continue Track S, re-framed as "f32-speed GPU factorisation + df64 IR on M1–M4, compared
   against f64gpu/mps-fp64". Add those two as baselines in S5.
2. Narrow Track S to S6 (batched tiny refined solves) and R7.
3. Drop Track S.

---

## (b) ReproBLAS and GPU ports
- **ReproBLAS**: <https://github.com/willow-ahrens/ReproBLAS> **[verified]**
  - Created 2015, last push 2024-04-30, 21 stars. CPU and MPI only. Project page:
    <https://bebop.cs.berkeley.edu/reproblas/> [recalled].
- **Papers** **[recalled]**
  - Demmel & Nguyen, "Fast Reproducible Floating-Point Summation", ARITH 2013;
    "Parallel Reproducible Summation", IEEE TC 64(7), 2015.
  - Ahrens, Demmel & Nguyen, "Algorithms for Efficient Reproducible Floating Point Summation",
    ACM TOMS 46(3), 2020, <https://doi.org/10.1145/3389360>. Tech report:
    "Efficient Reproducible Floating Point Summation and BLAS", UCB/EECS-2016-121.
- **NVIDIA CUB/CCCL deterministic reduce** **[verified]**
  - `cub::DeviceReduce` takes a `cuda::execution::determinism` requirement: `not_guaranteed`,
    `run_to_run` (the default) or `gpu_to_gpu` ("Yes (partial)").
  - The `gpu_to_gpu` path is in `cub/cub/detail/rfa.cuh` ("RFA" = Reproducible Floating-point
    Accumulator, the Ahrens–Demmel–Nguyen binned method) and `dispatch_reduce_deterministic.cuh`
    (<https://github.com/NVIDIA/cccl/blob/main/docs/cub/determinism.rst>).
  - This is the closest shipped GPU analogue of Track R. It's CUDA only, covers reduce only (no
    dot/gemv), and makes no CPU == GPU claim.
- **cuBLAS** **[recalled]**
  - Its "Results reproducibility" guarantee is bitwise run-to-run on the same architecture and
    toolkit (with `CUBLAS_WORKSPACE_CONFIG` for multi-stream). It is not cross-architecture, not
    accurate-by-construction, and not CPU-equal.
  - No ReproBLAS-style mode in cuBLAS was found.
- **ExBLAS** (Collange, Defour, Graillat, Iakymchuk): <https://github.com/riakymch/exblas>
  **[verified repo exists, last push 2021-09]**. Reproducible and correctly-rounded BLAS through
  long accumulators plus floating-point expansions, on CPU, CUDA and OpenCL GPUs [recalled].
  Paper: Collange et al., "Numerical reproducibility for the parallel reduction on multi- and
  many-core architectures", *Parallel Computing* 49, 2015.
- **Intel MKL CNR** (Conditional Numerical Reproducibility) **[recalled]**: CPU only, and it
  pins the code path rather than using a binned method.
- **Apple / Metal:** `gh search repos` for "reproducible summation metal", "binned summation gpu
  reproducible" and "ReproBLAS" returned **nothing Metal-related** **[verified]**. Absence of
  evidence only covers GitHub repo search.

## (c) Key mixed-precision refinement papers **[recalled]**
- Langou, Luszczek, Kurzak, Buttari & Dongarra, "Exploiting the performance of 32 bit floating
  point arithmetic in obtaining 64 bit accuracy", SC06. Buttari et al., "Mixed precision
  iterative refinement techniques for the solution of dense linear systems", IJHPCA 21(4), 2007.
  This is the original f32-factor/f64-residual recipe, and the plan's algorithm.
- Carson & Higham, "A New Analysis of Iterative Refinement and Its Application to Accurate
  Solution of Ill-Conditioned Sparse Linear Systems", SIAM J. Sci. Comput. 39(6), 2017,
  <https://doi.org/10.1137/16M1091356>. Introduces GMRES-IR.
- Carson & Higham, "Accelerating the Solution of Linear Systems by Iterative Refinement in Three
  Precisions", SIAM J. Sci. Comput. 40(2), 2018, <https://doi.org/10.1137/17M1140819>. Gives the
  convergence condition `cond·u_f ≲ 1` that the plan's "honest limits" rely on.
- Haidar, Tomov, Dongarra & Higham, "Harnessing GPU Tensor Cores for Fast FP16 Arithmetic to
  Speed up Mixed-Precision Iterative Refinement Solvers", SC18,
  <https://doi.org/10.1109/SC.2018.00050>. Also Haidar et al., Proc. R. Soc. A 476, 2020.
  MAGMA ships these as `magma_dsgesv`/`dhgesv_iteref` [recalled].
- Higham & Mary, "Mixed precision algorithms in numerical linear algebra", Acta Numerica 31,
  2022. The survey.
- Ozaki scheme: Ozaki, Ogita, Oishi & Rump, Numer. Algorithms 59, 2012. Ozaki-II: Ozaki,
  Uchino & Imamura, 2024/2025. **f64gpu uses Ozaki-II.** On int8 TensorOps it's a competing route
  to f64 on low-precision hardware.
- df64 / double-float: Dekker 1971; Hida, Li & Bailey, QD library (2001); Thall,
  "Extended-precision floating-point numbers for GPU computation", 2006. Basis of
  `kernels/numerics/df64.metal`.

## (d) Differentiable batched solvers
- **lineax** (Kidger): <https://github.com/patrick-kidger/lineax> **[verified: active, last push
  2026-12-15, 594 stars]**. JAX linear solvers (LU, Cholesky, QR, CG, …) that support
  `jit`/`vmap`/`grad`, with implicit-diff adjoints. Runs wherever JAX runs, so not on the Apple
  GPU.
- **optimistix** (Kidger): <https://github.com/patrick-kidger/optimistix> [recalled]. Nonlinear
  solvers built on lineax.
- **jaxopt** (Google): <https://github.com/google/jaxopt> **[verified: README "Hardware
  accelerated, batchable and differentiable optimizers"; repo still receiving pushes
  2026-12]**. Its docs say it is being merged into optax and is in maintenance mode [recalled].
  Implicit differentiation through `linear_solve`.
- **Theseus** (Meta): <https://github.com/facebookresearch/theseus> **[verified: last push
  2025-01]**. PyTorch differentiable nonlinear least squares with batched dense and sparse
  (cuSolver/BaSpaCho) linear solvers. CUDA oriented.
- Others [recalled]: `torch.linalg.solve` (batched, autograd, f32 on MPS);
  `cvxpylayers`/`qpth`/OptNet (differentiable QP layers, which use batched KKT solves).
- **Gap:** none of these dispatch a batched n ≤ 8 solve to the **Apple GPU** from **JAX**. That
  integration, plus the B3 bitwise batch-position invariance and the S6 GPU-side refinement,
  is what Track B adds.

---

## Refuted / dropped search leads
- `gh search repos` for "iterative refinement metal apple gpu", "mixed precision iterative
  refinement metal", "double-float metal shader" and "df64 metal" returned no results. That
  doesn't show absence: the two ⚠️ projects only turned up under "metal-float64".
- `philipturner/metal-float64` looked like the main f64-on-Apple-GPU prior art, but it's an
  unfinished arithmetic library with no solver.

## Reproduce this check
```bash
gh search repos "metal-float64" --limit 8
gh search repos "ReproBLAS" --limit 8
gh api repos/solvyxtech/f64gpu/readme -q .content | base64 -d
gh api repos/solvyxtech/f64gpu/contents/src/f64gpu/_f64/lu.py -q .content | base64 -d | head -12
gh api repos/Tangtaizong-BUAA/mps-fp64/contents/mps_fp64/backend.py -q .content | base64 -d | grep -n linalg_solve
curl -sL https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/linalg.cpp | grep -n check_cpu
gh api repos/NVIDIA/cccl/contents/docs/cub/determinism.rst -q .content | base64 -d | head -60
```

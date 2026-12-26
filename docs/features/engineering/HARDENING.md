# Framework hardening audit

## Findings and changes

The [design review](../../FRAMEWORK_DESIGN.md) and static primitive inventory
identified 246 multiplication sites in 39 package files, 178 additions in 35,
and 93 reshapes in 18. These are syntax counts, not duplicated implementations
or profiles. Preserve independent oracle arithmetic, including the 263-line
oracle, rather than importing production operations into it. The large native
MLP and refinement modules retain their specialised scheduling and precision.

- Separate compiler orchestration (27 lines), symbolic expressions and traversal
  (73), exact interning and fusion policy (43), and storage planning/emission
  (44). The pass interface is an immutable expression root. No new replay cost.
- Move graph descriptor checks and encoding out of the 260-line tensor C wrapper
  into a private ObjC++ translation unit. The 135-line bridge still owns command
  submission, lifetime and exception handling. The array ABI is separate.
- All registered operations expose `op.spec` with backend, arity,
  precision, family and execution entry. Dedicated calls have no numeric graph
  opcode (`-1` sentinel); single-node encodings do not imply public graph support.
  Import checks reject a missing contract, wrong backend or storage mismatch.
  This is registration coverage, not a claim that every public callable is an op.
- `variance`, `covariance`, `trapezoid`, `trapezoid_grid` and `interp_grid` now
  check destination capacity and aliasing before writing `out=`. Uniform
  trapezoid supports `keepdims`. Composite operations can still allocate scratch.
  Resident-only operations do not expose fictitious host or float64 choices.
- Four threads each run 100 compiled replays with independent bounded pools,
  allocation churn, post-exit view lifetime and closed-graph checks. This is
  not proof of leak freedom or support for racing writes into shared storage.

```sh
.venv/bin/python tools/maintenance/audit_primitives.py
.venv/bin/python -m pytest tests/python/core/test_hardening.py tests/python/core/test_operators.py
```

## Completed resident matrix products

M4 Pro median ± MAD in µs, float32 square products, 11 alternating samples after
three warmups. Inputs are prepared before timing, using each backend's own
layout (Fortran for SciPy BLAS). Outputs are newly returned and completed each
call, without GPU readback in the timed region. CPU implementations use their
default thread policies. Every path checks float32 and max-norm relative error
below 1e-5 against the same NumPy float64 reference. Missing packages are reported.

| Implementation | 512 | 2048 |
|---|---:|---:|
| NumPy | 112 ± 9 | 5790 ± 396 |
| SciPy BLAS | 114 ± 5 | 5693 ± 191 |
| JAX CPU | 192 ± 15 | 6240 ± 57 |
| PyTorch MPS | 443 ± 31 | 4369 ± 394 |
| MLX GPU | 486 ± 69 | 4117 ± 536 |
| MetalSci MPS | 502 ± 106 | 4086 ± 100 |

```sh
for n in 512 2048; do
  uv run --no-project --python .venv/bin/python --with torch python benchmarks/core/bench_compare.py --size "$n" --reps 11
done
```

CPU BLAS wins at 512. At 2048 the three GPU implementations are close relative
to the observed dispersion. This measures one primitive, not training, host
transfers, or a framework-wide ranking. No routing threshold was changed.

## Installation and replacement

The [wheel matrix](WHEELS.md) exposed a real failure: XLA FFI API 0.5 handlers
built from JAX 0.12 headers were rejected by API 0.1 on CPython 3.10. Building
against jaxlib 0.6.2 headers instead passed the same JIT product on CPython
3.10/3.11/3.12 with JAX 0.6.2/0.10.2/0.12.2 respectively (max error 5.7e-6).
Use `--jax-ffi --matrix` to repeat. `--previous` installs an older wheel before
replacement and runs `uv pip check` and the NumPy-only smoke suite. The local
replacement used a prior development build of 0.8.0, not an earlier release.
This does not cover every possible optional dependency combination.

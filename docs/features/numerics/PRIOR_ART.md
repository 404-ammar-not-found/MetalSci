# Numerical methods and related work

## Reproducible reductions

[MetalSci reductions](REPRODUCIBLE_REDUCTIONS.md) accumulate float32 inputs or
products in an exact integer superaccumulator. Rounding after the merge makes
the result independent of the reduction tree within the documented input limits.
Reproducibility and accuracy are separate properties: a fixed-width binned
accumulator can return the same answer across permutations and still lose small
terms under cancellation.

- [ReproBLAS](https://bebop.cs.berkeley.edu/reproblas/) and Ahrens, Demmel and
  Nguyen, [Algorithms for Efficient Reproducible Floating Point Summation](https://doi.org/10.1145/3389360), describe binned summation.
- [ExBLAS](https://github.com/riakymch/exblas) uses long accumulators and
  floating-point expansions for reproducible BLAS operations.
- [NVIDIA CUB](https://github.com/NVIDIA/cccl/blob/main/docs/cub/determinism.rst)
  distinguishes run-to-run and GPU-to-GPU determinism.

## Precision and iterative refinement

[Dense SPD refinement](../linalg/REFINED_SOLVE.md) uses a float32 factor and a
higher-precision residual. [Tiny batched refinement](../linalg/REFINED_BATCH.md)
uses three float32 limbs for the inputs. Neither method provides a general
binary64 dtype. [Two-limb arithmetic](DF64_PRECISION.md) extends significand
precision but retains the float32 exponent range.

- Langou et al., *Exploiting the performance of 32 bit floating point arithmetic
  in obtaining 64 bit accuracy* (SC06), describe mixed-precision correction.
- Carson and Higham analyse [GMRES-based refinement](https://doi.org/10.1137/16M1091356)
  and [refinement in three precisions](https://doi.org/10.1137/17M1140819).
  Conditioning and factor precision constrain convergence.
- Other Apple GPU approaches include [f64gpu](https://github.com/solvyxtech/f64gpu)
  (hybrid factorisation and GPU updates) and [mps-fp64](https://github.com/Tangtaizong-BUAA/mps-fp64)
  (software binary64). These are method references, not measured baselines.

## Differentiable solves

[MetalSci's batched solver](../linalg/DIFFERENTIABLE_BATCHED_SOLVE.md) uses an
adjoint solve and outer product rather than differentiating through pivot choices.
[Lineax](https://github.com/patrick-kidger/lineax) and
[JAXopt](https://github.com/google/jaxopt) also support implicit differentiation.
MetalSci's [JAX integration](../../ARCHITECTURE.md#jax-execution) uses CPU XLA FFI calls to
reach Metal, not a native JAX device.

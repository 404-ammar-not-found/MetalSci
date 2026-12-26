# Native operation map

Use the same domain under `kernels/`, `src/ops/` and `tests/cpp/`. Public C++ headers stay in `include/metalsci/ops/` so existing includes keep working.

| Domain | Metal sources | Host code | Tests |
| --- | --- | --- | --- |
| [cluster](cluster/) | Assignment, permutation, EMA and revival | [native driver](../src/ops/cluster/resident.cpp) | [tests](../tests/python/cluster/) |
| [signal](signal/) | FFT stages and convolution | [mixed radix](../src/ops/signal/fft.cpp), [array bindings](../src/capi/core/capi_arrays.mm) | [spectral tests](../tests/python/signal/test_spectral.py) |
| [core](core/) | Stable tiled buckets, strided arithmetic, region copies, elementwise operations, fills, tree and compensated sums | [wrappers](../src/ops/core/) | [tests](../tests/cpp/core/) |
| [linalg](linalg/) | CSR products, CG, matmul, Cholesky, batched solves and refinement | [wrappers and MPS](../src/ops/linalg/) | [tests including CPU matmul](../tests/cpp/linalg/) |
| [nn](nn/) | Activations, transpose, losses and updates | [wrappers and MLP](../src/ops/nn/) | [tests](../tests/cpp/nn/) |
| [numerics](numerics/) | Two-limb arithmetic and reproducible reductions | [wrappers](../src/ops/numerics/) | [tests](../tests/cpp/numerics/) |
| [optimize](optimize/) | Curve fitting, peak models and Voigt profiles | [wrappers and workspace](../src/ops/optimize/) | [tests](../tests/cpp/optimize/) |

The [runtime tests](../tests/cpp/runtime/) cover the Metal infrastructure itself. Shared test helpers stay at the root of `tests/cpp/`.

## Build and test one domain

```sh
cmake --build build
ctest --test-dir build -L linalg --output-on-failure
```

- Register each new shader in [Sources.cmake](Sources.cmake). Use a unique basename: `linalg/cholesky.metal` generates `kernels_cholesky.h` and `cholesky_msl`.
- The manifest controls embedding, not runtime compilation order. Refinement combines `df64`, `refine` and, for batches, `refine_batch` in that order. Keep safe math enabled.
- MLX reads `voigt.metal` and `multi_peak.metal` through [package resources](../python/metalsci/_kernels/). Keep the relative links intact and run the [wheel checks](../tools/packaging/build_wheel.py) after moves.
- Follow the [contribution guide](../CONTRIBUTING.md#adding-a-kernel-the-golden-path) for wrapper and test registration.

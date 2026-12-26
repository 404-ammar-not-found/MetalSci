# Chunked training steps (many SGD steps per command buffer)

`src/ops/nn/mlp.mm` · `include/metalsci/ops/mlp.h` ·
`tests/python/mlp/test_mlp_auto.py`

## Submission cost

A synchronised 1×1 resident matmul costs 95–110 µs on an M4 Pro. At small
batch sizes, paying that cost per training step can dominate the arithmetic.
`METALSCI_PROFILE=1` reports encoding, wait and GPU times.

## Execution

1. **`train_steps(n)` encodes `n` consecutive SGD steps into ONE command buffer.**
   Each chunk pays for one round trip. Metal tracks read-after-write dependencies
   inside a command buffer, and each SGD update is a
   read-after-write on the same resident parameter buffers.

2. **`nn_reduce_sum_axis0`** uses one threadgroup per output column for a
   parallel tree reduction across the batch.

3. **MPS object caching** reuses `MPSMatrixMultiplication` and `MPSMatrix`
   views for each `(batch, chunk slot)`.

4. **MPS `transposeLeft` / `transposeRight`** for the three backward contractions, so
   `xᵀ` / `h1ᵀ` / `W2ᵀ` are never materialised. The descriptors use the stored
   shapes; `interiorColumns` is K *after* transposition.

5. **A `Coalescer`** holds one compute encoder open across consecutive kernel
   dispatches and closes it only when an MPS matmul needs the buffer — PyTorch MPS's
   `endKernelCoalescing()`. Serial dispatch means read-after-write chains inside a
   group need no explicit barriers.

The GPU reduces the loss into `loss_sums[slot]` for each step.

## Load-bearing invariants

> **`train_steps(n)` must stay bit-identical to `n` separate `train_step()` calls.**
> The whole premise is that batching changes *when* work is submitted, never what is
> computed. `test_chunked_matches_per_step` in `tests/python/mlp/test_mlp_auto.py` asserts
> exact equality (`max|Δ| == 0`) on all four parameter arrays, not a tolerance.

- Chunk slot `i` reads rows `[i·batch, (i+1)·batch)`. The two GEMMs that read `x` use
  `MPSMatrix initWithBuffer:offset:descriptor:` at that row offset; the label buffer
  binding is offset to match.
- Input/label buffers are sized `max_batch × chunk_steps`; activations stay sized to
  one batch. Sizing activations by the chunk would multiply their memory by
  `chunk_steps` for no benefit.
- `_capi/mlp.py` checks that `upload_chunk` supplies `n_steps × batch` rows
  before the native copy.

## Measurements

`.venv/bin/python examples/scientific/train_mnist.py --bench-only --batch <B> --hidden <H>`, or
the full sweep with `--calibrate`. Apple M4 Pro, `chunk_steps=128`:

| batch | `hidden=128` GPU | CPU | speedup | `hidden=1024` GPU | CPU | speedup |
|------:|-----------------:|----:|--------:|------------------:|----:|--------:|
| 32 | 0.124 ms | 0.097 ms | 0.79× | 0.200 ms | 0.319 ms | **1.60×** |
| 128 | 0.137 ms | 0.179 ms | **1.31×** | 0.274 ms | 0.664 ms | **2.42×** |
| 512 | 0.206 ms | 0.446 ms | **2.17×** | 0.605 ms | 1.827 ms | **3.02×** |
| 2048 | 0.496 ms | 1.382 ms | **2.79×** | 2.023 ms | 6.400 ms | **3.16×** |

At `hidden=128` the GPU crossover is around batch 60. With `hidden=1024`,
the GPU wins at batch 32 in this sweep.

## Limits

The trainer uses MPS for matrix products. At batch 1, the custom 64×64 tile
launches just two threadgroups for `[1,784] @ [784,128]`. The resulting step
measures 0.918 ms versus 0.336 ms with MPS. Fewer encoders do not compensate
for idle lanes. MPS operations require ordinary command buffers; the trainer
does not overlap chunks or use indirect command buffers.

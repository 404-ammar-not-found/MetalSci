# `metalsci` — Python package

The Python front-end + ctypes binding over the native Metal runtime
(`build/libmetalsci.dylib`).

```python
import metalsci

metalsci.device_name()                        # "Apple M4 Pro"
metalsci.matmul(a, b, device="mps")           # jnp.matmul-style, explicit backend
m = metalsci.Mlp(784, 1024, 10, max_batch=512)  # resident GPU MLP trainer
m.set_params(W1, b1, W2, b2)
m.upload_batch(x, y); loss = m.train_step(lr=0.5)
```

| Module | What it is |
|---|---|
| `metalsci` | Public API: `matmul(device=)`, `device_name`, `Mlp`, `DeviceBuffer` |
| `metalsci._capi` | Low-level ctypes binding to the flat C ABI |
| `metalsci.ffi` | `matmul` as a jittable XLA FFI custom call |
| `metalsci.data` | MNIST download / cache / parse |
| `metalsci.reference` | Pure-NumPy golden reference (matches `jax.grad`) |
| `metalsci.signal` | Batched spectral filtering and peak detection |
| `metalsci.stats` | Bootstrap intervals and model comparison |

Build the dylib first (`cmake --build build`), then `import metalsci` works from the
repo, or `uv pip install --python .venv -e .` to install. See the root
[`README.md`](../README.md) and [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

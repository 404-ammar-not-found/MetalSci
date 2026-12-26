# Shared ctypes signatures

The Python wrappers declare 55 native functions through `_bind(name, restype,
*argtypes)` in `python/metalsci/_capi/_runtime.py`. The 31 core declarations
run at import. Repro (11), refinement (2) and Metal fitting (4) bind on first
use. CPU fitting (2), resident async MPS (4) and the MLX source accessor (1)
also bind lazily. JAX FFI registration remains separate.

`getattr(lib, name)` returns the cached function used by the wrappers, unlike
`lib[name]`. Repeating a declaration returns that function; a conflicting
signature raises `TypeError` rather than changing a live caller's argument or
return types. Use `None` for C `void`, `c_void_p` for opaque handles (never a
32-bit integer), and match the widths and argument order in `include/metalsci/capi/`.
The private multi-peak signature lives in `src/capi/optimize/capi_multi_peak.mm`.

`optimize/_bindings.py` builds each signature from immutable argument tuples.
The loss path previously rewrote its declaration on every call using the plain
fit function's mutable `argtypes`. It now binds independently and only once.
The helper does not infer C types, validate arrays, interpret status codes or
select a backend. No kernel, math mode, public API or native ABI changed.

From a built checkout with a Metal GPU:

```sh
PYTHONPATH="$PWD/python" METALSCI_DYLIB="$PWD/build/libmetalsci.dylib" \
  python -m pytest tests/python/core/test_capi_bindings.py
```

These checks inspect real ctypes signatures, exercise conflicting declarations,
verify lazy fitting without optional dependencies, and round-trip resident
buffers through exact reductions. This is a maintenance change, not a throughput
claim. `python benchmarks/optimize/bench_fit_reliability.py` exercises repeated linear and
robust Metal fits end to end; it does not isolate binding overhead.

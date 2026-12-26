# Operator registration and backend contracts

The framework exposes 27 registered operations with 28 resident execution paths, including fused
squared sums, interpolation, Euclidean norms and triangular solves. Previously only
matrix multiplication had discoverable backend metadata. See the [generated table](../../API.md).

```python
import metalsci as ms

op = ms.operators.lookup('linalg.matmul')
assert op.function is ms.matmul
assert op.resident == ('mps', 'metal')
assert op.host == ('mps', 'metal', 'cpu')
```

`Operator.spec` records shape rule, storage, compute, accumulation, alias policy and numerical
semantics from `schema/operators.csv`. These are descriptive contracts, not a replacement
for operation-specific validators. `entry=graph` identifies publicly recordable operations.

`registered()` lists canonical names. `lookup()` raises `KeyError` for unknown
names. The registry describes supported implementations, not hardware availability,
installed extras or routing policy. `auto` is not a backend. Metadata describes
float32 execution, not every host input convertible to float32. The eager
[int32 subset](EXECUTION.md) uses the same arithmetic opcodes but separate kernels. Only resident
calls support `out=`. Eager arithmetic uses immutable lowering metadata, not the
public registry. Replay has no discovery step. See [precision and graph policies](CONFORMANCE.md).

The registry test generates ten deterministic shape/value examples per resident
path against NumPy, including destination identity and rejection of invalid outputs.
It is not exhaustive over layouts, exceptional values or backend combinations.

## Adding an operation

1. Implement and export the function with an explicit signature and docstring.
2. Register its callable in [operators.py](../../../python/metalsci/operators.py).
   Define contracts in [operators.csv](../../../schema/operators.csv), run
   `python tools/quality/generate_ops.py` and rebuild the native targets.
   [specs.py](../../../python/metalsci/_core/specs.py) consumes the generated Python table.
   The pointwise and axis entries are derived from these specifications. Derive any
   multi-backend list from the dispatch implementation, as for `linalg.matmul`.
3. Add an independent reference to [the contract suite](../../../tests/python/core/test_operators.py).
   Exercise each backend explicitly. Add dedicated precision, shape, transfer and
   failure tests where the generic positive input case is insufficient.
4. Regenerate the reference and run the checks:

```sh
.venv/bin/python tools/quality/api_reference.py
.venv/bin/python -m pytest tests/python/core/test_operators.py -ra
.venv/bin/python tools/quality/api_reference.py --check
```

The suite checks output identity, dtype, public alias identity and numerical
agreement on all 28 paths, plus invalid registrations and differing boolean
input policies. Refined solves, scalar reductions and fitting are not registered;
they have independent precision, residency and backend policies. This is not a
plugin interface or a replacement for numerical regression tests.

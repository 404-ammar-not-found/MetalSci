"""Discover built-in implementations without probing devices or moving operands."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

from . import linalg
from ._core import indexing, pointwise, reductions, scientific, specs
from .dtypes import Precision
from ._dispatch.matmul import HOST_MATMUL, RESIDENT_MATMUL

__all__ = ['Operator', 'registered', 'lookup']


@dataclass(frozen=True, slots=True)
class Operator:
    """Public operation and supported float32 paths, not a hardware availability check."""

    name: str
    function: Callable[..., object]
    resident: tuple[str, ...]
    host: tuple[str, ...] = ()
    dtype: str = Precision().storage
    supports_out: bool = True  # resident output only

    @property
    def graph_spec(self) -> specs.Spec | None:
        return specs.SPECS.get(self.name)

    @property
    def spec(self) -> specs.Spec:
        return specs.CONTRACTS[self.name]

    @property
    def precision(self) -> Precision:
        return self.spec.precision


def _register(entries: Iterable[Operator]) -> Mapping[str, Operator]:
    table: dict[str, Operator] = {}
    for op in entries:
        if op.name in table:
            raise ValueError(f'duplicate operator: {op.name}')
        if not op.resident or 'auto' in op.resident or 'auto' in op.host:
            raise ValueError(f'expected concrete operator backends: {op.name}')
        table[op.name] = op
    return MappingProxyType(table)


# Registration is static; eager calls and plans never perform a registry lookup.
_BUILTINS = _register([

    *(Operator(s.name, getattr(pointwise, s.name), (s.backend,)) for s in specs.POINTWISE.values()),
    Operator('transpose', pointwise.transpose, ('metal',)),
    *(Operator(s.name, getattr(scientific if s is specs.SQUARE else reductions, s.name),
               (s.backend,)) for s in specs.SPECS.values() if s.kind == 'axis'),
    *(Operator(s.name, getattr(scientific, s.name), (s.backend,))
      for s in specs.SPECS.values() if s.kind in ('statistics', 'quadrature', 'interpolation', 'filter')),
    *(Operator(s.name, getattr(indexing, s.name), (s.backend,))
      for s in specs.CONTRACTS.values() if s.kind in ('index', 'group')),
    Operator('linalg.norm', linalg.norm, ('metal',)),
    Operator('linalg.solve_triangular', linalg.solve_triangular, ('metal',)),
    Operator('linalg.cholesky', linalg.cholesky, ('metal',), ('gpu', 'cpu')),
    Operator('linalg.batched_solve', linalg.batched_solve, ('metal',), ('gpu', 'cpu')),
    Operator('linalg.bmm', linalg.bmm, ('mps',)),
    Operator('linalg.matmul', linalg.matmul, RESIDENT_MATMUL,
             tuple(name for name in HOST_MATMUL if name != 'auto')),
])
if _BUILTINS.keys() != specs.CONTRACTS.keys() or any(
        op.spec.backend not in op.resident or op.precision.storage != op.dtype for op in _BUILTINS.values()):
    raise RuntimeError('resident operator contract mismatch')


def registered() -> tuple[str, ...]:
    """Return canonical names of operations with published backend contracts."""
    return tuple(_BUILTINS)


def lookup(name: str) -> Operator:
    """Return immutable metadata for a registered name; unknown names raise KeyError."""
    return _BUILTINS[name]

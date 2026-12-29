"""Discover built-in implementations without probing devices or moving operands."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from . import linalg, routing
from ._core import ops, specs
from ._dispatch.matmul import HOST_MATMUL, RESIDENT_MATMUL
from .dtypes import Precision

__all__ = ("Operator", "registered", "lookup")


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
            raise ValueError(f"duplicate operator: {op.name}")
        if not op.resident or "auto" in op.resident or "auto" in op.host:
            raise ValueError(f"expected concrete operator backends: {op.name}")
        if (
            op.spec.backend not in op.resident
            or op.precision.storage != op.dtype
        ):
            raise RuntimeError(
                f"resident operator contract mismatch: {op.name}"
            )
        table[op.name] = op
    return MappingProxyType(table)


# Only these implementations accept host operands. Keep discovery independent
# of the documentation schema so runtime checks can detect backend drift.
_HOST_DEVICES = MappingProxyType(
    {
        linalg.matmul: HOST_MATMUL,
        linalg.cholesky: routing.DEVICES,
        linalg.batched_solve: routing.DEVICES,
    }
)


def _bind(spec: specs.Spec) -> Operator:
    namespace, _, name = spec.name.rpartition(".")
    function = getattr(linalg if namespace == "linalg" else ops, name)
    resident = (
        RESIDENT_MATMUL if function is linalg.matmul else (spec.backend,)
    )
    host = tuple(
        device
        for device in _HOST_DEVICES.get(function, ())
        if device != "auto"
    )
    return Operator(spec.name, function, resident, host)


# Bind once in contract order. Eager calls and plans use direct imports.
_BUILTINS = _register(_bind(spec) for spec in specs.CONTRACTS.values())


def registered() -> tuple[str, ...]:
    """Return canonical names of operations with published backend contracts."""
    return tuple(_BUILTINS)


def lookup(name: str) -> Operator:
    """Return immutable metadata for a registered name; unknown names raise KeyError."""
    return _BUILTINS[name]

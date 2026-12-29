"""Resident precision contracts, independent of optional host frameworks."""

from __future__ import annotations

from dataclasses import dataclass
from ctypes import c_float
from enum import Enum
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

__all__ = (
    "promotion",
    "Precision",
    "result_type",
    "require_storage",
    "float32",
    "int32",
    "int64",
    "bool_",
    "complex64",
    "sparse_index",
    "spectral",
    "sparse_product",
    "float16",
    "bfloat16",
)


class PackedDType(Enum):
    float16 = "float16"
    bfloat16 = "bfloat16"


float16, bfloat16 = PackedDType
bool_: np.dtype[np.bool_] = np.dtype("bool")
int64: np.dtype[np.int64] = np.dtype("int64")
int32: np.dtype[np.int32] = np.dtype("int32")
complex64 = np.dtype("complex64")
float32: np.dtype[np.float32] = np.dtype("float32")


@dataclass(frozen=True, slots=True)
class Precision:
    """Storage, arithmetic and accumulation policy for a resident execution path."""

    storage: str = float32.name
    compute: str = float32.name
    accumulation: str = "none"


# Domain-specific contracts, not implicit Tensor promotions.
sparse_index = Precision("int32", "int32")
spectral = Precision("float32-pair", "complex64", "complex64")
sparse_product = Precision("float32", "float32", "fma-f32")


def require_storage(dtype) -> np.dtype:
    """Validate a resident storage request without falling back or silently narrowing."""
    if dtype is None or np.dtype(dtype) != float32:
        raise TypeError("resident storage requires native float32")
    return float32


_promote = ContextVar("promote", default=False)


@contextmanager
def promotion(*, enabled: bool = True):
    """Locally allow mixed real/integer arithmetic to widen to float32, with possible rounding."""
    token = _promote.set(enabled)
    try:
        yield
    finally:
        _promote.reset(token)


def result_type(*operands) -> np.dtype:
    """Infer the computation dtype under the current promotion policy."""
    if not operands:
        raise TypeError("expected at least one operand")
    storage: set[np.dtype] = set()
    for value in operands:
        if isinstance(value, (int, float, np.integer, np.floating)):
            continue
        if isinstance(value, PackedDType) or isinstance(
            getattr(value, "dtype", None), PackedDType
        ):
            storage.add(float32)
        elif isinstance(value, (str, np.dtype, type)):
            storage.add(np.dtype(value))
        elif getattr(value, "device", None) == "gpu" and not isinstance(
            value, np.ndarray
        ):
            storage.add(value.dtype)
        else:
            raise TypeError(
                "expected resident storage or real scalar; upload host arrays explicitly"
            )
    if storage == {bool_} and not any(
        isinstance(v, (int, float, np.integer, np.floating)) for v in operands
    ):
        return bool_
    if storage == {complex64} or storage == {complex64, float32}:
        return complex64
    if (
        _promote.get()
        and storage <= {int64, int32, float32}
        and (
            float32 in storage
            or any(isinstance(v, (float, np.floating)) for v in operands)
        )
    ):
        return float32
    if int64 in storage and storage <= {int32, int64}:
        if any(
            isinstance(x, (float, np.floating))
            or (
                isinstance(x, (int, np.integer))
                and not -(2**63) <= int(x) < 2**63
            )
            for x in operands
        ):
            raise TypeError("expected weak int64 scalar")
        return int64
    if storage == {int32}:
        for value in operands:
            if isinstance(value, (float, np.floating)) or (
                isinstance(value, (int, np.integer))
                and not -(2**31) <= int(value) < 2**31
            ):
                raise TypeError("expected weak int32 scalar")
        return int32
    if storage - {float32}:
        raise TypeError("unsupported mixed or non-native dtype")
    return float32


def weak_scalar(value) -> float:
    """Match the ABI rounding point, including signed zero and overflow to infinity."""
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(
            "expected a real scalar or Tensor; upload arrays explicitly with tensor()"
        )
    return c_float(float(value)).value

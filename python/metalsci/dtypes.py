"""Resident precision contracts, independent of optional host frameworks."""
from __future__ import annotations

from dataclasses import dataclass
from ctypes import c_float

import numpy as np

__all__ = ['Precision', 'result_type', 'require_storage', 'float32', 'int32', 'complex64',
           'sparse_index', 'spectral', 'sparse_product']
int32: np.dtype[np.int32] = np.dtype('int32')
complex64 = np.dtype('complex64')
float32: np.dtype[np.float32] = np.dtype('float32')


@dataclass(frozen=True, slots=True)
class Precision:
    """Storage, arithmetic and accumulation policy for a resident execution path."""
    storage: str = float32.name
    compute: str = float32.name
    accumulation: str = 'none'


# Domain-specific contracts, not implicit Tensor promotions.
sparse_index = Precision('int32', 'int32')
spectral = Precision('float32-pair', 'complex64', 'complex64')
sparse_product = Precision('float32', 'float32', 'fma-f32')


def require_storage(dtype) -> np.dtype:
    """Validate a resident storage request without falling back or silently narrowing."""
    if dtype is None or np.dtype(dtype) != float32:
        raise TypeError('resident storage requires native float32')
    return float32


def result_type(*operands) -> np.dtype:
    """Infer homogeneous storage with compatible weak scalars; never promote implicitly."""
    if not operands:
        raise TypeError('expected at least one operand')
    storage = set()
    for value in operands:
        if isinstance(value, (int, float, np.integer, np.floating)):
            continue
        if isinstance(value, (str, np.dtype, type)):
            storage.add(np.dtype(value))
        elif getattr(value, 'device', None) == 'gpu' and not isinstance(value, np.ndarray):
            storage.add(value.dtype)
        else:
            raise TypeError('expected resident storage or real scalar; upload host arrays explicitly')
    if storage == {int32}:
        for value in operands:
            if isinstance(value, (float, np.floating)) or (isinstance(value, (int, np.integer))
                                                        and not -2**31 <= int(value) < 2**31):
                raise TypeError('expected weak int32 scalar')
        return int32
    if storage - {float32}:
        raise TypeError('unsupported mixed or non-native dtype')
    return float32


def weak_scalar(value) -> float:
    """Match the ABI rounding point, including signed zero and overflow to infinity."""
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError('expected a real scalar or Tensor; upload arrays explicitly with tensor()')
    return c_float(float(value)).value

"""Resident CSR products and SPD conjugate gradients. No SciPy dependency."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np

from ._capi.science import Sparse
from ._core.tensor import Tensor, prepare_output
from ._validation import dimensions, real_array
from .dtypes import int32, sparse_product
from .errors import ShapeError

__all__ = ("CSR", "coo", "cg", "CGResult")


def _indices(x):
    a = np.asarray(x)
    if a.ndim != 1 or (
        a.size
        and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= 2**31)
    ):
        raise ShapeError("expected nonnegative int32-compatible indices")
    return np.ascontiguousarray(a, dtype=int32)


def _shape(shape):
    dims = dimensions(shape)
    if len(dims) != 2 or max(dims) >= 2**31:
        raise ShapeError("expected int32-compatible matrix dimensions")
    return dims


class CSR:
    """Upload CSR arrays once. Duplicate and unsorted columns retain storage order."""

    index_dtype = int32
    precision = sparse_product

    def __init__(self, data, indices, indptr, shape):
        self._shape = _shape(shape)
        ptr, col = _indices(indptr), _indices(indices)
        values = np.ascontiguousarray(real_array(data), dtype=np.float32)
        if (
            ptr.size != self.shape[0] + 1
            or values.shape != col.shape
            or col.size >= 2**31
        ):
            raise ShapeError("inconsistent CSR arrays")
        self.nnz = col.size
        self._matrix = Sparse(self.shape, ptr, col, values)

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    def ilu0(self) -> Tensor:
        """Incomplete LU values in original CSR order, strict lower L and upper U, implicit unit L diagonal."""
        if self.shape[0] != self.shape[1] or not self.nnz:
            raise ShapeError("expected nonempty square CSR")
        result = Tensor((self.nnz,))
        self._matrix.ilu0(result._buffer())
        return result

    def matmul(
        self, x: Tensor, *, out: Tensor | None = None, schedule: str = "stored"
    ) -> Tensor:
        """Multiply by a dense vector or column-stacked matrix on the GPU."""
        if (
            not isinstance(x, Tensor)
            or x.ndim not in (1, 2)
            or x.shape[0] != self.shape[1]
        ):
            raise ShapeError("expected dense [cols] or [cols, rhs]")
        source = x._buffer()
        result, target = prepare_output(
            (self.shape[0], *x.shape[1:]), out, source
        )
        mode = ("stored", "length", "auto").index(schedule)
        self._matrix.multiply(source, target, mode)
        return result

    __matmul__ = matmul


def coo(data, rows, cols, shape) -> CSR:
    """Stable host COO-to-CSR conversion followed by one upload. No duplicate merging."""
    m, n = _shape(shape)
    row, col, values = _indices(rows), _indices(cols), real_array(data)
    if row.shape != col.shape or values.shape != row.shape or np.any(row >= m):
        raise ShapeError("inconsistent COO arrays")
    order = np.argsort(row, kind="stable")
    ptr = np.r_[0, np.bincount(row, minlength=m).cumsum()]
    return CSR(values[order], col[order], ptr, (m, n))


@dataclass(frozen=True)
class CGResult:
    """Recursive residual in original units; not an independent accuracy certificate."""

    solution: Tensor
    converged: bool
    iterations: int
    residual_norm: float
    status: str


def cg(
    a: CSR,
    b: Tensor,
    *,
    rtol: float = 1e-5,
    maxiter: int = 1000,
    jacobi: bool = True,
    return_info: bool = False,
) -> Tensor | CGResult:
    """Zero-start float32 CG for SPD matrices. Stop on recursive relative residual or raise."""
    if not isinstance(b, Tensor) or b.ndim != 1 or a.shape != (b.size, b.size):
        raise ShapeError("expected a square matrix and matching vector")
    steps = index(maxiter)
    if not 1 <= steps <= 65536 or not 0 < rtol < 1:
        raise ValueError("expected 1..65536 iterations and 0 < rtol < 1")
    result = Tensor(b.shape)
    if return_info:
        count, residual = a._matrix.metrics(
            b._buffer(), result._buffer(), steps, rtol, bool(jacobi)
        )
        return CGResult(
            result,
            count >= 0,
            count if count >= 0 else steps,
            residual,
            "converged" if count >= 0 else "maxiter",
        )
    a._matrix.solve(b._buffer(), result._buffer(), steps, rtol, bool(jacobi))
    return result

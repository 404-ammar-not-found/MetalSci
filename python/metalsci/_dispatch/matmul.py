"""Matrix capabilities and execution plans. No native probing at import time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType

from .. import _capi
from .._capi import tensor as native
from .._core.specs import MATMUL, matrix_instruction
from .._core.tensor import Tensor, prepare_output
from .._core.views import StridedView
from .._validation import dimensions, matrix_product
from ..errors import BackendError, ExecutionError, ShapeError


@dataclass(frozen=True)
class _Implementation:
    host: Callable
    resident: Callable | None = None


# Preserve the public host device order. 'auto' is policy, not a GPU kernel.
_IMPLEMENTATIONS = MappingProxyType(
    {
        "mps": _Implementation(_capi.matmul_mps, _capi.matmul_resident_mps),
        "metal": _Implementation(_capi.matmul, _capi.matmul_resident),
        "cpu": _Implementation(_capi.matmul_cpu),
        "auto": _Implementation(_capi.matmul_auto),
    }
)
HOST_MATMUL = MappingProxyType(
    {k: v.host for k, v in _IMPLEMENTATIONS.items()}
)
RESIDENT_MATMUL = tuple(
    k for k, v in _IMPLEMENTATIONS.items() if v.resident is not None
)


def _matrix(x: Tensor | StridedView):
    if isinstance(x, Tensor):
        return x._buffer(), False
    rows, cols = x.shape
    buf = x._owner._buffer()
    if x._offset or buf.nelem != rows * cols:
        raise ShapeError(
            "MPS requires full storage; use contiguous() for slices"
        )
    for trans, strides in ((False, (cols, 1)), (True, (1, rows))):
        if all(
            n == 1 or s == t
            for n, s, t in zip(x.shape, x.strides, strides, strict=True)
        ):
            return buf, trans
    raise ShapeError(
        "MPS requires dense or transposed storage; use contiguous()"
    )


@dataclass(frozen=True, slots=True)
class MatmulPlan:
    """Fixed (M, K, N) resident float32 product. Holds no input or output buffers.

    Selection happens once. Every execution checks the live operands before
    calling the blocking kernel. No command buffers are fused or cached here.
    """

    shape: tuple[int, int, int]
    device: str = "auto"
    backend: str = field(init=False)
    _kernel: Callable = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        dims = tuple(self.shape)
        if len(dims) != 3:
            raise ShapeError("matmul_plan expects (M, K, N)")
        # Bound each allocation, not M*K*N (the work count is not a buffer).
        m, k = dimensions(dims[:2])
        _, n = dimensions(dims[1:])
        dimensions((m, n))
        dims = (m, k, n)
        backend = "mps" if self.device in ("auto", "gpu") else self.device
        if backend not in RESIDENT_MATMUL:
            raise BackendError(
                f"resident matmul requires {RESIDENT_MATMUL}, got {self.device!r}"
            )
        object.__setattr__(self, "shape", dims)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "_kernel", _IMPLEMENTATIONS[backend].resident)

    def execute(
        self,
        a: Tensor | StridedView,
        b: Tensor | StridedView,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """Compute a @ b without host copies. Reuse out or allocate a fresh result."""
        m, k, n = self.shape
        if not isinstance(a, (Tensor, StridedView)) or not isinstance(
            b, (Tensor, StridedView)
        ):
            raise TypeError("resident matmul requires two Tensor inputs")
        if a.shape != (m, k) or b.shape != (k, n):
            raise ShapeError(
                f"expected {(m, k)} @ {(k, n)}, got {a.shape} @ {b.shape}"
            )
        if isinstance(a, StridedView) or isinstance(b, StridedView):
            if self.backend != "mps":
                raise BackendError("matrix views require MPS")
            left, ta = _matrix(a)
            right, tb = _matrix(b)
            out, target = prepare_output((m, n), out, left, right)
            native.single(
                MATMUL.opcode,
                left,
                right,
                target,
                **matrix_instruction(self.shape, ta, tb),
            )
            return out
        left, right = a._buffer(), b._buffer()
        out, target = prepare_output((m, n), out, left, right)
        try:
            self._kernel(left, right, target, m, k, n)
        except RuntimeError as exc:
            raise ExecutionError(
                f"{self.backend} matmul {self.shape} failed: {exc}"
            ) from exc
        return out


def matmul_plan(
    shape: tuple[int, int, int], *, device: str = "auto"
) -> MatmulPlan:
    """Resolve a blocking GPU product once; shape is (M, K, N), not a batch."""
    return MatmulPlan(shape, device)


def plan_for(
    a: Tensor | StridedView, b: Tensor | StridedView, device: str
) -> MatmulPlan:
    if not isinstance(a, (Tensor, StridedView)) or not isinstance(
        b, (Tensor, StridedView)
    ):
        raise TypeError(
            "mixed residency: upload both inputs with tensor() or download with numpy()"
        )
    plan = MatmulPlan(matrix_product(a.shape, b.shape), device)
    for x in (a, b):
        if isinstance(x, StridedView):
            if plan.backend != "mps":
                raise BackendError("matrix views require MPS")
            _matrix(x)
    return plan

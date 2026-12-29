"""Reusable, explicitly scheduled chains of equal-shaped float32 operations."""

from __future__ import annotations

import math
from threading import Lock

from .._capi import tensor as native
from .._core.tensor import Tensor, prepare_output
from .._validation import Scalar, Shape, dimensions, scalar
from ..errors import ClosedTensorError, ShapeError

from .._core.specs import pointwise


class PointwisePlan:
    """Apply steps in order to a running value, with one blocking GPU submission.

    Use a name for unary steps and (name, right_operand) for binary steps.
    Tensor operands are read on each replay. Calls on one plan are serialized.
    """

    def __init__(
        self, shape: Shape, *steps: str | tuple[str, Tensor | Scalar]
    ):
        self._shape = dimensions(shape)
        if math.prod(self._shape) >= 2**32:
            raise ShapeError(
                "scheduled operations require uint32 element counts"
            )
        if not 1 <= len(steps) <= 1024:
            raise ValueError("expected 1..1024 steps")
        self._lock = Lock()
        self._commands = (native.Step * len(steps))()
        self._inputs: dict[int, Tensor] = {}
        for i, step in enumerate(steps):
            binary = isinstance(step, tuple)
            name = step[0] if binary and len(step) == 2 else step
            if not isinstance(name, str):
                raise ValueError(f"invalid pointwise step {step!r}")
            self._commands[i].op = pointwise(name, binary).opcode
            if isinstance(step, tuple):
                rhs = step[1]
                if isinstance(rhs, Tensor):
                    if rhs.shape != self._shape:
                        raise ShapeError(
                            "scheduled operands must match plan shape"
                        )
                    rhs._buffer()
                    self._inputs[i] = rhs
                else:
                    self._commands[i].scalar = scalar(rhs)
        self._scratch = Tensor(self._shape) if len(steps) > 1 else None
        self._closed = False

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def scratch_bytes(self) -> int:
        return 0 if self._scratch is None else 4 * self._scratch.size

    def execute(self, x: Tensor, *, out: Tensor | None = None) -> Tensor:
        """Replay with current operands, reusing output and at most one scratch buffer."""
        with self._lock:
            if self._closed:
                raise ClosedTensorError("plan is closed")
            if not isinstance(x, Tensor) or x.shape != self._shape:
                raise ShapeError(f"expected a Tensor of shape {self._shape}")
            source = x._buffer()
            # Keep strong storage references through the ctypes call, even if closed concurrently.
            operands = {i: t._buffer() for i, t in self._inputs.items()}
            out, target = prepare_output(
                self._shape, out, source, *operands.values()
            )
            scratch = (
                self._scratch._buffer()
                if self._scratch is not None
                else target
            )
            current = source
            for i, command in enumerate(self._commands):
                dest = target if (len(self._commands) - i) % 2 else scratch
                command.a = current.handle
                command.out = dest.handle
                if i in operands:
                    command.b = operands[i].handle
                current = dest
            native.batch(self._commands)
            return out

    def close(self) -> None:
        """Release scratch storage and operand references without closing caller tensors."""
        with self._lock:
            self._closed = True
            self._inputs.clear()
            self._scratch = None

    def __enter__(self) -> PointwisePlan:
        if self._closed:
            raise ClosedTensorError("plan is closed")
        return self

    def __exit__(self, *exc) -> None:
        self.close()

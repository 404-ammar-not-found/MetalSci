"""Catchable framework errors; individual APIs also expose standard Python exceptions."""

__all__ = (
    "MetalSciError",
    "ShapeError",
    "BackendError",
    "ClosedTensorError",
    "ExecutionError",
)


class MetalSciError(Exception):
    """Base for errors raised by the tensor and planning APIs."""


class ShapeError(MetalSciError, ValueError):
    """Dimensions are invalid or incompatible with an operator contract."""


class BackendError(MetalSciError, ValueError):
    """The requested execution backend cannot satisfy the operation."""


class ExecutionError(MetalSciError, RuntimeError):
    """The selected native implementation failed; no other backend was tried."""


class ClosedTensorError(MetalSciError, RuntimeError):
    """An operation needs storage that has already been released."""

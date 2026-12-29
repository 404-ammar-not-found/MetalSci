"""Curve fitting, general least squares and scalar objective minimisation."""

from ._curve import curve_fit
from ._descent import conjugate_gradient, gradient_descent, lbfgs_metal
from ._general import (
    batched_least_squares,
    differential_evolution,
    lbfgs,
    least_squares,
)
from ._peaks import PeakFitResult, fit_peaks
from ._result import FitResult

__all__ = (
    "conjugate_gradient",
    "gradient_descent",
    "lbfgs_metal",
    "curve_fit",
    "FitResult",
    "fit_peaks",
    "PeakFitResult",
    "least_squares",
    "batched_least_squares",
    "lbfgs",
    "differential_evolution",
)

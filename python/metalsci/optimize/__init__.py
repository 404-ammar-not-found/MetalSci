"""Batched nonlinear least squares for shared sample grids."""

from ._curve import curve_fit
from ._peaks import PeakFitResult, fit_peaks
from ._result import FitResult

__all__ = ["curve_fit", "FitResult", "fit_peaks", "PeakFitResult"]

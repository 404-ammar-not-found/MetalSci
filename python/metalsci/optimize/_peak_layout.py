"""Parameter layout shared by the host and resident multi-peak solvers."""

from dataclasses import dataclass
import operator

from ._policy import _fit_iterations

# The order matches MultiPeak model numbers in multi_peak.metal.
_MODELS = ("gaussian", "lorentzian", "voigt")


@dataclass(frozen=True)
class PeakLayout:
    model_id: int
    peaks: int
    fields: int
    background: int
    limit: int

    @property
    def parameters(self):
        return self.fields * self.peaks + self.background

    def shapes(self, params):
        # Each solver row starts with amplitudes and background coefficients.
        return params[:, self.peaks + self.background :].reshape(
            params.shape[0], self.peaks, self.fields - 1
        )

    def area_factor(self, radius):
        return radius if self.fields == 4 else 1

    def width_axes(self, axes):
        return axes + ((self.peaks, 2) if self.fields == 4 else (self.peaks,))

    def dimensions(self, x, y):
        n = self.parameters
        if (
            x.ndim != 1
            or x.size < n
            or not y.ndim
            or y.shape[-1] != x.size
            or not y.size
        ):
            raise ValueError(
                f"expected x[samples], y[..., samples], samples >= {n}"
            )
        m, batch = x.size, y.size // x.size
        if batch * max(m, 32) > 2**31 - 1:
            raise ValueError("oversized batch")
        return m, batch


def peak_layout(model, background, max_iter, n_peaks, initial, convert):
    if model not in _MODELS or background not in ("constant", "linear"):
        raise ValueError("unknown model or background")
    limit = _fit_iterations(max_iter)
    fields = 4 if model == "voigt" else 3
    bg = 2 if background == "linear" else 1
    if initial is not None:
        initial = convert(initial)
        if initial.ndim < 2 or initial.shape[-1] != fields:
            raise ValueError(f"initial must end in [peaks, {fields}]")
        if n_peaks is None:
            n_peaks = initial.shape[-2]
        if n_peaks != initial.shape[-2]:
            raise ValueError("initial and n_peaks disagree")
    if n_peaks is None or not 1 <= (k := operator.index(n_peaks)) <= 3:
        raise ValueError("specify 1 to 3 peaks")
    return PeakLayout(_MODELS.index(model), k, fields, bg, limit), initial

# Validation on observed measurements

Run `uv pip install --python .venv scipy tifffile` and then
`.venv/bin/python examples/scientific/validate_measurements.py` from a built checkout.
The script fetches original files with curl, verifies SHA-256 before parsing and
caches them in `~/.cache/metalsci`. No third-party data are redistributed.

## Spectroscopy and adsorption

[NIST Eckerle4](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Eckerle4.dat)
measures optical transmittance at 35 wavelengths. [NIST Misra1a](https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat)
contains 14 pressure/adsorption observations. Both are observed, not generated.
The exact NIST equations via CPU custom models match the certified parameters
within 2e-6 relative tolerance. The built-in GPU models have an additional free
baseline, so their reference is a separate float64 SciPy fit of that same model,
**not** the NIST certificate. Both Metal fits passed 1e-4 relative and absolute
tolerances and both hybrid fits passed 1e-7. On the M4 Pro the fitted optical
center was 451.5430 (Metal) vs 451.543071 (hybrid); adsorption time/pressure
scale was 1914.6497 vs 1914.64584.

## Fluorescence microscopy: a failure case worth keeping

For [ImageJ FluorescentCells](https://imagej.net/images/FluorescentCells.zip),
we used every full 17×17 patch around a plane-zero local maximum above the 95th
percentile after 1.5-pixel smoothing (19×19 maximum filter). No fit-based
preselection. See [fit reliability](../optimize/FIT_RELIABILITY.md) for the updated result
(113 Metal successes with stable gain and moment seeds). In the original run,
of 152 patches, **42** converged on Metal and **113** with SciPy.
Metal reported 52 iteration limits, 14 rank losses and 44 stalls. On the 39
joint successes, absolute center-coordinate differences were 0.000017 pixels
median, 0.000067 p90 and 0.000397 maximum. This measures solver agreement, not
localization accuracy: there are no labeled centers and cell structures are not
isolated Gaussian emitters. Do not extrapolate synthetic convergence rates to
these images. Inspect failed patches and model suitability before using centers.

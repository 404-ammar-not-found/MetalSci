"""Download checksum-pinned observed data and compare MetalSci with NIST and SciPy."""

import hashlib
import io
from pathlib import Path
import subprocess
import zipfile

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
import tifffile

from metalsci.optimize import curve_fit

NIST = "https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/"
DATA = {
    "Eckerle4": (
        NIST + "Eckerle4.dat",
        "8ec2133b29a0a7cecbfccd51f7c61ee432f73c460bf5ce7106d672642e57a61e",
    ),
    "Misra1a": (
        NIST + "Misra1a.dat",
        "9d3194d537d9a6bbf92eb819504070923a1885d0191f40b6b3aaeedd130b98e2",
    ),
    "cells": (
        "https://imagej.net/images/FluorescentCells.zip",
        "38507fab9787016fad6204239fb0e56437e7513f57d362cec644cd363faadda7",
    ),
}


def fetch(name):
    url, sha = DATA[name]
    path = Path.home() / ".cache" / "metalsci" / sha
    if path.exists():
        data = path.read_bytes()
    else:
        data = subprocess.check_output(
            ["curl", "-fsSL", "--max-time", "45", url]
        )
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Checksum mismatch: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return io.BytesIO(data)


def traces():
    for name, model, formula, start, certified in [
        (
            "Eckerle4",
            "gaussian",
            lambda x, a, s, c: a / s * np.exp(-0.5 * ((x - c) / s) ** 2),
            [1.5, 5, 450],
            [1.5543827178, 4.0888321754, 451.54121844],
        ),
        (
            "Misra1a",
            "exponential",
            lambda x, a, k: -a * np.expm1(-k * x),
            [250, 0.0005],
            [238.94212918, 0.00055015643181],
        ),
    ]:
        y, x = np.loadtxt(fetch(name), skiprows=60).T
        exact_model = curve_fit(formula, x, y, start)
        assert exact_model.converged
        np.testing.assert_allclose(exact_model.params, certified, rtol=2e-6)
        # Built-ins have an independent baseline: compare like with like.
        ref = curve_fit(model, x, y, backend="scipy")
        assert ref.converged
        for backend, tol in [("metal", 1e-4), ("hybrid", 1e-7)]:
            r = curve_fit(model, x, y, backend=backend)
            assert r.converged and r.backend == backend
            np.testing.assert_allclose(
                r.params, ref.params, rtol=tol, atol=tol
            )
            print(name, backend, "RSS", float(r.rss), "parameters", r.params)


def microscopy():
    with zipfile.ZipFile(fetch("cells")) as z:
        im = tifffile.imread(io.BytesIO(z.read("FluorescentCells.tif")))[0]
    smooth = gaussian_filter(im.astype(float), 1.5)
    peaks = (smooth == maximum_filter(smooth, 19)) & (
        smooth > np.percentile(smooth, 95)
    )
    patches = np.stack(
        [
            im[i - 8 : i + 9, j - 8 : j + 9]
            for i, j in np.argwhere(peaks)
            if min(i, j) >= 8 and max(i, j) < 504
        ]
    )
    axis = np.arange(-8, 9)
    gpu, ref = [
        curve_fit("gaussian2d", (axis, axis), patches, backend=b)
        for b in ("metal", "scipy")
    ]
    both = gpu.converged & ref.converged
    delta = abs(gpu.params[both, 1:3] - ref.params[both, 1:3])
    print(
        "patches",
        len(patches),
        "Metal status counts",
        np.bincount(gpu.status, minlength=5),
        "SciPy converged",
        ref.converged.sum(),
        "both",
        both.sum(),
    )
    assert len(patches) == 152 and both.sum() >= 35
    print(
        "absolute center coordinate difference (pixels), median/p90/max:",
        np.percentile(delta, [50, 90, 100]),
    )
    assert np.percentile(delta, 90) < 0.001


if __name__ == "__main__":
    traces()
    microscopy()

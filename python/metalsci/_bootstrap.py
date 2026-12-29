"""Scalar bootstrap policy shared by host and resident fits."""

import math
import operator


def _bootstrap_options(
    n_resamples, chunk_size, confidence, min_success, method, sigma
):
    n_resamples, chunk_size = (
        operator.index(n_resamples),
        operator.index(chunk_size),
    )
    if n_resamples < 2 or chunk_size < 1:
        raise ValueError("need n_resamples >= 2 and chunk_size >= 1")
    if not 0 < confidence < 1 or not 0 <= min_success <= 1:
        raise ValueError("invalid confidence or min_success")
    if method not in ("parametric", "residual") or (
        method == "residual" and sigma is not None
    ):
        raise ValueError(
            "use parametric (optional sigma) or residual (no sigma)"
        )
    return n_resamples, chunk_size


def _required_successes(n, min_success):
    # Compare the fraction itself: ceil(.14 * 100) would incorrectly require 15.
    min_success = float(min_success)
    required = math.floor(min_success * n)
    if required / n < min_success:
        required += 1
    return max(2, required)

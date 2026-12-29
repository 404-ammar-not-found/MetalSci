"""Which family fits a peak, and how precisely can we locate its center?"""

import numpy as np

from metalsci.stats import bootstrap, compare_models


def main():
    x = np.linspace(-4, 4, 97)
    signal = np.exp(-0.5 * ((x - 0.3) / 0.8) ** 2)
    y = signal + np.random.default_rng(42).normal(0, 0.03, len(x))
    scores = compare_models(["gaussian", "lorentzian"], x, y, sigma=0.03)
    if not np.isfinite(scores.bic).all():
        raise RuntimeError("Check candidate fit statuses before ranking")
    for model, aic, bic in zip(scores.models, scores.aic, scores.bic):
        print(f"{model}: AIC={aic:.2f} BIC={bic:.2f}")
    winner = scores.models[scores.bic.argmin()]
    # Conditional on the selected family; both models have center at index 1.
    for method in ("parametric", "residual"):
        result = bootstrap(
            winner,
            x,
            y,
            method=method,
            seed=123,
            n_resamples=2000,
            sigma=0.03 if method == "parametric" else None,
        )
        print(
            f"{method}: {result.n_converged}/2000 converged, "
            f"center={result.fit.params[1]:.4f}, "
            f"95% CI [{result.lower[1]:.4f}, {result.upper[1]:.4f}]"
        )


if __name__ == "__main__":
    main()

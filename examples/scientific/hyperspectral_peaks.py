"""Recover two spatially varying, overlapping bands; use --plot or --save for maps."""

import argparse

import numpy as np

from metalsci.optimize import fit_peaks


def make_cube(size=48):
    u, v = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]
    x = np.linspace(510, 530, 161)
    centers = np.stack([518.7 + 0.3 * u, 521.3 + 0.25 * v], axis=-1)
    heights = np.stack([1.4 + 0.3 * v, 1.2 + 0.2 * np.sin(np.pi * u)], axis=-1)
    widths = np.array([1.1, 1.25])
    z = (x - centers[..., None]) / widths[:, None]
    cube = (heights[..., None] * np.exp(-0.5 * z * z)).sum(axis=-2)
    cube += (
        0.1
        + 0.004 * (x - 520)
        + np.random.default_rng(42).normal(0, 0.002, cube.shape)
    )
    return x, cube, centers, heights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--save",
        metavar="PATH",
        help="save the truth and fit maps without needing a display",
    )
    args = parser.parse_args()
    x, cube, centers, heights = make_cube()
    fit = fit_peaks(
        x,
        cube,
        2,
        background="linear",
        backend="metal",
        initial=[[1, 518.7, 1], [1, 521.3, 1.2]],
    )
    ok = fit.converged
    print(f"{ok.sum()}/{ok.size} pixels converged on {fit.backend}")
    if not ok.any():
        raise RuntimeError("no valid pixels")
    for name, truth, estimate in [
        ("center (nm)", centers, fit.centers),
        ("amplitude", heights, fit.amplitudes),
    ]:
        print(
            f"{name} RMSE: {np.sqrt(np.mean((estimate[ok] - truth[ok]) ** 2)):.5g}"
        )
    if args.plot or args.save:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, constrained_layout=True)
        for i in range(2):
            truth = centers[..., i]
            for ax, image, label in zip(
                axes[i],
                [truth, np.where(ok, fit.centers[..., i], np.nan)],
                ["truth", "fit"],
            ):
                m = ax.imshow(image, vmin=truth.min(), vmax=truth.max())
                ax.set_title(f"Band {i + 1} {label} (nm)")
                fig.colorbar(m, ax=ax)
        if args.save:
            fig.savefig(args.save, dpi=160)
        if args.plot:
            plt.show()


if __name__ == "__main__":
    main()

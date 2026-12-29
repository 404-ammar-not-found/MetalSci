"""Host-to-host e-means, keeping assignments and training settings comparable."""

import sys
from pathlib import Path

import numpy as np

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def main():
    x = np.random.default_rng(1).normal(size=(4096, 32))
    calls = {
        mode: lambda mode=mode: ms.emeans(
            x, 32, epochs=3, batch_size=512, device=mode
        )
        for mode in ("cpu", "metal", "resident")
    }
    for name, run in calls.items():
        fit = run()
        distance = ((x[:, None] - fit.centers) ** 2).sum(2)
        np.testing.assert_allclose(
            distance.min(1).sum(), fit.inertia, rtol=1e-6
        )
        print(name, "inertia:", fit.inertia, "revivals:", fit.revivals)
    print(measure(calls, 11))


if __name__ == "__main__":
    main()

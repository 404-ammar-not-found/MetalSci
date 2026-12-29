import subprocess
import sys
import tempfile
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.special import voigt_profile, wofz

ROOT = Path(__file__).resolve().parents[2]
KER = ROOT / "kernels/optimize/voigt.metal"


def gpu(d, s, g):
    d, s, g = [
        np.ascontiguousarray(np.broadcast_to(a, np.shape(d)), np.float32)
        for a in (d, s, g)
    ]
    np.concatenate([d.ravel(), s.ravel(), g.ravel()]).tofile(tmp / "in.bin")
    subprocess.run(
        [tmp / "host", KER, tmp / "in.bin", tmp / "out.bin"], check=True
    )
    return (
        np.fromfile(tmp / "out.bin", np.float32)
        .reshape(-1, 4)
        .astype(np.float64)
    )


SP = 1 / np.sqrt(np.pi)


def faddeeva64(z):
    """f64 w, w', g=w+z w'. wofz identities for |z|<8; 40-level CF (+exp(-z^2) near axis) beyond."""
    w = wofz(z)
    dw = -2 * z * w + 2j * SP
    g = w + z * dw
    m = np.abs(z) >= 8
    zz = z[m]
    T2 = 0
    for k in range(40, 1, -1):
        T2 = (k / 2) / (zz - T2)
    T = 0.5 / (zz - T2)
    wc = 1j * SP / (zz - T)
    dwc = -2 * T * wc
    gc = -2 * T * T2 * wc
    E = np.where(zz.imag < 1, np.exp(-(zz**2)), 0)
    wc += E
    dwc += -2 * zz * E
    gc += E * (1 - 2 * zz**2)
    w[m], dw[m], g[m] = wc, dwc, gc
    return w, dw, g


def ref(d, s, g):
    d, s, g = [
        np.broadcast_to(
            np.asarray(a, np.float32).astype(np.float64), np.shape(d)
        )
        for a in (d, s, g)
    ]
    sq = s * np.sqrt(2)
    z = (d + 1j * g) / sq
    _, dw, gg = faddeeva64(z)
    c = SP / sq
    V = voigt_profile(d, s, g)
    return np.stack(
        [V, -dw.real * c / sq, -gg.real * c / s, -dw.imag * c / sq], 1
    )


names = ("V", "dcenter", "dsigma", "dgamma")


def report(tag, d, s, g, grp):
    G = gpu(d, s, g)
    R = ref(d, s, g)
    assert np.all(np.isfinite(G)), (tag, np.argwhere(~np.isfinite(G))[:5])
    out = [tag]
    for j, nm in enumerate(names):
        scale = np.zeros_like(R[:, j])
        for k in np.unique(grp):
            m = grp == k
            scale[m] = np.abs(R[m, j]).max()
        error = (np.abs(G[:, j] - R[:, j]) / scale).max()
        assert error < 1e-4, nm
        out.append(f"{nm} {error:.1e}")
    peak = np.zeros(len(d))
    for k in np.unique(grp):
        peak[grp == k] = R[grp == k, 0].max()
    rel = np.abs(G[:, 0] - R[:, 0]) / np.maximum(np.abs(R[:, 0]), 1e-300)
    for lo in [1e-1, 1e-3, 1e-6, 1e-12, 1e-30]:
        m = R[:, 0] >= lo * peak
        out.append(f"Vrel@>={lo:g}pk {rel[m].max():.1e}")
    print(" | ".join(out))
    return G, R


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        subprocess.run(
            [
                "swiftc",
                "-O",
                ROOT / "benchmarks/validation/voigt_profile.swift",
                "-o",
                tmp / "host",
            ],
            check=True,
        )
        print(
            "# error columns: max|gpu-ref| / max|ref| per (sigma,gamma) profile; Vrel = max relative error of V where V >= frac*peak"
        )
        rng = np.random.default_rng(0)
        ratios = np.concatenate([[0], np.logspace(-6, 4, 41)])
        for sig in [1.0, 1e-4, 3e3]:
            D = []
            S = []
            Gm = []
            K = []
            for k, r in enumerate(ratios):
                width = sig * (1 + r)
                d = (
                    np.concatenate(
                        [
                            np.linspace(-60, 60, 4001),
                            np.logspace(-3, 4, 200),
                            -np.logspace(-3, 4, 200),
                        ]
                    )
                    * width
                )
                D.append(d)
                S.append(np.full_like(d, sig))
                Gm.append(np.full_like(d, r * sig))
                K.append(np.full(d.size, k))
            D, S, Gm, K = map(np.concatenate, (D, S, Gm, K))
            report(f"grid sigma={sig:g}", D, S, Gm, K)
        n = 200000
        s = 10 ** rng.uniform(-3, 2, n)
        g = s * 10 ** rng.uniform(-6, 4, n)
        d = rng.normal(0, 1, n) * (s + g) * 5
        G, R = report("random", d, s, g, np.zeros(n, int))
        mp.mp.dps = 30

        def mpv(di, si, gi):
            di, si, gi = [mp.mpf(float(np.float32(t))) for t in (di, si, gi)]

            def f(dd, ss, gg):
                return mp.re(
                    mp.exp(-(((dd + 1j * gg) / (ss * mp.sqrt(2))) ** 2))
                    * mp.erfc(-1j * (dd + 1j * gg) / (ss * mp.sqrt(2)))
                ) / (ss * mp.sqrt(2 * mp.pi))

            return [
                float(f(di, si, gi)),
                -float(mp.diff(lambda t: f(t, si, gi), di)),
                float(mp.diff(lambda t: f(di, t, gi), si)),
                float(mp.diff(lambda t: f(di, si, t), gi)),
            ]

        idx = rng.choice(n, 300, replace=False)
        M = np.array([mpv(d[i], s[i], g[i]) for i in idx])
        print(
            "mpmath(300 pts) rel err of f64 ref :",
            [f"{x:.1e}" for x in (np.abs(R[idx] - M) / np.abs(M)).max(0)],
        )
        sc = np.abs(R).max(0)
        print(
            "mpmath(300 pts) gpu err / max|ref| :",
            [f"{x:.1e}" for x in (np.abs(G[idx] - M) / sc).max(0)],
        )
        # branch continuity: Lorentz-limit switch at sigma = 1e-4 gamma, and |z| = 5
        gam = np.float32(1.0)
        sb = np.float32(1e-4)
        sl = np.array(
            [
                np.nextafter(sb, np.float32(0)),
                sb,
                np.nextafter(sb, np.float32(1)),
            ],
            np.float32,
        )
        dd = np.array([0, 0.5, 3, 1e3], np.float32)
        Gb = gpu(np.repeat(dd, 3), np.tile(sl, 4), np.full(12, gam))
        Rb = ref(np.repeat(dd, 3), np.tile(sl, 4), np.full(12, gam))
        print(
            "Lorentz-switch rel err (V,dc,ds,dg):",
            [
                f"{x:.1e}"
                for x in (np.abs(Gb - Rb) / np.maximum(np.abs(Rb), 1e-30)).max(
                    0
                )
            ],
        )
        th = np.linspace(0, np.pi / 2, 200)
        dz = 5 * np.cos(th) * np.sqrt(2)
        gz = 5 * np.sin(th) * np.sqrt(2)
        for eps in [0.999, 1.001]:
            Gc = gpu(dz * eps, np.ones_like(dz), gz * eps)
            Rc = ref(dz * eps, np.ones_like(dz), gz * eps)
            print(
                f"|z|=5*{eps} rel err:",
                [f"{x:.1e}" for x in (np.abs(Gc - Rc) / np.abs(Rc)).max(0)],
            )
        dsm = np.array([0.3, 0.3, 0.3, 0.3, 0, 1, 0.3, 1e3, 0.3])
        ssm = np.array([1, -1, 1, 0, 0, 0, 1e-30, 1e-6, 1])
        gsm = np.array([0.5, 0.5, -0.5, 0.5, 0, 0, 0.5, 0, 0])
        print("edge gpu\n", gpu(dsm, ssm, gsm))
        print("scipy V", voigt_profile(dsm, ssm, gsm))
        if "--throughput" in sys.argv:
            rng = np.random.default_rng(1)
            n = 1 << 24
            s = 10 ** rng.uniform(-3, 2, n)
            g = s * 10 ** rng.uniform(-6, 4, n)
            d = rng.normal(0, 1, n) * (s + g) * 5
            np.concatenate([d, s, g]).astype(np.float32).tofile(tmp / "in.bin")
            for _ in range(3):
                subprocess.run(
                    [tmp / "host", KER, tmp / "in.bin", tmp / "out.bin"],
                    check=True,
                )

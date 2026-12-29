#!/usr/bin/env python3
"""Build and test a precompiled macOS arm64 wheel that bundles libmetalsci.dylib.

Run with any Python 3.10+ on an Apple Silicon Mac (no repo venv needed):

    python3 tools/packaging/build_wheel.py                     # NumPy-only wheel, tested
    python3 tools/packaging/build_wheel.py --jax-ffi           # + XLA FFI handlers, + JAX test
    python3 tools/packaging/build_wheel.py --out-dir /tmp/whl --macos-target 14.0

The checkout is never written to. Everything is created under a work directory
outside it (default: a fresh temp dir):

    <work>/src      snapshot of the working tree (git tracked + untracked, not ignored)
    <work>/cmake    fresh CMake/Ninja build directory (target: metalsci only)
    <work>/stage    `uv build --wheel` output (pure py3-none-any wheel)
    <work>/unpack   `wheel unpack` tree, dylib added, WHEEL retagged
    <work>/test-*   clean venvs + cwd used to test the installed wheel
    <out-dir>       final metalsci-<ver>-py3-none-macosx_<M>_0_arm64.whl

See docs/features/engineering/WHEELS.md.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WHEEL_TOOL = ("uvx", "--from", "wheel>=0.43,<1", "wheel")
# Only system libraries may be linked; anything else would need delocating.
SYSTEM_PREFIXES = ("/System/Library/", "/usr/lib/")
FFI_SYMBOLS = ("metal_ffi_matmul_handler",)


def log(msg: str) -> None:
    print(f"[build_wheel] {msg}", flush=True)


def run(cmd, *, cwd=None, env=None, capture=False) -> str:
    shown = ["<inline script>" if "\n" in str(c) else str(c) for c in cmd]
    log("$ " + " ".join(shown) + (f"    (cwd={cwd})" if cwd else ""))
    res = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return res.stdout if capture else ""


def clean_env() -> dict:
    """Environment without anything that could point Python at the checkout."""
    env = dict(os.environ)
    for k in (
        "METALSCI_DYLIB",
        "METALMM_DYLIB",
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "PYTHONHOME",
        "UV_PROJECT_ENVIRONMENT",
        "METALSCI_NANOBIND",
    ):
        env.pop(k, None)
    return env


def snapshot(dst: Path) -> None:
    out = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
    ).stdout
    n = 0
    for rel in filter(None, out.decode().split("\0")):
        src = REPO / rel
        if not src.is_file():  # deleted in the working tree
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / rel)
        n += 1
    log(f"snapshot: {n} files -> {dst}")


def jax_ffi_include(explicit: str | None) -> str:
    if explicit:
        return explicit
    # Build against API 0.1. Newer headers produce handlers rejected by the
    # JAX runtime on Python 3.10, even for the same platform wheel.
    out = run(
        [
            "uv",
            "run",
            "--isolated",
            "--no-project",
            "--python",
            "3.12",
            "--with",
            "jax==0.6.2",
            "--with",
            "jaxlib==0.6.2",
            "python",
            "-c",
            "import jax.ffi; print(jax.ffi.include_dir())",
        ],
        cwd=tempfile.gettempdir(),
        env=clean_env(),
        capture=True,
    )
    return out.strip().splitlines()[-1]


def build_native(
    src: Path, bdir: Path, target: str, ffi_inc: str | None, binding: str
) -> Path:
    # -Werror=unguarded-availability(-new) makes the deployment target honest: any
    # API newer than `target` used without @available fails the build.
    guard = "-Werror=unguarded-availability -Werror=unguarded-availability-new"
    cmd = [
        "cmake",
        "-S",
        src,
        "-B",
        bdir,
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_OSX_ARCHITECTURES=arm64",
        f"-DCMAKE_OSX_DEPLOYMENT_TARGET={target}",
        f"-DCMAKE_CXX_FLAGS={guard}",
        f"-DCMAKE_OBJCXX_FLAGS={guard}",
        f"-DJAX_FFI_INCLUDE_DIR={ffi_inc or ''}",
    ]
    env = clean_env()
    env.pop("MACOSX_DEPLOYMENT_TARGET", None)
    if binding:
        nb_dir = run(
            [sys.executable, "-m", "nanobind", "--cmake_dir"], capture=True
        ).strip()
        cmd.extend(
            [
                "-DMETALSCI_NANOBIND=ON",
                f"-Dnanobind_DIR={nb_dir}",
                f"-DPython_EXECUTABLE={sys.executable}",
                "-DMETALSCI_ABI3=" + ("ON" if binding == "abi3" else "OFF"),
            ]
        )
    run(cmd, env=env)
    run(
        [
            "cmake",
            "--build",
            bdir,
            "--target",
            "_metalsci_core" if binding else "metalsci",
        ],
        env=env,
    )
    lib = bdir / "libmetalsci.dylib"
    if not lib.is_file():
        sys.exit(f"build did not produce {lib}")
    return lib


def inspect_dylib(lib: Path, want_ffi: bool) -> tuple[int, int]:
    archs = run(["lipo", "-archs", lib], capture=True).split()
    if archs != ["arm64"]:
        sys.exit(f"expected thin arm64 dylib, got {archs}")
    loads = run(["otool", "-l", lib], capture=True)
    # LC_BUILD_VERSION ... minos 14.0 (the real floor, as the loader sees it)
    m = re.search(r"cmd LC_BUILD_VERSION.*?minos (\d+)\.(\d+)", loads, re.S)
    if not m:
        m = re.search(
            r"cmd LC_VERSION_MIN_MACOSX.*?version (\d+)\.(\d+)", loads, re.S
        )
    if not m:
        sys.exit("could not read the minimum macOS version from otool -l")
    minos = (int(m.group(1)), int(m.group(2)))
    deps = run(["otool", "-L", lib], capture=True).splitlines()[1:]
    for line in deps:
        path = line.strip().split(" (")[0]
        if path.startswith("@rpath/libmetalsci") or path.endswith(
            "libmetalsci.dylib"
        ):
            continue
        if not path.startswith(SYSTEM_PREFIXES):
            sys.exit(f"non-system dependency would need bundling: {path}")
    syms = run(["nm", "-gU", lib], capture=True)
    has_ffi = all(f"_{s}" in syms for s in FFI_SYMBOLS)
    if has_ffi != want_ffi:
        sys.exit(f"FFI symbols present={has_ffi}, requested={want_ffi}")
    log(
        f"dylib: arch=arm64 minos={minos[0]}.{minos[1]} ffi={has_ffi} deps={len(deps)} (all system)"
    )
    return minos


def platform_tag(minos: tuple[int, int]) -> str:
    major, minor = minos
    if major >= 11:
        # pip/packaging only generate macosx_<major>_0 tags for macOS 11+, so a
        # non-zero minor must round UP to the next major to stay truthful.
        if minor:
            major += 1
        return f"macosx_{major}_0_arm64"
    return f"macosx_{major}_{minor}_arm64"


def build_pure_wheel(src: Path, stage: Path) -> Path:
    # Built from the snapshot, so setuptools' build/ and *.egg-info land there.
    run(
        [
            "uv",
            "build",
            "--wheel",
            "-Cmetalsci-payload=1",
            "--out-dir",
            stage,
            src,
        ],
        cwd=src,
        env=clean_env(),
    )
    wheels = list(stage.glob("metalsci-*-py3-none-any.whl"))
    if len(wheels) != 1:
        sys.exit(f"expected one pure wheel in {stage}, found {wheels}")
    return wheels[0]


def retag(
    pure: Path, lib: Path, tag: str, unpack: Path, out_dir: Path
) -> Path:
    run([*WHEEL_TOOL, "unpack", "--dest", unpack, pure])
    (root,) = [p for p in unpack.iterdir() if p.is_dir()]
    shutil.copy2(lib, root / "metalsci" / "libmetalsci.dylib")
    if tag.startswith("cp"):
        (extension,) = lib.parent.glob("_metalsci_core*.so")
        if ("-abi3-" in tag) != extension.name.endswith(".abi3.so"):
            sys.exit("unexpected extension suffix")
        shutil.copy2(extension, root / "metalsci" / extension.name)
    (distinfo,) = root.glob("*.dist-info")
    wheel_file = distinfo / "WHEEL"
    lines = [
        line
        for line in wheel_file.read_text().splitlines()
        if line.strip() and not line.startswith(("Tag:", "Root-Is-Purelib:"))
    ]
    lines.insert(2, "Root-Is-Purelib: false")
    lines.append(f"Tag: {tag}")
    wheel_file.write_text("\n".join(lines) + "\n")
    # `wheel pack` regenerates RECORD (sha256 + size for every file) and names the
    # file from the WHEEL tags.
    out_dir.mkdir(parents=True, exist_ok=True)
    before = set(out_dir.glob("*.whl"))
    run([*WHEEL_TOOL, "pack", "--dest-dir", out_dir, root])
    new = [
        p
        for p in out_dir.glob("*.whl")
        if p not in before or p.name.endswith(tag + ".whl")
    ]
    whl = [p for p in new if p.name.endswith(f"-{tag}.whl")]
    if len(whl) != 1:
        sys.exit(f"wheel pack produced {new}")
    return whl[0]


def verify_wheel(whl: Path, tag: str, lib: Path) -> None:
    with zipfile.ZipFile(whl) as z:
        names = set(z.namelist())
        (rec_name,) = [n for n in names if n.endswith(".dist-info/RECORD")]
        rows = list(csv.reader(io.StringIO(z.read(rec_name).decode())))
        recorded = {r[0] for r in rows}
        if recorded != names:
            sys.exit(f"RECORD mismatch: {sorted(recorded ^ names)}")
        for path, digest, size in rows:
            if path == rec_name:
                continue
            data = z.read(path)
            want = (
                "sha256="
                + base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .rstrip(b"=")
                .decode()
            )
            if digest != want or int(size) != len(data):
                sys.exit(f"RECORD hash/size mismatch for {path}")
        wheel_meta = z.read(rec_name.replace("RECORD", "WHEEL")).decode()
        if (
            "Root-Is-Purelib: false" not in wheel_meta
            or f"Tag: {tag}" not in wheel_meta
        ):
            sys.exit("WHEEL metadata not retagged:\n" + wheel_meta)
        if z.read("metalsci/libmetalsci.dylib") != lib.read_bytes():
            sys.exit("bundled dylib differs from the CMake output")
        info = z.getinfo("metalsci/libmetalsci.dylib")
        if not (info.external_attr >> 16) & 0o444:
            sys.exit("bundled dylib lost read permission bits")
    log(f"wheel verified: {len(rows)} RECORD entries, hashes OK, Tag {tag}")


NUMPY_TEST = r"""
import importlib.util, os, sys
import numpy as np
assert importlib.util.find_spec("jax") is None, "jax must not be installed in the NumPy-only env"
import metalsci
from importlib.metadata import version
assert metalsci.__version__ == version("metalsci")
assert metalsci.matmul is metalsci.linalg.matmul
assert metalsci.Mlp is metalsci.mlp.Mlp
assert metalsci.solve is metalsci.linalg.solve
lib = os.path.realpath(metalsci.library_path())
pkg = os.path.realpath(os.path.dirname(metalsci.__file__))
repo = os.path.realpath(sys.argv[1])
assert lib == os.path.join(pkg, "libmetalsci.dylib"), lib
# A sibling such as MetalSci-agents shares a prefix, not a directory.
assert "site-packages" in pkg and os.path.commonpath([repo, pkg]) != repo, pkg
assert os.path.commonpath([repo, os.path.realpath(os.getcwd())]) != repo
assert "jax" not in sys.modules, "importing metalsci pulled in jax"
assert "mlx.core" not in sys.modules, "importing metalsci pulled in MLX"
# Resident peak fitting compiles these resources lazily from the installed package.
from importlib.resources import files
sources = files('metalsci').joinpath('_kernels')
assert 'inline float voigt(' in sources.joinpath('voigt.metal').read_text(encoding='utf8')
assert 'inline void fit_spectrum(' in sources.joinpath('multi_peak.metal').read_text(encoding='utf8')
print("metalsci", metalsci.__version__, "| device:", metalsci.device_name())
print("dylib:", lib)
if os.getenv('METALSCI_NANOBIND') == '1':
    from metalsci._capi.pool import accelerator
    assert isinstance(metalsci.ones(3)._layout, accelerator.Tensor)
batch = metalsci.randn(3, 4, 5, seed=12)
weights = metalsci.ones((3, 5, 7))
product = metalsci.compile(lambda a, b: (a @ b).std(1))
np.testing.assert_allclose(product(batch, weights).numpy(),
                           (batch.numpy() @ weights.numpy()).std(1), rtol=2e-6, atol=2e-6)
np.testing.assert_array_equal(metalsci.where(batch > 0, batch, 0).numpy(), np.maximum(batch.numpy(), 0))
product.cache_clear()
np.testing.assert_array_equal(metalsci.histogram(metalsci.tensor([0, 2, 0]), 3).numpy(), [2, 0, 1])
resident = metalsci.emeans([[1.], [2.], [8.], [9.]], 2, device='resident')
np.testing.assert_allclose(sorted(resident.centers[:, 0]), [1.5, 8.5], rtol=1e-6)

# The resident API needs only NumPy and the bundled native library.
a = np.arange(6, dtype=np.float32).reshape(2, 3)
with (metalsci.DeviceBuffer.from_numpy(a) as x,
      metalsci.DeviceBuffer.from_numpy(a.T) as y,
      metalsci.DeviceBuffer(4) as out):
    metalsci.linalg.matmul_resident_mps(x, y, out, 2, 3, 2)
    np.testing.assert_array_equal(out.download((2, 2)), a @ a.T)
with metalsci.tensor(a) as x, metalsci.tensor(a.T) as y, x @ y as result:
    np.testing.assert_array_equal(result.numpy(), a @ a.T)
    assert result.sum(mode='reproducible') == 83
    assert metalsci.stats.variance is metalsci.variance
    assert metalsci.interpolate.interp is metalsci.interp
    assert metalsci.result_type(x, 1.0) == np.float32
    metalsci.testing.assert_same_bits(x.view().T @ x, a.T @ a)
    metalsci.testing.assert_same_bits(x[:, :1] + x[:1, :], a[:, :1] + a[:1, :])
    with metalsci.compile_graph(lambda u: (u+1).sum(1), x) as compiled:
        metalsci.testing.assert_same_bits(compiled.execute(), (a+1).sum(1))
    metalsci.testing.assert_same_bits(x[:, ::-1].sum(1), a.sum(1))
    plan = metalsci.compile_graph(lambda u: abs(-u), x)
    np.testing.assert_array_equal(plan.submit(x*2).wait().numpy(), np.abs(a*2))
    freq2 = metalsci.fft.fftn(x)
    np.testing.assert_allclose(freq2.numpy(), np.fft.fftn(a), atol=1e-5)
    sp = metalsci.sparse.coo([2., 3.], [0, 1], [0, 1], (2, 2))
    np.testing.assert_allclose(metalsci.sparse.cg(sp, metalsci.ones(2)).numpy(), [.5, 1/3], rtol=1e-5)
    freq = metalsci.fft.fft(metalsci.ones(8))
    metalsci.testing.assert_same_bits(freq[:, 0].contiguous(), np.array([8]+[0]*7, 'f'))
    with metalsci.MemoryPool(4096), metalsci.Graph() as graph:
        product = graph.matmul(x, y, out=metalsci.empty((2, 2)))
        graph.reduce(product, 1, parallel=True, out=metalsci.empty(2))
        metalsci.testing.assert_same_bits(graph.execute(), (a @ a.T).sum(1))
        metalsci.testing.assert_same_bits(x[:, ::-1].contiguous(), a[:, ::-1])
        metalsci.testing.assert_same_bits(metalsci.linalg.solve_spd(metalsci.eye(2), metalsci.ones(2)),
                                         np.ones(2, dtype='f'))
    with metalsci.PointwisePlan(x.shape, ('mul', 2), 'neg') as plan:
        metalsci.testing.assert_same_bits(plan.execute(x), -(a * 2))
    metalsci.testing.assert_close((x + metalsci.ones(3)).mean(1), a.mean(1) + 1, rtol=0, atol=0)
    metalsci.testing.assert_same_bits(metalsci.cholesky(metalsci.eye(2)), np.eye(2, dtype='f'))
    residual = (x @ x.T) - metalsci.eye(2)
    np.testing.assert_array_equal(residual.ravel().numpy(), [4, 14, 14, 49])
    np.testing.assert_array_equal(metalsci.sqrt(4 * metalsci.ones(3)).numpy(), [2, 2, 2])
assert 'jax' not in sys.modules

# Native Levenberg-Marquardt fit on the GPU: 256 noisy Gaussians, fixed seed.
rng = np.random.default_rng(0)
x = np.linspace(-4, 4, 64, dtype=np.float32)
B = 256
true = np.stack([rng.uniform(1, 3, B), rng.uniform(-1, 1, B),
                 rng.uniform(0.6, 1.4, B), rng.uniform(-0.5, 0.5, B)], 1).astype(np.float32)
a, c, s, o = (true[:, i:i+1] for i in range(4))
y = a*np.exp(-0.5*((x - c)/s)**2) + o + rng.normal(0, 1e-3, (B, x.size)).astype(np.float32)
fit = metalsci.optimize.curve_fit("gaussian", x, y, np.array([2, 0, 1, 0], np.float32))
conv = fit.converged.mean()
err = np.abs(fit.params - true)[fit.converged].max()
print(f"curve_fit: converged {conv:.3f}, max |param err| {err:.2e}, median rss {np.median(fit.rss):.2e}")
assert conv >= 0.99 and err < 2e-2, (conv, err)
# Negative control: a wrong-model fit must not reach the same residual.
bad = metalsci.optimize.curve_fit("exponential", x, y, np.array([1, 1, 0], np.float32))
assert np.median(bad.rss) > 100*np.median(fit.rss)

# Exercise the bundled Voigt kernel without importing SciPy. Integrate the
# Lorentzian over the Gaussian by Gauss-Hermite quadrature as an independent oracle.
z, w = np.polynomial.hermite.hermgauss(96)
d = x[:, None] - .3 - np.sqrt(2)*.4*z
profile = (w * .8/(np.pi*(d*d+.8**2))).sum(axis=1)/np.sqrt(np.pi)
r = metalsci.optimize.curve_fit('voigt', x, profile, weights=np.ones_like(x),
                               covariance=True, absolute_sigma=True, backend='metal')
assert r.converged and np.isfinite(r.stderr).all()
np.testing.assert_allclose(r.params, [1, .3, .4, .8, 0], atol=1e-4)
assert 'scipy' not in sys.modules

# Compensated reduction vs exact sum.
v = rng.standard_normal(1 << 20).astype(np.float32)
got = float(metalsci.reduce_sum(v))
exact = float(np.sum(v.astype(np.float64)))
print(f"reduce_sum: rel err {abs(got-exact)/abs(exact):.1e}")
assert abs(got - exact) <= 1e-5*np.abs(v).sum()
initial = metalsci.ones(8)
state = metalsci.integrate.rk4_autonomous(lambda y: -y, initial, 0, 1, steps=8)
np.testing.assert_allclose(state.numpy(), np.exp(-1.), rtol=3e-6)
assert metalsci.emeans is metalsci.cluster.emeans
for backend in ('cpu', 'metal'):
    fit = metalsci.emeans([[1.], [2.], [8.], [9.]], 2, device=backend)
    np.testing.assert_allclose(sorted(fit.centers[:, 0]), [1.5, 8.5])
print("NUMPY-ONLY WHEEL TEST: OK")
"""

JAX_TEST = r"""
import numpy as np, jax, jax.numpy as jnp
import metalsci, metalsci.ffi as mf
rng = np.random.default_rng(1)
a = rng.standard_normal((64, 48)).astype(np.float32)
b = rng.standard_normal((48, 32)).astype(np.float32)
got = np.asarray(jax.jit(mf.matmul)(jnp.asarray(a), jnp.asarray(b)))
ref = a.astype(np.float64) @ b.astype(np.float64)
err = np.abs(got - ref).max()
print(f"jax {jax.__version__}: jit(metalsci.ffi.matmul) max err {err:.1e}")
assert err < 1e-3
print("JAX FFI WHEEL TEST: OK")
"""


def test_wheel(
    whl: Path,
    work: Path,
    python: str,
    with_jax: bool,
    previous: Path | None = None,
) -> None:
    cwd = work / "test-cwd"
    cwd.mkdir(exist_ok=True)
    env = clean_env()
    venv = work / "test-numpy"
    run(["uv", "venv", "--python", python, venv], cwd=cwd, env=env)
    py = venv / "bin" / "python"
    if previous:
        run(
            ["uv", "pip", "install", "--python", py, previous],
            cwd=cwd,
            env=env,
        )
        run(
            [
                py,
                "-I",
                "-c",
                "import metalsci; print('previous:', metalsci.__version__)",
            ],
            cwd=cwd,
            env=env,
        )
    flags = ["--reinstall-package", "metalsci"] if previous else []
    run(
        ["uv", "pip", "install", "--python", py, *flags, whl], cwd=cwd, env=env
    )
    run(["uv", "pip", "check", "--python", py], cwd=cwd, env=env)
    if "-cp3" in whl.name:
        env["METALSCI_NANOBIND"] = "1"
    run([py, "-I", "-c", NUMPY_TEST, REPO], cwd=cwd, env=env)
    if with_jax:
        venv = work / "test-jax"
        run(["uv", "venv", "--python", python, venv], cwd=cwd, env=env)
        py = venv / "bin" / "python"
        run(
            ["uv", "pip", "install", "--python", py, f"{whl}[jax]"],
            cwd=cwd,
            env=env,
        )
        run([py, "-I", "-c", JAX_TEST], cwd=cwd, env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--out-dir", type=Path, help="final wheel dir (default: <work>/dist)"
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        help="scratch dir outside the repo (default: temp)",
    )
    ap.add_argument(
        "--macos-target", default="14.0", help="CMAKE_OSX_DEPLOYMENT_TARGET"
    )
    ap.add_argument(
        "--jax-ffi", action="store_true", help="compile the XLA FFI handlers"
    )
    ap.add_argument(
        "--jax-ffi-include", help="jaxlib include dir (implies --jax-ffi)"
    )
    ap.add_argument(
        "--matrix",
        action="store_true",
        help="test all supported CPython minors",
    )
    ap.add_argument(
        "--previous",
        type=Path,
        help="installed wheel to replace before smoke testing",
    )
    ap.add_argument(
        "--python", default="3.12", help="interpreter for the test venvs"
    )
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument(
        "--binding",
        choices=["cpython", "abi3"],
        default="",
        help="experimental wheel for the running CPython (abi3 requires 3.12)",
    )
    args = ap.parse_args()
    if args.binding:
        if (
            args.matrix
            or sys.implementation.name != "cpython"
            or args.python != "{}.{}".format(*sys.version_info[:2])
        ):
            ap.error("use one matching CPython version for an extension wheel")
        if args.binding == "abi3" and args.python != "3.12":
            ap.error("abi3 needs Python 3.12")
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        sys.exit("macOS arm64 only")
    want_ffi = args.jax_ffi or bool(args.jax_ffi_include)

    work = (
        args.work_dir or Path(tempfile.mkdtemp(prefix="metalsci-wheel-"))
    ).resolve()
    out_dir = (args.out_dir or work / "dist").resolve()
    for p in (work, out_dir):
        if p == REPO or REPO in p.parents:
            sys.exit(
                f"{p} is inside the checkout; choose a directory outside it"
            )
    work.mkdir(parents=True, exist_ok=True)
    for sub in ("src", "cmake", "stage", "unpack"):
        if (work / sub).exists():
            sys.exit(f"{work / sub} already exists; use a fresh --work-dir")
        (work / sub).mkdir()

    snapshot(work / "src")
    ffi_inc = jax_ffi_include(args.jax_ffi_include) if want_ffi else None
    lib = build_native(
        work / "src", work / "cmake", args.macos_target, ffi_inc, args.binding
    )
    minos = inspect_dylib(lib, want_ffi)
    cp = "cp" + args.python.replace(".", "")
    prefix = (
        "py3-none"
        if not args.binding
        else cp + "-" + ("abi3" if args.binding == "abi3" else cp)
    )
    tag = prefix + "-" + platform_tag(minos)
    pure = build_pure_wheel(work / "src", work / "stage")
    whl = retag(pure, lib, tag, work / "unpack", out_dir)
    verify_wheel(whl, tag, lib)
    if not args.no_test:
        versions = ("3.10", "3.11", "3.12") if args.matrix else (args.python,)
        for version in versions:
            root = work / version if args.matrix else work
            root.mkdir(exist_ok=True)
            test_wheel(
                whl,
                root,
                version,
                want_ffi,
                args.previous.resolve() if args.previous else None,
            )
    log(f"DONE: {whl}")


if __name__ == "__main__":
    main()

"""Public import paths, optional dependencies and host dispatch contracts."""

import subprocess
import sys
from importlib.metadata import version

import numpy as np
import pytest

import metalsci as ms
from metalsci import _capi


@pytest.mark.parametrize("module", [ms, ms.linalg, ms.mlp, ms.optimize])
def test_exports_are_unique_and_resolvable(module):
    assert len(set(module.__all__)) == len(module.__all__)
    for name in module.__all__:
        assert name == "__version__" or not name.startswith("_")
        assert getattr(module, name) is not None


def test_flat_api_is_reexported_without_wrappers():
    assert version("metalsci") == ms.__version__
    for name in (
        "matmul",
        "devices",
        "matmul_resident_mps_async",
        "solve",
        "cholesky",
        "cholesky_resident",
        "batched_solve",
        "batched_solve_cpu",
        "batched_solve_resident",
    ):
        assert name in ms.__all__ and name in ms.linalg.__all__
        assert getattr(ms, name) is getattr(ms.linalg, name)
    assert ms.solve is ms.refine.solve
    assert ms.batched_solve is not ms.refine.batched_solve
    assert ms.Mlp is ms.mlp.Mlp
    assert ms.MLP_DEVICES == ms.mlp.DEVICES
    assert ms.devices() == ("mps", "metal", "cpu", "auto")


def test_mnist_download_isolated_staging(tmp_path, monkeypatch):
    import hashlib
    from io import BytesIO

    from metalsci import data

    target = tmp_path / "images.gz"
    target.write_bytes(b"previous")
    other = tmp_path / "images.gz.part"
    other.write_bytes(b"another writer")

    def interrupted(url, timeout):
        raise OSError("network unavailable")

    digest = hashlib.sha256(b"new").hexdigest()
    monkeypatch.setattr(data.urllib.request, "urlopen", interrupted)
    with pytest.raises(RuntimeError, match="network unavailable"):
        data._download(target.name, digest, target)
    assert target.read_bytes() == b"previous"
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda url, timeout: BytesIO(b"new")
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        data._download(target.name, "0" * 64, target)
    assert target.read_bytes() == b"previous"
    data._download(target.name, digest, target)
    assert target.read_bytes() == b"new"
    assert other.read_bytes() == b"another writer"
    assert set(tmp_path.iterdir()) == {target, other}


def test_numpy_only_install(tmp_path):
    # A fresh interpreter catches eager imports hidden by pytest's module cache.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
for module in ('jax', 'mlx', 'scipy', 'sklearn', 'umap', 'pynndescent'):
    sys.modules[module] = None
import metalsci as ms
assert ms.linalg.solve is ms.solve
try:
    ms.matmul([1], [1])
except ImportError as exc:
    assert 'metalsci[jax]' in str(exc)
else:
    raise AssertionError('expected an installation hint for missing JAX')
""",
        ],
        cwd=tmp_path,
        check=True,
    )


@pytest.mark.parametrize(
    "backend",
    [_capi.matmul, _capi.matmul_mps, _capi.matmul_cpu, _capi.matmul_auto],
)
def test_incompatible_shapes_never_reach_native_matmul(backend):
    with pytest.raises(ValueError, match="compatible matrices"):
        backend(np.ones((2, 3)), np.ones((2, 4)))


def test_scalar_is_not_a_vector():
    with pytest.raises(ValueError, match="at least 1-D"):
        ms.linalg.matmul(1, [1])


def test_native_error_does_not_return_uninitialized_output(monkeypatch):
    def fail(*args):
        return 1

    monkeypatch.setattr(_capi.lib, "metal_matmul_auto_f32", fail)
    with pytest.raises(RuntimeError, match="rc=1"):
        ms.matmul([1], [1])


@pytest.mark.parametrize(
    "product", [ms.linalg.matmul_resident, ms.linalg.matmul_resident_mps]
)
def test_resident_product_and_cleanup(product):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    with ms.DeviceBuffer.from_numpy(a) as x, ms.DeviceBuffer(4) as out:
        with ms.DeviceBuffer.from_numpy(a.T) as y:
            product(x, y, out, 2, 3, 2)
            np.testing.assert_array_equal(out.download((2, 2)), a @ a.T)
            with pytest.raises(ValueError, match="alias"):
                product(x, y, x, 2, 3, 2)
            with pytest.raises(ValueError, match="needs"):
                product(x, y, out, 2, 4, 2)
        with pytest.raises(RuntimeError, match="freed"):
            product(x, y, out, 2, 3, 2)
        with pytest.raises(ValueError, match="elements"):
            x.upload([1])
    assert not x.handle and not out.handle
    with pytest.raises(RuntimeError, match="freed"):
        out.download()


@pytest.mark.parametrize("solve", [ms.batched_solve, ms.batched_solve_cpu])
def test_solver_shapes_checked_before_dispatch(solve):
    with pytest.raises(ValueError, match="rhs"):
        solve(np.ones((1, 2, 2)), np.ones((1, 1)))
    with pytest.raises(ValueError, match="square"):
        ms.cholesky(np.ones((2, 3)))

"""MNIST loader: download, verify and cache the four IDX.gz files as float32.

Source: https://storage.googleapis.com/cvdf-datasets/mnist/
Cache: $METALSCI_DATA_DIR, else <checkout>/data/mnist in a source checkout,
else $XDG_CACHE_HOME/metalsci/mnist (default ~/.cache/metalsci/mnist).
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import struct
import urllib.request
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np

_log = logging.getLogger(__name__)
_BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
# file name, SHA-256 (the files match the published MNIST MD5 sums), shape
_FILES = MappingProxyType(
    {
        "train_images": (
            "train-images-idx3-ubyte.gz",
            "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
            (60000, 784),
        ),
        "train_labels": (
            "train-labels-idx1-ubyte.gz",
            "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
            (60000,),
        ),
        "test_images": (
            "t10k-images-idx3-ubyte.gz",
            "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
            (10000, 784),
        ),
        "test_labels": (
            "t10k-labels-idx1-ubyte.gz",
            "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
            (10000,),
        ),
    }
)


def _data_dir() -> Path:
    # METALMM_DATA_DIR is the pre-rename spelling, still honoured.
    override = os.environ.get("METALSCI_DATA_DIR") or os.environ.get(
        "METALMM_DATA_DIR"
    )
    checkout = Path(__file__).resolve().parents[2]
    if override:
        d = Path(override)
    elif (checkout / "pyproject.toml").is_file():
        d = checkout / "data" / "mnist"
    else:
        cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        d = Path(cache) / "metalsci" / "mnist"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(fname: str, digest: str, destination: Path) -> None:
    url = _BASE + fname
    _log.info("downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
    except (OSError, HTTPException) as e:
        raise RuntimeError(
            f"Failed to download {url}: {e}\n"
            f"Check network access, or manually place {fname} in {destination.parent}"
        ) from e
    if hashlib.sha256(payload).hexdigest() != digest:
        raise RuntimeError(f"{url}: SHA-256 mismatch; refusing to cache it")
    with TemporaryDirectory(dir=destination.parent) as staging:
        tmp = Path(staging) / destination.name
        tmp.write_bytes(payload)
        tmp.replace(destination)


def _parse_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        arr: np.ndarray
        (magic,) = struct.unpack(">I", f.read(4))
        if magic == 2051:  # images
            n, rows, cols = struct.unpack(">III", f.read(12))
            buf = f.read(n * rows * cols)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(n, rows * cols)
        elif magic == 2049:  # labels
            (n,) = struct.unpack(">I", f.read(4))
            arr = np.frombuffer(f.read(n), dtype=np.uint8)
        else:
            raise ValueError(f"{path}: bad IDX magic {magic}")
    return arr


def _get(key: str) -> np.ndarray:
    fname, digest, expected = _FILES[key]
    path = _data_dir() / fname
    if not path.exists() or path.stat().st_size == 0:
        _download(fname, digest, path)
    arr = _parse_idx(path)
    if arr.shape != expected:
        raise ValueError(
            f"{key}: expected {expected}, got {arr.shape} (corrupt cache? delete {path})"
        )
    if key.endswith("images"):
        return arr.astype(np.float32) / 255.0  # [N,784] in [0,1]
    return arr.astype(np.int32)  # [N]


def load_mnist():
    """Returns (X_train[60000,784] f32, y_train[60000] i32,
    X_test[10000,784] f32,  y_test[10000] i32)."""
    Xtr = _get("train_images")
    ytr = _get("train_labels")
    Xte = _get("test_images")
    yte = _get("test_labels")
    return Xtr, ytr, Xte, yte


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_mnist()
    print(
        "train",
        Xtr.shape,
        Xtr.dtype,
        "labels",
        ytr.shape,
        "range",
        float(Xtr.min()),
        float(Xtr.max()),
        "classes",
        int(ytr.min()),
        int(ytr.max()),
        "cache",
        _data_dir(),
    )

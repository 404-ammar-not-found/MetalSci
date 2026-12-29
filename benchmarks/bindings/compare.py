"""Clean Release builds and repeated single-threaded binding overhead probes."""

import ctypes
import importlib
import subprocess
import sys
import tempfile
import time
import timeit
from pathlib import Path
from statistics import median


def measure(fn):
    values = timeit.repeat(fn, number=200000, repeat=7)
    return round(5000 * median(values), 1)


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)
    subprocess.run(
        [
            "cmake",
            "-S",
            str(Path(__file__).parent),
            "-B",
            folder,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
        ],
        check=True,
    )
    sys.path.insert(0, folder)
    for target in ("probe_nb", "probe_py", "probe_c"):
        start = time.perf_counter()
        subprocess.run(
            ["cmake", "--build", folder, "--target", target, "-j4"], check=True
        )
        elapsed = time.perf_counter() - start
        if target == "probe_c":
            fn = ctypes.CDLL(str(path / "libprobe_c.dylib")).size2
            fn.argtypes = [ctypes.c_int, ctypes.c_int]
            fn.restype = ctypes.c_int64
            assert fn(128, 256) == 32768
            print("ctypes ns", measure(lambda: fn(128, 256)))
            continue
        mod = importlib.import_module(target)
        v = mod.View(128, 256)
        assert (
            v.transpose().size()
            == mod.released(128, 256)
            == mod.size2(128, 256)
            == 32768
        )
        print(
            target,
            "build s",
            round(elapsed, 2),
            "bytes",
            Path(mod.__file__).stat().st_size,
            "scalar/released/size/shared-view ns",
            measure(lambda: mod.size2(128, 256)),
            measure(lambda: mod.released(128, 256)),
            measure(v.size),
            measure(v.transpose),
            flush=True,
        )

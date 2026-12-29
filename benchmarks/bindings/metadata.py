"""Time actual metadata and pool adapters, one interpreter per binding mode."""

from statistics import median
from timeit import repeat

import metalsci as ms
from metalsci._capi.pool import accelerator


if __name__ == "__main__":
    print("nanobind" if accelerator else "portable", "median us/call")
    with ms.MemoryPool(4 << 20):
        x = ms.ones((16, 16))
        calls = {
            "infer": lambda: x.reshape(8, -1),
            "flat": lambda: x.reshape(256),
            "view": x.view,
            "cached": lambda: ms.empty(1024**2).close(),
        }
        for name, fn in calls.items():
            print(name, median(repeat(fn, number=20000, repeat=7)) * 50)

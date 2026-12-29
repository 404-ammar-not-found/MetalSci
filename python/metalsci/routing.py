"""Measured GPU-vs-CPU crossovers for the scientific ops, and `device="auto"`.

Every op in this package has a size below which the CPU wins. Handing a user a GPU
routine that is 3x slower on their problem size is worse than not shipping it, so each
op that has a measured crossover takes `device="auto" | "gpu" | "cpu"`.

RESIDENCY MOVES THE CROSSOVER, AND IT MOVES IT A LOT. These kernels do well under one
FLOP per byte moved, so copying host arrays in and out can cost more than the compute:

    batched_solve (n=6)   host operands: GPU wins from ~5,000 systems
                          resident:      GPU wins from ~2,500 systems
    df64 elementwise      host operands: CPU ALWAYS wins (copies are 41x the kernel)
                          resident:      GPU wins from ~4M elements

So the routers below take `resident` explicitly rather than assuming. A host-operand
call and a resident call are different operations with different answers.

All constants are Apple M4 Pro measurements, reproducible with the scripts in
`benchmarks/`. Any other machine moves them; override with `METALSCI_DEVICE=gpu|cpu`.
"""

from __future__ import annotations

import os

from ._validation import check_device

DEVICES = ("auto", "gpu", "cpu")


def _forced() -> str | None:
    """Global override. Returns "gpu", "cpu", or None."""
    v = os.environ.get("METALSCI_DEVICE")
    return v if v in ("gpu", "cpu") else None


def resolve(device: str, prefer_gpu_fn) -> str:
    """Turn a user-supplied device string into "gpu" or "cpu"."""
    check_device(device, DEVICES)
    forced = _forced()
    if forced:
        return forced
    if device != "auto":
        return device
    return "gpu" if prefer_gpu_fn() else "cpu"


kBatchedSolveMinBatchResident = 2500
kBatchedSolveMinBatchHost = 5000


def prefer_gpu_batched_solve(
    batch: int, n: int, resident: bool = False
) -> bool:
    if n < 2 or n > 8:
        return (
            False  # outside the kernel's range; caller must use another path
        )
    floor = (
        kBatchedSolveMinBatchResident
        if resident
        else kBatchedSolveMinBatchHost
    )
    return batch >= floor


kDF64MinElemsResident = 4_000_000


def prefer_gpu_df64(n: int, resident: bool = False) -> bool:
    return bool(resident) and n >= kDF64MinElemsResident


kCholeskyMinNVsNumpy = 1300


def prefer_gpu_cholesky(n: int) -> bool:
    return n >= kCholeskyMinNVsNumpy


def prefer_gpu_refine(n: int) -> bool:
    """Host SPD solve: default to LAPACK unless a crossover is measured."""
    return False

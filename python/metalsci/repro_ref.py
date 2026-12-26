"""Pure-NumPy/Python oracle for the reproducible reductions (plan task R2).

An independent re-implementation of the algorithm in src/cpu/repro_cpu.cpp and
kernels/numerics/repro.metal, used only to cross-check them. It shares the *format*, not
the code: the accumulator here is a single Python int `I` (value I * 2^-298) plus
an OR-ed flag word, where the C++/Metal code uses 20 radix-2^32 limbs with lazy
carries. Rounding is re-derived with Python integer arithmetic.

    acc = accumulate(x)          # Acc(I, flags)
    acc = merge(acc1, acc2)      # exact, order-independent
    to_f32(acc)                  # one RNE rounding  -> np.float32
    to_df64(acc)                 # (hi, lo) np.float32 pair
    repro_sum(x), repro_dot(x, y)

Also `binned_sum(x, K, W)`: a simplified ReproBLAS-style K-bin summation, kept
as the measured *refuted* alternative (see REPRODUCIBLE_REDUCTIONS.md): it is
reproducible, but drops everything below its lowest bin, so it is not accurate
on cancelling data. No dependency on the dylib or JAX.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BIAS", "Acc", "accumulate", "accumulate_products", "merge", "to_f32",
           "to_df64", "repro_sum", "repro_dot", "binned_sum"]

BIAS = 298                    # LSB weight 2^-298 (must match repro_cpu.h kBias)
F_NAN, F_PINF, F_NINF, F_NOTNEGZERO, F_ANY = 1, 2, 4, 8, 16


@dataclass(frozen=True)
class Acc:
    value: int = 0            # exact sum = value * 2^-BIAS
    flags: int = 0


def _decode(x):
    """f32 array -> (u, E, f, neg) as integer arrays."""
    u = np.ascontiguousarray(x, dtype=np.float32).ravel().view(np.uint32).astype(np.int64)
    return u, (u >> 23) & 0xFF, u & 0x7FFFFF, (u >> 31) & 1


def _flags_for(E, f, neg, u):
    flags = F_ANY if u.size else 0
    sp = E == 255
    if np.any(sp & (f != 0)):
        flags |= F_NAN
    if np.any(sp & (f == 0) & (neg == 0)):
        flags |= F_PINF
    if np.any(sp & (f == 0) & (neg == 1)):
        flags |= F_NINF
    if np.any(~sp & (u != 0x80000000)):
        flags |= F_NOTNEGZERO
    return flags


def _sum_shifted(m, p, neg) -> int:
    """Exact sum of (-1)^neg * m * 2^p as a Python int (m < 2^48, p >= 0)."""
    total = 0
    m = np.asarray(m, dtype=np.int64)
    signed_hi = np.where(neg == 1, -(m >> 24), m >> 24)     # split so int64 sums are exact
    signed_lo = np.where(neg == 1, -(m & 0xFFFFFF), m & 0xFFFFFF)
    for pv in np.unique(p):
        sel = p == pv
        s = int(signed_hi[sel].sum()) * (1 << 24) + int(signed_lo[sel].sum())
        total += s << int(pv)
    return total


def accumulate(x) -> Acc:
    """Exact accumulator of the f32 values in x."""
    u, E, f, neg = _decode(x)
    flags = _flags_for(E, f, neg, u)
    ok = (E != 255) & ((E != 0) | (f != 0))
    m = np.where(E[ok] != 0, f[ok] | 0x800000, f[ok])
    p = np.maximum(E[ok], 1) + 148                           # e_lsb + 298
    return Acc(_sum_shifted(m, p, neg[ok]), flags)


def accumulate_products(x, y) -> Acc:
    """Exact accumulator of the elementwise products x[i]*y[i] (f32 inputs)."""
    ux, Ex, fx, nx = _decode(x)
    uy, Ey, fy, ny = _decode(y)
    if ux.size != uy.size:
        raise ValueError("length mismatch")
    neg = nx ^ ny
    zx, zy = (Ex == 0) & (fx == 0), (Ey == 0) & (fy == 0)
    spx, spy = Ex == 255, Ey == 255
    flags = F_ANY if ux.size else 0
    sp = spx | spy
    nan = (spx & (fx != 0)) | (spy & (fy != 0)) | (sp & (zx | zy))
    if np.any(sp & nan):
        flags |= F_NAN
    if np.any(sp & ~nan & (neg == 0)):
        flags |= F_PINF
    if np.any(sp & ~nan & (neg == 1)):
        flags |= F_NINF
    zero = ~sp & (zx | zy)
    if np.any((zero & (neg == 0)) | (~sp & ~zero)):
        flags |= F_NOTNEGZERO
    ok = ~sp & ~zero
    mx = np.where(Ex[ok] != 0, fx[ok] | 0x800000, fx[ok])
    my = np.where(Ey[ok] != 0, fy[ok] | 0x800000, fy[ok])
    p = (np.maximum(Ex[ok], 1) + 148) + (np.maximum(Ey[ok], 1) + 148) - BIAS
    return Acc(_sum_shifted(mx * my, p, neg[ok]), flags)


def merge(a: Acc, b: Acc) -> Acc:
    return Acc(a.value + b.value, a.flags | b.flags)


def _round_bits(acc: Acc) -> int:
    f = acc.flags
    if (f & F_NAN) or ((f & F_PINF) and (f & F_NINF)):
        return 0x7FC00000
    if f & F_PINF:
        return 0x7F800000
    if f & F_NINF:
        return 0xFF800000
    v = acc.value
    if v == 0:
        return 0x80000000 if (f & F_ANY) and not (f & F_NOTNEGZERO) else 0
    sign = 0x80000000 if v < 0 else 0
    a = abs(v)
    msb = a.bit_length() - 1
    if msb - BIAS > 127:
        return sign | 0x7F800000
    lsb = max(msb - 23, 149)                 # bit index of the f32 quantum
    M = a >> lsb
    rem = a - (M << lsb)
    half = 1 << (lsb - 1)
    if rem > half or (rem == half and (M & 1)):
        M += 1
    if M == 1 << 24:
        M >>= 1
        lsb += 1
    if M >= 1 << 23:
        E = lsb - BIAS + 150
        if E >= 255:
            return sign | 0x7F800000
        return sign | (E << 23) | (M & 0x7FFFFF)
    return sign | M


def _f32_from_bits(b: int) -> np.float32:
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def to_f32(acc: Acc) -> np.float32:
    return _f32_from_bits(_round_bits(acc))


def to_df64(acc: Acc):
    hb = _round_bits(acc)
    hi = _f32_from_bits(hb)
    if ((hb >> 23) & 0xFF) == 255:
        return hi, np.float32(0.0)
    rest = merge(acc, accumulate(np.array([-hi], dtype=np.float32)))
    lo = _f32_from_bits(_round_bits(Acc(rest.value, F_NOTNEGZERO)))
    return hi, lo


def repro_sum(x) -> np.float32:
    return to_f32(accumulate(x))


def repro_dot(x, y) -> np.float32:
    return to_f32(accumulate_products(x, y))


# ------------------------------------------------------------------ refuted design

def binned_sum(x, K: int = 3, W: int = 13) -> float:
    """Simplified ReproBLAS-style binned sum (the plan's original suggestion).

    Bins of W bits are aligned to a global index derived from max|x|; each value is
    split exactly into its parts in the top K bins and the part below the lowest
    bin is DROPPED. Bin sums are exact (done here in Python ints) and the result
    is rounded once, so this is order-independent — but its error is bounded
    relative to max|x| (about 2^-(K*W) * max|x| per element), not relative to the
    sum. Returned as a Python float (f64) so its own rounding is not the story.
    """
    a = np.asarray(x, dtype=np.float32).ravel().astype(np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("binned_sum demo needs finite, non-empty input")
    amax = float(np.max(np.abs(a)))
    if amax == 0:
        return 0.0
    top = W * int(np.ceil((np.frexp(amax)[1] + 1) / W))   # bin boundary above max|x|
    low = top - K * W                                      # value of the lowest bin's LSB
    total = 0
    for v in a:
        q = int(np.trunc(np.ldexp(v, -low)))               # keep bits >= 2^low (exact)
        total += q
    return float(np.ldexp(float(total), low))

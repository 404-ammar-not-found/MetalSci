"""Shared numerical test oracles (plan task T2). CPU-only, pure Python + NumPy.

Every accuracy claim in this project — reproducible sums (Track R), f64-accurate
refined solves (Track S), the batched solver (Track B) — is judged against the
functions here. They are therefore deliberately simple and *exact* where possible:

    exact_sum(x)               exact rational sum (fractions.Fraction), no rounding at all
    correctly_rounded_f32(x)   the f32 nearest exact_sum(x) (one rounding, ties-to-even)
    spd_with_cond(n, c, seed)  SPD   A = Q diag(s) Q^T with cond(A) ~ c   -> (A, true_cond)
    general_with_cond(...)     dense A = U diag(s) V^T with cond(A) ~ c   -> (A, true_cond)
    adversarial_sum(n, seed)   huge +/- pairs + tiny values: naive f32 summation fails
    fwd_err(x, x_true)         ||x - x_true||_inf / ||x_true||_inf
    bwd_err(A, x, b)           ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf)

Notes
-----
* `correctly_rounded_f32` does NOT go through float64: `np.float32(math.fsum(x))`
  double-rounds (f64 first, then f32) and is wrong when the f64 result lands on an
  f32 tie. Here the exact Fraction is rounded straight to f32.
* No module-level dependency on the Metal dylib or JAX, so test files may load this
  file directly (see tests/python/numerics/test_oracles.py).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

__all__ = [
    "exact_sum", "correctly_rounded_f32",
    "spd_with_cond", "general_with_cond",
    "adversarial_sum", "ADVERSARIAL_KINDS",
    "fwd_err", "bwd_err",
]

# IEEE binary32 parameters.
_F32_MANT = 24            # significand bits incl. the implicit one
_F32_EMIN_Q = -149        # exponent of the smallest subnormal (the finest quantum)
_F32_OVERFLOW = 2 ** 128  # anything that rounds to >= 2^128 is +/-inf

_CHUNK = 512              # 512 * 2^53 < 2^63: int64 chunk sums cannot overflow


def _as_float64(x) -> np.ndarray:
    """1-D float64 view of `x`, refusing dtypes that would not convert exactly."""
    a = np.asarray(x)
    if a.dtype.kind == "f" and a.dtype.itemsize > 8:
        raise TypeError(f"{a.dtype} does not convert exactly to float64")
    if a.dtype.kind not in "fiub" and a.size:
        raise TypeError(f"unsupported dtype {a.dtype}")
    if a.dtype.kind in "iu" and a.size and np.abs(a).max() > 2 ** 53:
        raise TypeError("integer inputs above 2^53 do not convert exactly to float64")
    return a.astype(np.float64).ravel()


# ------------------------------------------------------------------------- summation

def exact_sum(x) -> Fraction:
    """Exact rational sum of an array of f16/f32/f64 (or small-int) values.

    Each finite double is M * 2^(e-53) with |M| < 2^53, so the sum is an integer
    multiple of 2^emin and is accumulated exactly in Python ints. Raises ValueError
    on NaN/Inf (they have no rational value; see `correctly_rounded_f32` for IEEE
    special-value semantics).
    """
    a = _as_float64(x)
    if a.size == 0:
        return Fraction(0)
    if not np.all(np.isfinite(a)):
        raise ValueError("exact_sum: input contains NaN or Inf")
    a = a[a != 0]
    if a.size == 0:
        return Fraction(0)
    m, e = np.frexp(a)                       # a = m * 2^e, 0.5 <= |m| < 1
    mant = (m * 2.0 ** 53).astype(np.int64)  # exact: |m * 2^53| < 2^53
    e = e.astype(np.int64) - 53              # a = mant * 2^e
    emin = int(e.min())
    total = 0
    for ev in np.unique(e):
        grp = mant[e == ev]
        s = 0
        for i in range(0, grp.size, _CHUNK):
            s += int(grp[i:i + _CHUNK].sum())
        total += s << (int(ev) - emin)
    return Fraction(total) * Fraction(2) ** emin


def _round_fraction_to_f32(q: Fraction, negative_zero: bool = False) -> np.float32:
    """Round an exact rational to binary32, round-to-nearest ties-to-even."""
    if q == 0:
        return np.float32(-0.0 if negative_zero else 0.0)
    sign = -1.0 if q < 0 else 1.0
    a = abs(q)
    num, den = a.numerator, a.denominator
    # e = floor(log2(a)): start from the bit-length estimate and correct by one.
    e = num.bit_length() - den.bit_length()
    below = num < (den << e) if e >= 0 else (num << -e) < den   # a < 2^e ?
    if below:
        e -= 1
    qe = max(e - (_F32_MANT - 1), _F32_EMIN_Q)   # quantum (ulp) exponent at a
    n = round(a / Fraction(2) ** qe)              # Fraction.__round__ is ties-to-even
    if n == 0:                                    # underflow keeps the exact sign
        return np.float32(math.copysign(0.0, sign))
    if Fraction(n) * Fraction(2) ** qe >= _F32_OVERFLOW:
        return np.float32(sign * math.inf)
    return np.float32(sign * math.ldexp(n, qe))   # n <= 2^24: exact in f64 and f32


def correctly_rounded_f32(x) -> np.float32:
    """The binary32 value nearest the exact sum of `x` (ties-to-even), as np.float32.

    IEEE semantics for specials: any NaN -> NaN; +Inf and -Inf together -> NaN;
    otherwise an infinity wins. A finite exact sum that rounds past FLT_MAX gives
    +/-Inf. An exact zero is +0, except that a non-empty all-(-0) input gives -0
    (as IEEE round-to-nearest addition does).
    """
    a = _as_float64(x)
    if np.isnan(a).any():
        return np.float32(np.nan)
    pinf, ninf = np.isposinf(a).any(), np.isneginf(a).any()
    if pinf and ninf:
        return np.float32(np.nan)
    if pinf:
        return np.float32(np.inf)
    if ninf:
        return np.float32(-np.inf)
    all_neg_zero = a.size > 0 and bool(np.all((a == 0) & np.signbit(a)))
    return _round_fraction_to_f32(exact_sum(a), negative_zero=all_neg_zero)


# ----------------------------------------------------------------- matrix generators

def _haar_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))   # sign fix -> Haar-distributed


def _sigmas(n: int, cond: float) -> np.ndarray:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (np.isfinite(cond) and cond >= 1):
        raise ValueError(f"cond must be finite and >= 1, got {cond}")
    return np.logspace(0.0, -math.log10(cond), n)   # 1 ... 1/cond


def spd_with_cond(n: int, cond: float, seed: int):
    """SPD float64 matrix Q diag(s) Q^T, s log-spaced from 1 to 1/cond.

    Returns (A, true_cond) where true_cond = np.linalg.cond(A) (the 2-norm condition
    number of the matrix actually returned, after f64 rounding). A is exactly
    symmetric. For n == 1 the only possible condition number is 1.
    """
    s = _sigmas(n, cond)
    q = _haar_orthogonal(np.random.default_rng(seed), n)
    a = (q * s) @ q.T
    a = 0.5 * (a + a.T)
    return a, float(np.linalg.cond(a))


def general_with_cond(n: int, cond: float, seed: int):
    """Dense (non-symmetric) float64 matrix U diag(s) V^T, s log-spaced 1 -> 1/cond.

    Returns (A, true_cond) with true_cond = np.linalg.cond(A).
    """
    s = _sigmas(n, cond)
    rng = np.random.default_rng(seed)
    u = _haar_orthogonal(rng, n)
    v = _haar_orthogonal(rng, n)
    a = (u * s) @ v.T
    return a, float(np.linalg.cond(a))


# ------------------------------------------------------------------ adversarial sums

ADVERSARIAL_KINDS = ("finite", "nan", "inf", "-inf", "inf-inf")


def adversarial_sum(n: int, seed: int, kind: str = "finite") -> np.ndarray:
    """f32 array of length n whose sum defeats naive f32 summation.

    Layout (shuffled): n//4 pairs (h, -h) of huge values, |h| log-uniform in
    [2^20, 2^40), which cancel exactly; the remaining values are tiny, |t|
    log-uniform in [2^-20, 2^0) with a 3:1 positive sign bias. The exact sum is
    therefore the sum of the tiny values: ~0 relative to ||x||_1, but nonzero, and a
    sequential f32 sum absorbs the tiny values into huge partials and loses them.
    Partials stay far below FLT_MAX for any n < 2^60.

    kind: "finite" (default), "nan" (one NaN), "inf" (one +Inf), "-inf" (one -Inf),
    "inf-inf" (one +Inf and one -Inf; IEEE sum is NaN). Specials overwrite randomly
    chosen positions.
    """
    if kind not in ADVERSARIAL_KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {ADVERSARIAL_KINDS}")
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = np.random.default_rng(seed)
    n_pairs = n // 4
    n_tiny = n - 2 * n_pairs
    huge = (2.0 ** rng.uniform(20, 40, n_pairs)) * rng.choice([-1.0, 1.0], n_pairs)
    huge = huge.astype(np.float32)
    tiny = (2.0 ** rng.uniform(-20, 0, n_tiny)) * np.where(rng.random(n_tiny) < 0.75, 1.0, -1.0)
    tiny = tiny.astype(np.float32)
    if n_tiny and float(np.sum(tiny, dtype=np.float64)) == 0.0:   # astronomically unlikely
        tiny[0] = np.float32(abs(float(tiny[0])) or 1.0)
    x = np.concatenate([huge, -huge, tiny]).astype(np.float32)
    rng.shuffle(x)

    if kind != "finite":
        need = 2 if kind == "inf-inf" else 1
        if n < need:
            raise ValueError(f"kind={kind!r} needs n >= {need}")
        idx = rng.choice(n, size=need, replace=False)
        if kind == "nan":
            x[idx[0]] = np.nan
        elif kind == "inf":
            x[idx[0]] = np.inf
        elif kind == "-inf":
            x[idx[0]] = -np.inf
        else:
            x[idx[0]], x[idx[1]] = np.inf, -np.inf
    return x


# ---------------------------------------------------------------------- error metrics

def fwd_err(x, x_true) -> float:
    """Relative forward error max|x - x_true| / max|x_true| (elementwise inf-norm), in f64.

    Matrices (multiple right-hand sides) are treated as flattened vectors. If x_true
    is all zero the absolute error is returned. Any non-finite x gives inf, so a NaN
    answer can never satisfy an error bound.
    """
    x = np.asarray(x, dtype=np.float64)
    xt = np.asarray(x_true, dtype=np.float64)
    if x.shape != xt.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {xt.shape}")
    if not np.all(np.isfinite(x)):
        return math.inf
    num = float(np.max(np.abs(x - xt))) if x.size else 0.0
    den = float(np.max(np.abs(xt))) if xt.size else 0.0
    return num / den if den > 0 else num


def _inf_norm(v: np.ndarray) -> float:
    # Vector: max |v_i|. Matrix: max row sum (the induced inf-norm).
    return float(np.linalg.norm(v, np.inf)) if v.size else 0.0


def bwd_err(A, x, b) -> float:
    """Normwise backward error ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf), f64.

    b and x may be vectors [N] or matrices [N, k]. Non-finite inputs give inf.
    """
    A = np.asarray(A, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(x)) and np.all(np.isfinite(b))):
        return math.inf
    r = b - A @ x
    num = _inf_norm(r)
    den = _inf_norm(A) * _inf_norm(x) + _inf_norm(b)
    return num / den if den > 0 else num

// Bitwise-reproducible reductions: exact integer superaccumulator (Track R).
//
// Same algorithm and constants as the CPU reference, include/metalsci/cpu/
// repro_cpu.h — read that header for the design. Summary:
//   * every f32 term (and every exact f32*f32 product) is an integer multiple of
//     2^-298; it is added EXACTLY into NL=20 signed 64-bit limbs of radix 2^32;
//   * integer addition is associative, so per-thread accumulators, simdgroup sums,
//     threadgroup sums and the cross-threadgroup pass can merge in any order and
//     the integer is still the same: launch shape, permutation and split cannot
//     change it;
//   * the integer is rounded ONCE (RNE) to f32, or to df64 (hi, lo).
// Inputs are bound as `uint` and decoded with integer ops, so no floating-point
// arithmetic happens anywhere in this file: fast math and FMA contraction cannot
// alter the result (ReproGpuFastMathImmune checks this).
//
// CONSTANTS shared with src/cpu/repro_cpu.cpp, python/metalsci/repro_ref.py and
// src/ops/numerics/repro.mm: NL=20, BIAS=298, RENORM=2^24, flag bits, MAX_SG=32.

#include <metal_stdlib>
using namespace metal;

constant constexpr int  NL = 20;
constant constexpr uint BIAS = 298;
constant constexpr uint RENORM = 1u << 24;
constant constexpr uint MAX_SG = 32;   // simdgroups per threadgroup (tg <= 1024)

constant constexpr uint F_NAN = 1, F_PINF = 2, F_NINF = 4, F_NOTNEGZERO = 8, F_ANY = 16;

struct RAcc {
    long l[NL];
    uint flags;
    uint pending;
};

inline void racc_init(thread RAcc& a) {
    for (int k = 0; k < NL; ++k) a.l[k] = 0;
    a.flags = 0;
    a.pending = 0;
}

inline void racc_norm(thread RAcc& a) {
    for (int k = 0; k < NL - 1; ++k) {
        long c = a.l[k] >> 32;          // arithmetic shift = floor division
        a.l[k] &= 0xffffffffL;
        a.l[k + 1] += c;
    }
    a.pending = 0;
}

// a += +/- m * 2^(p - BIAS), m < 2^48.
inline void racc_add_mag(thread RAcc& a, uint p, ulong m, bool neg) {
    uint k = p >> 5, s = p & 31;
    ulong v0 = (m & 0xffffffffUL) << s;
    ulong v1 = (m >> 32) << s;
    long t0 = long(v0 & 0xffffffffUL);
    long t1 = long(v0 >> 32) + long(v1 & 0xffffffffUL);
    long t2 = long(v1 >> 32);
    if (neg) { t0 = -t0; t1 = -t1; t2 = -t2; }
    a.l[k] += t0;
    a.l[k + 1] += t1;
    a.l[k + 2] += t2;
    if (++a.pending >= RENORM) racc_norm(a);
}

// Sum-only fast path: m < 2^24 touches two limbs.
inline void racc_add_mag24(thread RAcc& a, uint p, uint m, bool neg) {
    uint k = p >> 5, s = p & 31;
    ulong v = ulong(m) << s;
    long t0 = long(v & 0xffffffffUL);
    long t1 = long(v >> 32);
    if (neg) { t0 = -t0; t1 = -t1; }
    a.l[k] += t0;
    a.l[k + 1] += t1;
    if (++a.pending >= RENORM) racc_norm(a);
}

inline uint exp_index(uint E) { return max(E, 1u) + 148u; }   // e_lsb + 298

inline void racc_add(thread RAcc& a, uint u) {
    uint E = (u >> 23) & 0xff, f = u & 0x7fffff;
    bool neg = (u >> 31) != 0;
    a.flags |= F_ANY;
    if (E == 255) { a.flags |= f ? F_NAN : (neg ? F_NINF : F_PINF); return; }
    if (u != 0x80000000u) a.flags |= F_NOTNEGZERO;
    if (E == 0 && f == 0) return;
    racc_add_mag24(a, exp_index(E), E ? (f | 0x800000u) : f, neg);
}

inline void racc_add_prod(thread RAcc& a, uint ux, uint uy, bool negate) {
    uint Ex = (ux >> 23) & 0xff, fx = ux & 0x7fffff;
    uint Ey = (uy >> 23) & 0xff, fy = uy & 0x7fffff;
    bool neg = ((((ux ^ uy) >> 31) != 0) != negate);
    a.flags |= F_ANY;
    bool zx = (Ex == 0 && fx == 0), zy = (Ey == 0 && fy == 0);
    if (Ex == 255 || Ey == 255) {
        if ((Ex == 255 && fx != 0) || (Ey == 255 && fy != 0) || zx || zy) a.flags |= F_NAN;
        else a.flags |= neg ? F_NINF : F_PINF;
        return;
    }
    if (zx || zy) { if (!neg) a.flags |= F_NOTNEGZERO; return; }
    a.flags |= F_NOTNEGZERO;
    ulong mx = Ex ? (fx | 0x800000u) : fx;
    ulong my = Ey ? (fy | 0x800000u) : fy;
    racc_add_mag(a, exp_index(Ex) + exp_index(Ey) - BIAS, mx * my, neg);
}

// ---- rounding (mirrors round_mag / round_acc in src/cpu/repro_cpu.cpp) ---------
inline ulong limb_at(thread const long* m, int i) {
    return (i >= 0 && i < NL) ? ulong(m[i]) : 0UL;
}

inline uint round_mag(thread const long* mag) {
    int h = NL - 1;
    while (h >= 0 && mag[h] == 0) --h;
    if (h < 0) return 0;
    if ((ulong(mag[h]) >> 32) != 0) return 0x7f800000u;
    int msb = 32 * h + 31 - int(clz(uint(mag[h])));
    if (msb - int(BIAS) > 127) return 0x7f800000u;
    int lsb = max(msb - 23, 149);
    if (msb < lsb - 1) return 0;
    int cnt = msb - lsb + 1;
    int i = lsb >> 5, sh = lsb & 31;
    ulong w = (limb_at(mag, i) | (limb_at(mag, i + 1) << 32)) >> sh;
    uint M = cnt > 0 ? uint(w & ((1UL << cnt) - 1)) : 0u;
    int rpos = lsb - 1;
    bool rbit = ((limb_at(mag, rpos >> 5) >> (rpos & 31)) & 1) != 0;
    bool sticky = (limb_at(mag, rpos >> 5) & ((1UL << (rpos & 31)) - 1)) != 0;
    for (int j = 0; j < (rpos >> 5); ++j) sticky = sticky || (mag[j] != 0);
    if (rbit && (sticky || (M & 1))) ++M;
    if (M == (1u << 24)) { M >>= 1; ++lsb; }
    if (M >= (1u << 23)) {
        int E = lsb - int(BIAS) + 150;
        if (E >= 255) return 0x7f800000u;
        return (uint(E) << 23) | (M & 0x7fffffu);
    }
    return M;
}

inline uint round_acc(thread const RAcc& in) {
    uint f = in.flags;
    if ((f & F_NAN) || ((f & F_PINF) && (f & F_NINF))) return 0x7fc00000u;
    if (f & F_PINF) return 0x7f800000u;
    if (f & F_NINF) return 0xff800000u;
    RAcc a = in;
    racc_norm(a);
    bool neg = a.l[NL - 1] < 0;
    if (neg) {
        for (int k = 0; k < NL; ++k) a.l[k] = -a.l[k];
        racc_norm(a);
    }
    bool zero = true;
    for (int k = 0; k < NL; ++k) zero = zero && (a.l[k] == 0);
    if (zero) return ((f & F_ANY) && !(f & F_NOTNEGZERO)) ? 0x80000000u : 0u;
    return round_mag(a.l) | (neg ? 0x80000000u : 0u);
}

inline uint2 round_acc_df64(thread const RAcc& in) {
    uint hb = round_acc(in);
    if (((hb >> 23) & 0xff) == 255) return uint2(hb, 0u);
    RAcc r = in;
    racc_add(r, hb ^ 0x80000000u);
    r.flags = (r.flags & ~F_ANY) | F_NOTNEGZERO;
    return uint2(hb, round_acc(r));
}

// ---- threadgroup merge ----------------------------------------------------------
// Sums every thread's accumulator into tg_acc[0..NL) / *tg_flags. Integer sums, so
// the grouping (simd_sum lanes, simdgroup order) cannot matter. All threads must
// call it; on return tg_acc is valid for every thread.
struct TgScratch {
    long sg[MAX_SG * NL];
    uint sgf[MAX_SG];
    long acc[NL];
    uint flags;
};

inline void racc_tg_reduce(thread RAcc& a, threadgroup TgScratch& t,
                           uint lid, uint tg, uint sgid, uint lane, uint nsg) {
    racc_norm(a);   // limbs < 2^32 (top limb signed), so the split below is exact
    for (int k = 0; k < NL; ++k) {
        long v = a.l[k];
        uint lo = uint(v) & 0xffffu;
        uint mid = (uint(v) >> 16) & 0xffffu;
        int hi = int(v >> 32);
        lo = simd_sum(lo);        // <= 32 * 2^16: exact
        mid = simd_sum(mid);
        hi = simd_sum(hi);
        if (lane == 0) t.sg[sgid * NL + k] = long(lo) + long(mid) * 65536L + long(hi) * 4294967296L;
    }
    uint fl = simd_or(a.flags);
    if (lane == 0) t.sgf[sgid] = fl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = lid; k < uint(NL); k += tg) {
        long s = 0;
        for (uint j = 0; j < nsg; ++j) s += t.sg[j * NL + k];
        t.acc[k] = s;
    }
    if (lid == 0) {
        uint f = 0;
        for (uint j = 0; j < nsg; ++j) f |= t.sgf[j];
        t.flags = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void racc_from_tg(thread RAcc& a, threadgroup const TgScratch& t) {
    for (int k = 0; k < NL; ++k) a.l[k] = t.acc[k];
    a.flags = t.flags;
    a.pending = 0;
}

struct ReproDims { uint n; uint mode; };   // mode: 0 = f32 out, 1 = df64 out

// ---- pass 1: grid-stride partial accumulators, one per threadgroup ----------------
// partials[g*NL + k] (long), pflags[g].
kernel void repro_sum_partials(device const uint* x      [[buffer(0)]],
                               device long*       part   [[buffer(1)]],
                               device uint*       pflags [[buffer(2)]],
                               constant ReproDims& d     [[buffer(3)]],
                               uint gid  [[thread_position_in_grid]],
                               uint gsz  [[threads_per_grid]],
                               uint lid  [[thread_position_in_threadgroup]],
                               uint tg   [[threads_per_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint sgid [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup TgScratch t;
    RAcc a;
    racc_init(a);
    for (ulong i = gid; i < d.n; i += gsz) racc_add(a, x[i]);
    racc_tg_reduce(a, t, lid, tg, sgid, lane, nsg);
    for (uint k = lid; k < uint(NL); k += tg) part[tgid * NL + k] = t.acc[k];
    if (lid == 0) pflags[tgid] = t.flags;
}

kernel void repro_dot_partials(device const uint* x      [[buffer(0)]],
                               device const uint* y      [[buffer(1)]],
                               device long*       part   [[buffer(2)]],
                               device uint*       pflags [[buffer(3)]],
                               constant ReproDims& d     [[buffer(4)]],
                               uint gid  [[thread_position_in_grid]],
                               uint gsz  [[threads_per_grid]],
                               uint lid  [[thread_position_in_threadgroup]],
                               uint tg   [[threads_per_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint sgid [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup TgScratch t;
    RAcc a;
    racc_init(a);
    for (ulong i = gid; i < d.n; i += gsz) racc_add_prod(a, x[i], y[i], false);
    racc_tg_reduce(a, t, lid, tg, sgid, lane, nsg);
    for (uint k = lid; k < uint(NL); k += tg) part[tgid * NL + k] = t.acc[k];
    if (lid == 0) pflags[tgid] = t.flags;
}

// ---- pass 2: merge d.n partials, round once --------------------------------------
// One threadgroup. out = uint (f32 bits) or uint2 (df64 bits) per d.mode.
kernel void repro_finish(device const long* part   [[buffer(0)]],
                         device const uint* pflags [[buffer(1)]],
                         device uint*       out    [[buffer(2)]],
                         constant ReproDims& d     [[buffer(3)]],
                         uint lid  [[thread_position_in_threadgroup]],
                         uint tg   [[threads_per_threadgroup]],
                         uint sgid [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint nsg  [[simdgroups_per_threadgroup]]) {
    threadgroup TgScratch t;
    RAcc a;
    racc_init(a);
    for (uint g = lid; g < d.n; g += tg) {
        // Each partial limb is a sum of <= 1024 normalised limbs (< 2^42): add
        // limb-wise, renormalising so long chains cannot overflow.
        for (int k = 0; k < NL; ++k) a.l[k] += part[g * NL + k];
        a.flags |= pflags[g];
        if (((g / tg) & 1023u) == 1023u) racc_norm(a);
    }
    racc_tg_reduce(a, t, lid, tg, sgid, lane, nsg);
    if (lid == 0) {
        RAcc r;
        racc_from_tg(r, t);
        if (d.mode == 0) {
            out[0] = round_acc(r);
        } else {
            uint2 v = round_acc_df64(r);
            out[0] = v.x;
            out[1] = v.y;
        }
    }
}

// ---- row reductions: gemv (mode 1) and strided sums (mode 0) -------------------
// Row r reduces elements A[r*rs + c*cs], c in [0, cols); mode 1 multiplies by x[c].
// One threadgroup per row, rows grid-strided over the launched threadgroups.
struct RowDims { uint rows; uint cols; uint rs; uint cs; uint mode; };

kernel void repro_rows(device const uint* A    [[buffer(0)]],
                       device const uint* x    [[buffer(1)]],
                       device uint*       y    [[buffer(2)]],
                       constant RowDims&  d    [[buffer(3)]],
                       uint lid   [[thread_position_in_threadgroup]],
                       uint tg    [[threads_per_threadgroup]],
                       uint tgid  [[threadgroup_position_in_grid]],
                       uint ngrp  [[threadgroups_per_grid]],
                       uint sgid  [[simdgroup_index_in_threadgroup]],
                       uint lane  [[thread_index_in_simdgroup]],
                       uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup TgScratch t;
    for (ulong r = tgid; r < d.rows; r += ngrp) {
        RAcc a;
        racc_init(a);
        for (ulong c = lid; c < d.cols; c += tg) {
            ulong idx = ulong(r) * d.rs + ulong(c) * d.cs;
            if (d.mode == 1) racc_add_prod(a, A[idx], x[c], false);
            else             racc_add(a, A[idx]);
        }
        racc_tg_reduce(a, t, lid, tg, sgid, lane, nsg);
        if (lid == 0) {
            RAcc s;
            racc_from_tg(s, t);
            y[r] = round_acc(s);
        }
    }
}

// ---- R7: reproducible df64 residual r = b - A x ----------------------------------
// A (n x n, row-major) = a_hi (+ a_lo if d.has_alo), x and b df64 (hi, lo). Each row
// accumulates b_hi + b_lo - sum_c (a_hi + a_lo)(x_hi + x_lo) EXACTLY (four exact
// f32 products per entry), then collapses to df64 -> r[row] = uint2(hi, lo) bits.
struct ResDims { uint n; uint has_alo; };

kernel void repro_residual_rows(device const uint* a_hi [[buffer(0)]],
                                device const uint* a_lo [[buffer(1)]],
                                device const uint* x_hi [[buffer(2)]],
                                device const uint* x_lo [[buffer(3)]],
                                device const uint* b_hi [[buffer(4)]],
                                device const uint* b_lo [[buffer(5)]],
                                device uint2*      r    [[buffer(6)]],
                                constant ResDims&  d    [[buffer(7)]],
                                uint lid   [[thread_position_in_threadgroup]],
                                uint tg    [[threads_per_threadgroup]],
                                uint tgid  [[threadgroup_position_in_grid]],
                                uint ngrp  [[threadgroups_per_grid]],
                                uint sgid  [[simdgroup_index_in_threadgroup]],
                                uint lane  [[thread_index_in_simdgroup]],
                                uint nsg   [[simdgroups_per_threadgroup]]) {
    threadgroup TgScratch t;
    for (uint row = tgid; row < d.n; row += ngrp) {
        RAcc a;
        racc_init(a);
        if (lid == 0) { racc_add(a, b_hi[row]); racc_add(a, b_lo[row]); }
        for (uint c = lid; c < d.n; c += tg) {
            ulong idx = ulong(row) * d.n + c;
            uint ah = a_hi[idx], xh = x_hi[c], xl = x_lo[c];
            racc_add_prod(a, ah, xh, true);
            racc_add_prod(a, ah, xl, true);
            if (d.has_alo != 0) {
                uint al = a_lo[idx];
                racc_add_prod(a, al, xh, true);
                racc_add_prod(a, al, xl, true);
            }
        }
        racc_tg_reduce(a, t, lid, tg, sgid, lane, nsg);
        if (lid == 0) {
            RAcc s;
            racc_from_tg(s, t);
            r[row] = round_acc_df64(s);
        }
    }
}

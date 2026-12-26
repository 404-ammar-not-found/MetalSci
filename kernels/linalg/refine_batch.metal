// S6: refined batched tiny solves, entirely on the GPU. One thread per system, n <= 8.
//
// THIS FILE IS NOT COMPILED ON ITS OWN. register_refine_batch_kernels()
// (src/ops/linalg/refine_batch.mm) compiles `df64_msl + refine_msl + refine_batch_msl` as
// ONE module. two_sum/two_prod come from kernels/numerics/df64.metal and the four-limb
// expansion accumulator refine_add/refine_product from kernels/linalg/refine.metal, so there
// is exactly one definition of each error-free transform in the repository.
//
// ALGORITHM (per thread, per system, all in registers):
//   1. LU with partial pivoting of the f32 high limb of A (the batched_solve.metal
//      template). Multipliers stay in the strict lower triangle, the pivot ROW chosen
//      at step k is remembered as a value in piv[k] so it can be replayed on later
//      right-hand sides with static-index conditional swaps.
//   2. x0 = LU \ b_hi, carried as THREE f32 limbs (x1 + x2 + x3, ~72 bits).
//   3. Up to `iters` times:
//        r = b - A x     A, b and x all as three limbs; products by two_prod,
//                        accumulated in refine.metal's four-limb expansion and only
//                        rounded to f32 after the subtraction
//        d = LU \ r      f32
//        x += d          three-limb add, renormalised
//      stopping early when ||d|| <= 2^-60 ||x|| (well below f64 resolution) or when
//      the correction fails to halve (stagnation / divergence; that step is NOT
//      applied).
//
// WHY THREE LIMBS. Two f32 limbs carry 48 bits, so a df64 copy of an f64 matrix is
// already wrong by ~2^-48 relative before any arithmetic, and the forward error of
// the refined answer is floored at ~cond * 2^-48 -- about 30x LAPACK's
// cond * 2^-53. Three limbs carry 72 >= 53 bits, so an f64 input (pre-scaled into
// f32's exponent range by a power of two on the host) is represented EXACTLY, and
// the residual is accurate to ~2^-70 of ||A|| ||x||. The refined answer is then
// limited by the final rounding to f64, not by the representation.
//
// Residual terms kept, with p, q the limb indices of A and x (limb k ~ 2^(-24(k-1))):
//   (1,1) (1,2) (2,1)   exact, via two_prod: rounded product AND its remainder
//   (1,3) (3,1) (2,2)   plain f32 product, error ~2^-72 relative
//   p + q >= 5          dropped, magnitude <= 2^-72 relative
//
// ---------------------------------------------------------------------------
// LOAD-BEARING: REQUIRES SAFE MATH, like df64.metal and refine.metal. Under fast
// math every two_sum remainder folds to 0, the residual becomes plain f32 and
// refinement stalls at f32 accuracy. RefineBatchedBeatsF32 (C++) and
// test_refine_batch.py::test_plain_f32_is_much_worse would both fail.
// ---------------------------------------------------------------------------
//
// LAYOUT. Limb planes: A is [3][batch][n][n], b and x are [3][batch][n], plane 0 the
// high limb. pivmin[batch], corr[batch] are outputs (see refine_batch.h).

struct RBDims { uint batch; uint iters; };

// ---- small helpers, every index static after unrolling -------------------------

// Replay the row interchanges recorded during factorisation, then L y = r (unit
// lower), then U x = y. In place on r. piv[k] is the row swapped with k at step k.
template <uint N>
inline void rb_lu_apply(thread const float* a, thread const uint* piv, thread float* r) {
    #pragma unroll
    for (uint k = 0; k < N; ++k) {
        #pragma unroll
        for (uint i = k + 1; i < N; ++i) {
            const bool sw = (i == piv[k]);
            const float t = r[k];
            if (sw) { r[k] = r[i]; r[i] = t; }
        }
    }
    #pragma unroll
    for (uint i = 1; i < N; ++i) {
        float s = r[i];
        #pragma unroll
        for (uint j = 0; j < N; ++j)
            if (j < i) s -= a[i * N + j] * r[j];
        r[i] = s;
    }
    #pragma unroll
    for (int i = int(N) - 1; i >= 0; --i) {
        float s = r[uint(i)];
        #pragma unroll
        for (uint j = 0; j < N; ++j)
            if (j > uint(i)) s -= a[uint(i) * N + j] * r[j];
        r[uint(i)] = s / a[uint(i) * N + uint(i)];
    }
}

// Renormalise a three-limb value so that |x2| <= ulp(x1) and |x3| <= ulp(x2), keeping
// the represented sum exact up to the final two_sum remainder of x3.
inline float3 rb_renorm3(float x1, float x2, float x3) {
    float e1, e2, l;
    const float s = two_sum(x2, x3, e1);
    const float h = two_sum(x1, s, e2);
    const float m = two_sum(e2, e1, l);
    const float h2 = two_sum(h, m, e2);    // m may have exceeded ulp(h) after cancellation
    const float m2 = two_sum(e2, l, e1);
    return float3(h2, m2, e1);
}

// Round a four-limb expansion to the nearest-ish f32 (same renormalisation as the tail
// of refine_residual_df64).
inline float rb_round4(float4 t) {
    float e, f, g;
    const float z = two_sum(t.z, t.w, e);
    const float y = two_sum(t.y, z, f);
    const float h = two_sum(t.x, y, g);
    return h + (g + (f + e));
}

// ---- the kernel body -----------------------------------------------------------

template <uint N>
inline void refine_batch_impl(device const float* A,
                              device const float* B,
                              device float*       X,
                              device float*       pivmin,
                              device float*       corr,
                              constant RBDims&    d,
                              uint sys) {
    const ulong aplane = (ulong)d.batch * N * N;
    const ulong vplane = (ulong)d.batch * N;
    device const float* A1 = A + (ulong)sys * N * N;
    device const float* A2 = A1 + aplane;
    device const float* A3 = A2 + aplane;
    device const float* B1 = B + (ulong)sys * N;
    device const float* B2 = B1 + vplane;
    device const float* B3 = B2 + vplane;

    float a[N * N];
    uint piv[N];
    #pragma unroll
    for (uint i = 0; i < N * N; ++i) a[i] = A1[i];

    // ---- 1. LU with partial pivoting on the high limb (batched_solve.metal) ----
    #pragma unroll
    for (uint k = 0; k < N; ++k) {
        float best = fabs(a[k * N + k]);
        uint p = k;
        #pragma unroll
        for (uint i = k + 1; i < N; ++i) {
            const float v = fabs(a[i * N + k]);
            if (v > best) { best = v; p = i; }
        }
        piv[k] = p;
        // Swap WHOLE rows (multipliers included): standard LAPACK-style getrf, so the
        // recorded interchanges replay in order on every later right-hand side.
        #pragma unroll
        for (uint i = k + 1; i < N; ++i) {
            const bool sw = (i == p);
            #pragma unroll
            for (uint j = 0; j < N; ++j) {
                const float t = a[k * N + j];
                if (sw) { a[k * N + j] = a[i * N + j]; a[i * N + j] = t; }
            }
        }
        const float akk = a[k * N + k];
        #pragma unroll
        for (uint i = k + 1; i < N; ++i) {
            const float f = a[i * N + k] / akk;
            a[i * N + k] = f;
            #pragma unroll
            for (uint j = k + 1; j < N; ++j) a[i * N + j] -= f * a[k * N + j];
        }
    }

    // Singularity/NaN flag, same contract as batched_solve.metal: min|U_kk|/max|U_kk|,
    // or exactly 0 when singular or any input/output is non-finite. `!(u > 0)` is the
    // only test that catches NaN, zero and negative together.
    bool bad = false;
    float umin = INFINITY, umax = 0.0f;
    #pragma unroll
    for (uint k = 0; k < N; ++k) {
        const float u = fabs(a[k * N + k]);
        bad = bad || !(u > 0.0f);
        umin = (u < umin) ? u : umin;
        umax = (u > umax) ? u : umax;
    }

    // ---- 2. f32 solve, start of the three-limb iterate ----
    float x1[N], x2[N], x3[N], r[N];
    #pragma unroll
    for (uint i = 0; i < N; ++i) {
        r[i] = B1[i];
        bad = bad || !isfinite(B1[i]) || !isfinite(B2[i]) || !isfinite(B3[i]);
    }
    rb_lu_apply<N>(a, piv, r);
    #pragma unroll
    for (uint i = 0; i < N; ++i) { x1[i] = r[i]; x2[i] = 0.0f; x3[i] = 0.0f; }

    // ---- 3. refinement ----
    // c is the last measured ||d|| / ||x||. INFINITY means "no refinement evidence"
    // (iters == 0); it is never NaN (see the end).
    float c = INFINITY;
    float dprev = INFINITY;
    for (uint it = 0; it < d.iters; ++it) {
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            float4 acc = float4(B1[i], 0.0f, 0.0f, 0.0f);
            acc = refine_add(acc, B2[i]);
            acc = refine_add(acc, B3[i]);
            float small = 0.0f;
            #pragma unroll
            for (uint j = 0; j < N; ++j) {
                const float h = -A1[i * N + j], m = -A2[i * N + j], l = -A3[i * N + j];
                acc = refine_product(acc, h, x1[j]);
                acc = refine_product(acc, h, x2[j]);
                acc = refine_product(acc, m, x1[j]);
                small += h * x3[j];
                small += l * x1[j];
                small += m * x2[j];
            }
            acc = refine_add(acc, small);
            r[i] = rb_round4(acc);
        }
        rb_lu_apply<N>(a, piv, r);

        float dn = 0.0f, xn = 0.0f;
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            // `!(<=)` so a NaN correction poisons dn instead of being dropped by fmax.
            const float ad = fabs(r[i]);
            dn = !(ad <= dn) ? ad : dn;
            xn = fmax(xn, fabs(x1[i]));
        }
        const float ci = (dn == 0.0f) ? 0.0f : dn / xn;
        if (it > 0 && !(dn <= 0.5f * dprev)) {   // stagnated or diverged: do not apply
            c = ci;
            break;
        }
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            float e, f;
            const float s1 = two_sum(x1[i], r[i], e);
            const float s2 = two_sum(x2[i], e, f);
            const float3 v = rb_renorm3(s1, s2, x3[i] + f);
            x1[i] = v.x; x2[i] = v.y; x3[i] = v.z;
        }
        c = ci;
        dprev = dn;
        if (c <= 0x1p-60f) break;
    }

    #pragma unroll
    for (uint i = 0; i < N; ++i) {
        bad = bad || !isfinite(x1[i]);
        X[(ulong)sys * N + i] = x1[i];
        X[vplane + (ulong)sys * N + i] = x2[i];
        X[2 * vplane + (ulong)sys * N + i] = x3[i];
    }
    pivmin[sys] = (bad || !(umax > 0.0f)) ? 0.0f : (umin / umax);
    corr[sys] = isnan(c) ? INFINITY : c;
}

#define DEFINE_REFINE_BATCH(N)                                                 \
kernel void refine_batch_lu_##N(device const float* A      [[buffer(0)]],      \
                                device const float* B      [[buffer(1)]],      \
                                device float*       X      [[buffer(2)]],      \
                                device float*       pivmin [[buffer(3)]],      \
                                device float*       corr   [[buffer(4)]],      \
                                constant RBDims&    d      [[buffer(5)]],      \
                                uint gid [[thread_position_in_grid]]) {        \
    if (gid >= d.batch) return;                                                \
    refine_batch_impl<N>(A, B, X, pivmin, corr, d, gid);                       \
}

DEFINE_REFINE_BATCH(2)
DEFINE_REFINE_BATCH(3)
DEFINE_REFINE_BATCH(4)
DEFINE_REFINE_BATCH(5)
DEFINE_REFINE_BATCH(6)
DEFINE_REFINE_BATCH(7)
DEFINE_REFINE_BATCH(8)

// Track S: kernels for mixed-precision iterative refinement.
//
// THIS FILE IS NOT COMPILED ON ITS OWN. register_refine_kernels() (src/ops/refine.mm)
// compiles `df64_msl + refine_msl` as ONE module, so the error-free transformations
// (two_sum and two_prod) below are defined in kernels/df64.metal. This is
// deliberate: one definition of the error-free transforms, one regression test for
// them (DF64AddBeatsFloat32), and RefineResidualBeatsF32 here.
//
// ---------------------------------------------------------------------------
// LOAD-BEARING: REQUIRES SAFE MATH, exactly like df64.metal. Under fast math every
// df64 operation folds to plain f32 and the residual silently loses ~24 bits.
// RefineResidualAccuracy would then fail; RefineResidualBeatsF32 asserts that the
// plain-f32 path DOES fail the same bound, so the pair cannot pass vacuously.
// ---------------------------------------------------------------------------

struct RefDims { uint n; };

// Must match kRefineTG in src/ops/refine.mm. Power of two (tree reduction).
#define REFINE_TG 256

// r = b - (A_hi + A_lo) * x, everything df64, one threadgroup per row.
//
//   Ahi, Alo   [n, n] row-major f32 limbs of A (A = Ahi + Alo exactly)
//   x, b, r    [n] df64 as interleaved (hi, lo) float2
//
// df64 input and output, but retain four limbs until AFTER subtracting Ax.
// Two limbs lose ~24 of their 48 bits to cancellation on the refinement cases.
// Cascade each error into the next limb. Only the last addition rounds away
// a remainder. As with df64.metal this assumes no intermediate overflow/underflow.
inline float4 refine_add(float4 a, float v) {
    float e, f, g;
    a.x = two_sum(a.x, v, e);
    a.y = two_sum(a.y, e, f);
    a.z = two_sum(a.z, f, g);
    a.w += g;
    return a;
}

inline float4 refine_product(float4 a, float x, float y) {
    float e;
    float p = two_prod(x, y, e);
    return refine_add(refine_add(a, p), e);
}

kernel void refine_residual_df64(device const float*  Ahi [[buffer(0)]],
                                 device const float*  Alo [[buffer(1)]],
                                 device const float2* x   [[buffer(2)]],
                                 device const float2* b   [[buffer(3)]],
                                 device float2*       r   [[buffer(4)]],
                                 constant RefDims&    d   [[buffer(5)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 part[REFINE_TG];
    const ulong base = (ulong)row * d.n;
    float4 acc = 0.0f;
    for (uint j = tid; j < d.n; j += REFINE_TG) {
        const float h = Ahi[base + j], l = Alo[base + j];
        const float2 v = x[j];
        acc = refine_product(acc, h, v.x);
        acc = refine_product(acc, h, v.y);
        acc = refine_product(acc, l, v.x);
        acc = refine_product(acc, l, v.y);
    }
    part[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = REFINE_TG / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float4 v = part[tid + s];
            float4 t = refine_add(refine_add(part[tid], v.x), v.y);
            part[tid] = refine_add(refine_add(t, v.z), v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float4 t = refine_add(refine_add(-part[0], b[row].x), b[row].y);
        // Renormalize after cancellation; the largest term may no longer be t.x.
        float e, f, g;
        float z = two_sum(t.z, t.w, e);
        float y = two_sum(t.y, z, f);
        float h = two_sum(t.x, y, g);
        float lo;
        float hi = two_sum(h, g + (f + e), lo);
        r[row] = float2(hi, lo);
    }
}

// The same residual in plain f32 (high limbs only), identical access pattern. Exists
// for RefineResidualBeatsF32 -- the "naive method does lose accuracy" companion --
// and as the honest baseline for what df64 buys. Output lo limb is 0.
kernel void refine_residual_f32(device const float*  Ahi [[buffer(0)]],
                                device const float*  Alo [[buffer(1)]],
                                device const float2* x   [[buffer(2)]],
                                device const float2* b   [[buffer(3)]],
                                device float2*       r   [[buffer(4)]],
                                constant RefDims&    d   [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[REFINE_TG];
    const ulong base = (ulong)row * d.n;
    float acc = 0.0f;
    for (uint j = tid; j < d.n; j += REFINE_TG) acc += Ahi[base + j] * x[j].x;
    part[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = REFINE_TG / 2; s > 0; s >>= 1) {
        if (tid < s) part[tid] += part[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) r[row] = float2(b[row].x - part[0], 0.0f);
    (void)Alo;
}

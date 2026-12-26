// Blocked right-looking Cholesky factorisation: A = L·Lᵀ, lower triangular, f32.
//
// At N=4096 on M4 Pro, MPSMatrixDecompositionCholesky takes 620 ms versus
// 45 ms for LAPACK. The blocked implementation uses MPS only for matrix products.
//
// THE STRATEGY. Only the O(NB³) panel work is hand-written; the O(N³) trailing
// update is an MPS GEMM, which is where essentially all the FLOPs are and where the
// GPU actually wins (a rank-256 update at M=4096 measured 3297 GFLOP/s). Per block
// step k:
//
//   1. chol_panel      factor the NB×NB diagonal block   A11 = L11·L11ᵀ
//   2. chol_trsm_right solve for the off-diagonal panel  L21 = A21·L11⁻ᵀ
//   3. (host, MPS)     trailing update                   A22 -= L21·L21ᵀ
//
// Every step of every iteration is encoded into ONE command buffer, so the ~140 us
// driver round trip is paid once for the whole factorisation rather than once per
// block step — the same lesson as docs/features/nn/CHUNKED_TRAINING.md. Correctness
// across steps relies on Metal's intra-command-buffer hazard tracking.
//
// The host fixes NB=64. Larger blocks increase serial work in chol_panel and
// chol_trsm_right. CHOL_NB must match kCholNB in src/ops/linalg/cholesky.mm.
//
// Only the lower triangle is read and written. The strictly upper triangle of the
// result is left exactly as the caller supplied it — callers that want a clean L
// must zero it themselves (chol_zero_upper does this).

#include <metal_stdlib>
using namespace metal;

struct CholDims {
    uint n;    // full matrix order (row stride, elements)
    uint k;    // first row/col of the current block
    uint nb;   // block size for this step (host-chosen; see kCholNB)
    uint m;    // rows below the diagonal block (0 for the last block)
};

constant constexpr uint CHOL_TG = 256;  // threads per threadgroup for the panel kernels

// ---- 1. factor the NB x NB diagonal block, in place, with ONE threadgroup --------
//
// Unblocked right-looking Cholesky on one threadgroup. The column loop is inherently
// sequential (column j needs every column before it), so there is a barrier per
// column. At N=4096 the 64 blocks require 4096 sequential column steps.
// The panel operates directly on device memory.
kernel void chol_panel(device float*       A [[buffer(0)]],
                       constant CholDims&  d [[buffer(1)]],
                       device uint*        status [[buffer(2)]],
                       uint lid [[thread_position_in_threadgroup]]) {
    const uint nb = d.nb, n = d.n;
    device float* A11 = A + (ulong)d.k * n + d.k;

    for (uint j = 0; j < nb; ++j) {
        if (lid == 0) {
            float s = A11[(ulong)j * n + j];
            for (uint p = 0; p < j; ++p) {
                float v = A11[(ulong)j * n + p];
                s -= v * v;
            }
            // !(s > 0) rather than s <= 0: the latter is FALSE for NaN and would let a
            // NaN input through as a successful factorisation. Record the first failing
            // column (LAPACK `info`, 1-based) and substitute a benign pivot so the
            // trailing GEMM cannot fill the matrix with NaN and destroy the evidence.
            if (!(s > 0.0f)) {
                if (status[0] == 0u) status[0] = d.k + j + 1u;
                s = 1.0f;
            }
            A11[(ulong)j * n + j] = sqrt(s);
        }
        threadgroup_barrier(mem_flags::mem_device);

        const float djj = A11[(ulong)j * n + j];
        for (uint i = j + 1 + lid; i < nb; i += CHOL_TG) {
            float s = A11[(ulong)i * n + j];
            for (uint p = 0; p < j; ++p)
                s -= A11[(ulong)i * n + p] * A11[(ulong)j * n + p];
            A11[(ulong)i * n + j] = s / djj;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ---- 2. off-diagonal panel: solve L21 · L11^T = A21 for L21 ----------------------
//
// One thread per row of A21, so the m rows are fully independent — this is where the
// panel-phase parallelism lives (m is up to N-NB). Full blocks stage L11 once
// per threadgroup to share the triangular factor across rows.
constant constexpr uint CHOL_NB = 64;   // fast-path block width; matches kCholNB

kernel void chol_trsm_right(device float*      A [[buffer(0)]],
                            constant CholDims& d [[buffer(1)]],
                            uint gid [[thread_position_in_grid]],
                            uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float L11[CHOL_NB * CHOL_NB];
    const uint nb = d.nb, n = d.n;
    device const float* src = A + (ulong)d.k * n + d.k;

    // L11 is read by every one of the m rows, so stage it once per threadgroup.
    if (nb == CHOL_NB) {
        for (uint idx = lid; idx < CHOL_NB * CHOL_NB; idx += CHOL_TG) {
            uint i = idx / CHOL_NB, j = idx % CHOL_NB;
            L11[idx] = (i >= j) ? src[(ulong)i * n + j] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid >= d.m) return;
    device float* row = A + (ulong)(d.k + nb + gid) * n + d.k;

    // Keep one row local across the substitution. A constant width and unrolled
    // loops allow static indexing of r[p] and avoid repeated device loads.
    if (nb == CHOL_NB) {
        float r[CHOL_NB];
        #pragma unroll
        for (uint j = 0; j < CHOL_NB; ++j) r[j] = row[j];

        // One accumulator preserves the order of the dependent FMA chain.
        #pragma unroll
        for (uint j = 0; j < CHOL_NB; ++j) {
            float s = r[j];
            #pragma unroll
            for (uint p = 0; p < CHOL_NB; ++p)
                if (p < j) s -= r[p] * L11[j * CHOL_NB + p];
            r[j] = s / L11[j * CHOL_NB + j];
        }

        #pragma unroll
        for (uint j = 0; j < CHOL_NB; ++j) row[j] = r[j];
        return;
    }

    // Ragged final block (nb < CHOL_NB): scalar fallback straight out of device
    // memory. It runs once per factorisation on at most CHOL_NB-1 columns.
    for (uint j = 0; j < nb; ++j) {
        float s = row[j];
        for (uint p = 0; p < j; ++p) s -= row[p] * src[(ulong)j * n + p];
        row[j] = s / src[(ulong)j * n + j];
    }
}

// Chunked substitution keeps CHOL_CH columns live at once. This trades lower
// register pressure for repeated loads of solved columns from the same row.
constant constexpr uint CHOL_CH = 16;

kernel void chol_trsm_right_chunked(device float*      A [[buffer(0)]],
                                    constant CholDims& d [[buffer(1)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float L11[CHOL_NB * CHOL_NB];
    const uint nb = d.nb, n = d.n;
    device const float* src = A + (ulong)d.k * n + d.k;

    if (nb == CHOL_NB) {
        for (uint idx = lid; idx < CHOL_NB * CHOL_NB; idx += CHOL_TG) {
            uint i = idx / CHOL_NB, j = idx % CHOL_NB;
            L11[idx] = (i >= j) ? src[(ulong)i * n + j] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid >= d.m) return;
    device float* row = A + (ulong)(d.k + nb + gid) * n + d.k;

    if (nb != CHOL_NB) {
        for (uint j = 0; j < nb; ++j) {
            float s = row[j];
            for (uint p = 0; p < j; ++p) s -= row[p] * src[(ulong)j * n + p];
            row[j] = s / src[(ulong)j * n + j];
        }
        return;
    }

    #pragma unroll
    for (uint jb = 0; jb < CHOL_NB; jb += CHOL_CH) {
        float r[CHOL_CH];
        #pragma unroll
        for (uint t = 0; t < CHOL_CH; ++t) r[t] = row[jb + t];

        #pragma unroll
        for (uint t = 0; t < CHOL_CH; ++t) {
            const uint j = jb + t;
            float s = r[t];
            for (uint p = 0; p < jb; ++p) s -= row[p] * L11[j * CHOL_NB + p];
            #pragma unroll
            for (uint u = 0; u < CHOL_CH; ++u)
                if (u < t) s -= r[u] * L11[j * CHOL_NB + jb + u];
            r[t] = s / L11[j * CHOL_NB + j];
        }

        #pragma unroll
        for (uint t = 0; t < CHOL_CH; ++t) row[jb + t] = r[t];
    }
}

// ---- 2c. invert the diagonal block, so the panel solve becomes a GEMM -----------
//
// Form L11^-1 once per block and compute L21 = A21 * (L11^-1)^T with MPS.
// Explicit inversion can reduce stability. CholeskyMatchesLapack checks
// the residual on the test matrices, not an arbitrary ill-conditioned input.
//
// One thread per COLUMN of the inverse: column j is the solution of L*x = e_j, found
// by forward substitution. Columns are independent.
kernel void chol_invert_panel(device const float* A    [[buffer(0)]],
                              device float*       Linv [[buffer(1)]],
                              constant CholDims&  d    [[buffer(2)]],
                              uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float L[CHOL_NB * CHOL_NB];
    const uint nb = d.nb, n = d.n;
    device const float* src = A + (ulong)d.k * n + d.k;

    for (uint idx = lid; idx < nb * nb; idx += CHOL_TG) {
        uint i = idx / nb, j = idx % nb;
        L[idx] = (i >= j) ? src[(ulong)i * n + j] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero the whole tile first: the strict upper triangle of Linv must be 0 for the
    // GEMM that consumes it to be correct.
    for (uint idx = lid; idx < nb * nb; idx += CHOL_TG) Linv[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_device);

    if (lid >= nb) return;
    const uint j = lid;
    // x = L^-1 e_j : x[i] = 0 for i<j, then forward substitution.
    for (uint i = j; i < nb; ++i) {
        float s = (i == j) ? 1.0f : 0.0f;
        for (uint p = j; p < i; ++p) s -= L[i * nb + p] * Linv[p * nb + j];
        Linv[i * nb + j] = s / L[i * nb + i];
    }
}

// out[m, nb] -> A[k+nb.., k..], copying the GEMM result back into the matrix.
kernel void chol_copy_panel(device const float* src [[buffer(0)]],
                            device float*       A   [[buffer(1)]],
                            constant CholDims&  d   [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint nb = d.nb, n = d.n;
    if (gid >= d.m * nb) return;
    const uint i = gid / nb, j = gid % nb;
    A[(ulong)(d.k + nb + i) * n + d.k + j] = src[gid];
}

// ---- zero the strictly upper triangle, so the result is a clean L ---------------
kernel void chol_zero_upper(device float*      A [[buffer(0)]],
                            constant CholDims& d [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint n = d.n;
    if (gid >= n * n) return;
    uint i = gid / n, j = gid % n;
    if (j > i) A[gid] = 0.0f;
}

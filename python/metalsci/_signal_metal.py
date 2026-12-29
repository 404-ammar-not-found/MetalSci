"""One threadgroup per row. Imported only by Metal spectral plans."""

from functools import cache

import mlx.core as mx


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="metalsci_spectral",
        input_names=["samples", "weights", "basis", "cutoff"],
        output_names=["clean", "peaks"],
        compile_options={"math_mode": "safe"},
        source=r"""
        // Each SIMD group contributes one partial; SIMD group zero finishes.
        constexpr uint groups = THREADS / 32;
        threadgroup float row[N];
        threadgroup float partial[groups];
        threadgroup float coeff[D + 1];
        uint lane = thread_index_in_threadgroup;
        size_t base = size_t(threadgroup_position_in_grid.x) * N;
        constexpr uint half_w = W / 2;
        for (uint i = lane; i < N; i += THREADS) {
            uint start = min(max(i, half_w) - half_w, uint(N - W));
            uint tap = (i - start) * W;
            // The projector reproduces constants. Dot differences to avoid
            // manufacturing edge peaks from rounded row sums on a flat line.
            // All interpolated points in the same window share the anchor
            // so order-zero edge plateaus remain exactly tied.
            float center = samples[base + start + half_w];
            float value = 0.0f;
            for (uint j = 0; j < W; ++j)
                value = fma(samples[base + start + j] - center, weights[tap + j], value);
            row[i] = center + value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float anchor = row[0];
        // Constant term first, then dot the centered signal with each
        // nonconstant orthogonal polynomial. No normal equations.
        for (uint k = 0; k <= D; ++k) {
            float sum = 0.0f;
            for (uint i = lane; i < N; i += THREADS) {
                float v = row[i] - anchor;
                sum += k == 0 ? v : (v - coeff[0]) * basis[i * D + k - 1];
            }
            float subtotal = simd_sum(sum);
            if (lane % 32 == 0) partial[lane / 32] = subtotal;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 32) {
                float total = simd_sum(lane < groups ? partial[lane] : 0.0f);
                if (lane == 0) coeff[k] = k == 0 ? total / float(N) : total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = lane; i < N; i += THREADS) {
            float fit = 0.0f;
            for (uint k = 0; k < D; ++k)
                fit = fma(basis[i * D + k], coeff[k + 1], fit);
            row[i] = ((row[i] - anchor) - coeff[0]) - fit;
            clean[base + i] = row[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < N; i += THREADS) {
            peaks[base + i] = i > 0 && i + 1 < N && row[i] >= cutoff[0]
                && row[i] > row[i - 1] && row[i] > row[i + 1];
        }
        """,
    )


def preprocess(y, weights, basis, height):
    n = y.shape[-1]
    threads = min(256, (n + 31) // 32 * 32)
    degree = basis.shape[1] if basis is not None else 0
    return tuple(
        _kernel()(
            inputs=[
                y,
                weights,
                basis if degree else weights,
                mx.array([height]),
            ],
            template=[
                ("N", n),
                ("W", weights.shape[0]),
                ("D", degree),
                ("THREADS", threads),
            ],
            grid=(threads * (y.size // n), 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[y.shape, y.shape],
            output_dtypes=[mx.float32, mx.bool_],
            stream=mx.gpu,
        )
    )

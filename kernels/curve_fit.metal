#include <metal_stdlib>
using namespace metal;

// Shared by the native dispatcher and MLX. One 32-lane SIMD group per fit.
// Parameters: Gaussian (height, center, sigma, offset), decay (height, tau, offset).
inline float4 fit_basis(float x, float4 p, bool gaussian) {
    float z = gaussian ? (x - p.y) / p.z : x / p.y;
    float v = exp(gaussian ? -0.5f*z*z : -z);
    return gaussian ? float4(v, p.x*v*z/p.z, p.x*v*z*z/p.z, 1)
                    : float4(v, p.x*v*z/p.y, 1, 0);
}

// Cholesky on a column-normalized normal matrix. Check rank *before* damping:
// a large lambda must not turn an unidentifiable fit into a successful one.
inline bool fit_solve(thread const float4* h, float4 g, float lambda,
                      uint n, thread float4& step) {
    float4 l[4];
    for (uint i = 0; i < n; ++i) {
        for (uint j = 0; j <= i; ++j) {
            float a = h[i][j] + (i == j ? lambda : 0.0f);
            for (uint k = 0; k < j; ++k) a -= l[i][k]*l[j][k];
            if (i == j && !(a > 1e-6f)) return false;
            l[i][j] = i == j ? sqrt(a) : a/l[j][j];
        }
        for (uint j = 0; j < i; ++j) g[i] -= l[i][j]*g[j];
        g[i] /= l[i][i];
    }
    for (int i = int(n)-1; i >= 0; --i) {
        for (uint j = i+1; j < n; ++j) g[i] -= l[j][i]*step[j];
        step[i] = g[i]/l[i][i];
    }
    return true;
}

// MLX may bind small arrays in constant rather than device address space.
template <typename X, typename Y, typename P>
inline void fit_curve(X x, Y y, P initial, device float* params,
                      device float* rss, device int* status, device int* iterations,
                      uint row, uint lane, uint samples, uint n, uint limit) {
    bool gaussian = n == 4;
    uint width = gaussian ? 2 : 1;
    uint base = row*n;
    y += row*samples;
    float4 p = 0;
    for (uint j = 0; j < n; ++j) p[j] = initial[base+j];
    float lambda = 1e-3f, cost = INFINITY;
    int code = 1, attempts = 0;
    if (!all(isfinite(p)) || !(p[width] > 0)) code = 2;
    float lo = INFINITY, hi = -INFINITY;
    bool valid = true;
    for (uint i = lane; i < samples; i += 32) {
        valid = valid && isfinite(x[i]) && isfinite(y[i]);
        lo = min(lo, y[i]); hi = max(hi, y[i]);
    }
    if (!simd_all(valid)) code = 2;
    if (code == 1 && simd_min(lo) == simd_max(hi)) code = 3;
    while (code == 1) {
        float4 h[4] = {}, g = 0;
        float sum = 0;
        for (uint i = lane; i < samples; i += 32) {
            float4 j = fit_basis(x[i], p, gaussian);
            float r = y[i] - (p.x*j.x + p[n-1]);
            sum += r*r;
            g += j*r;
            for (uint k = 0; k < n; ++k) h[k] += j[k]*j;
        }
        cost = simd_sum(sum);
        if (!isfinite(cost)) { code = 2; break; }
        g = simd_sum(g);
        float4 scale = 1;
        for (uint k = 0; k < n; ++k) {
            h[k] = simd_sum(h[k]);
            scale[k] = sqrt(h[k][k]);
        }
        if (!all(isfinite(scale)) || !all(scale > 0)) { code = 3; break; }
        g /= scale;
        for (uint k = 0; k < n; ++k) h[k] = (h[k]/scale[k])/scale;
        float4 step = 0;
        if (!fit_solve(h, g, 0, n, step)) { code = 3; break; }
        // Use the undamped step for termination, never an artificially tiny
        // damped step after a string of rejected proposals.
        float4 delta = abs(step/scale);
        float4 units = abs(p);
        units[n-1] = max(units[n-1], abs(p.x));
        // Test the correction before rounding p + delta, independent of origin.
        if (gaussian) units.y = p.z;
        bool4 small = delta <= 2e-5f*units;
        if (all(small)) { code = 0; break; }
        // Only the center remains out of tolerance, but it cannot move.
        if (gaussian && all(small.xzw) && p.y + step.y/scale.y == p.y) {
            code = 4; break;
        }
        if (attempts >= int(limit)) break;
        bool accepted = false;
        while (attempts < int(limit) && lambda <= 1e6f) {
            ++attempts;
            if (!fit_solve(h, g, lambda, n, step)) break;
            float4 q = p + step/scale;
            if (all(isfinite(q)) && q[width] > 0) {
                // Accumulate the improvement directly: two separately rounded
                // RSS totals can be equal near a noisy least-squares minimum.
                float improvement = 0;
                for (uint i = lane; i < samples; i += 32) {
                    float z = gaussian ? (x[i]-p.y)/p.z : x[i]/p.y;
                    float v = exp(gaussian ? -0.5f*z*z : -z);
                    float old_r = y[i] - (p.x*v + p[n-1]);
                    // Compute change of exponent without subtracting two
                    // nearly equal values, then use expm1 for small changes.
                    float dz = gaussian ? ((p.y-q.y) + z*(p.z-q.z))/q.z
                                        : z*(p.y-q.y)/q.y;
                    float de = gaussian ? -dz*(z + 0.5f*dz) : -dz;
                    // Metal has no expm1. Degree 5 suffices for |de| < 1/16.
                    float em1 = de*(1 + de*(0.5f + de*(1.0f/6 + de*(1.0f/24 + de/120))));
                    float change = abs(de) < 0.0625f ? v*((q.x-p.x) + q.x*em1)
                        : q.x*fit_basis(x[i], q, gaussian).x - p.x*v;
                    change += q[n-1] - p[n-1];
                    improvement += change*(2*old_r - change);
                }
                if (simd_sum(improvement) > 0) {
                    p = q; lambda = max(lambda*0.25f, 1e-7f);
                    accepted = true;
                    break;
                }
            }
            lambda *= 10;
        }
        if (!accepted) { if (attempts < int(limit)) code = 4; break; }
    }
    if (lane == 0) {
        for (uint j = 0; j < n; ++j) params[base+j] = p[j];
        rss[row] = cost; status[row] = code; iterations[row] = attempts;
    }
}

#ifndef METALSCI_MLX
kernel void curve_fit_f32(device const float* x [[buffer(0)]],
                          device const float* y [[buffer(1)]],
                          device const float* initial [[buffer(2)]],
                          device float* params [[buffer(3)]],
                          device float* rss [[buffer(4)]],
                          device int* status [[buffer(5)]],
                          device int* iterations [[buffer(6)]],
                          constant uint* dims [[buffer(7)]],
                          uint tid [[thread_position_in_grid]]) {
    fit_curve(x, y, initial, params, rss, status, iterations,
              tid/32, tid%32, dims[0], dims[1], dims[2]);
}
#endif

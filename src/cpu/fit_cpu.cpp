// Native CPU backend for the Metal curve fitter (kernels/curve_fit.metal).
//
// Same model, same starts, same Levenberg-Marquardt schedule, same termination
// and status codes as the Metal kernel; only the arithmetic engine differs:
//   * rows run in parallel (GCD dispatch_apply, or a fixed std::thread pool),
//   * each row is processed as contiguous sample vectors, exponentials go
//     through Accelerate vForce (vvexpf / vvexp) or libm, and the 15 normal
//     equation reductions are one fused, NEON-vectorised pass.
// The standalone benchmark additionally exposes thread count and libm controls.
//
// Reductions use `#pragma clang fp reassociate(on)` *only* inside
// accumulate() and reduce_sum(); elementwise model code keeps strict IEEE semantics. Metal's
// SIMD-group reductions are also reassociated, so neither side is bitwise
// reproducible against the other; fit quality is compared, not bits.
#ifndef FIT_CPU_BENCHMARK
#include "metalsci/capi/metal_capi_curve_fit.h"
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

namespace {

inline void vexp(float* out, const float* in, int n, bool vforce) {
    if (vforce) { vvexpf(out, in, &n); return; }
    for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
}
inline void vexp(double* out, const double* in, int n, bool vforce) {
    if (vforce) { vvexp(out, in, &n); return; }
    for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
}

template <typename T>
struct Scratch {
    std::vector<T> z, arg, v, j1, j2, r, aux, aux2;
    void resize(size_t n) {
        for (auto* a : {&z, &arg, &v, &j1, &j2, &r, &aux, &aux2}) a->resize(n);
    }
};

// Normal-equation sums. j0 = v, j3 = 1 (Gaussian) / j2 = 1 (decay).
template <typename T>
struct Sums { T h[4][4]; T g[4]; T cost; };

#pragma clang fp reassociate(on)
template <typename T>
Sums<T> accumulate(const T* v, const T* j1, const T* j2, const T* r, int m, bool gaussian) {
    T s00 = 0, s01 = 0, s02 = 0, s0 = 0, s11 = 0, s12 = 0, s1 = 0, s22 = 0, s2 = 0,
      g0 = 0, g1 = 0, g2 = 0, gr = 0, c = 0;
    for (int i = 0; i < m; ++i) {
        T a = v[i], b = j1[i], d = gaussian ? j2[i] : T(0), e = r[i];
        s00 += a*a; s01 += a*b; s02 += a*d; s0 += a;
        s11 += b*b; s12 += b*d; s1 += b; s22 += d*d; s2 += d;
        g0 += a*e; g1 += b*e; g2 += d*e; gr += e; c += e*e;
    }
    Sums<T> s{};
    s.cost = c;
    if (gaussian) {
        T H[4][4] = {{s00, s01, s02, s0}, {s01, s11, s12, s1},
                     {s02, s12, s22, s2}, {s0, s1, s2, T(m)}};
        for (int i = 0; i < 4; ++i) std::copy_n(H[i], 4, s.h[i]);
        s.g[0] = g0; s.g[1] = g1; s.g[2] = g2; s.g[3] = gr;
    } else {
        T H[3][3] = {{s00, s01, s0}, {s01, s11, s1}, {s0, s1, T(m)}};
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) s.h[i][j] = H[i][j];
        s.g[0] = g0; s.g[1] = g1; s.g[2] = gr;
    }
    return s;
}

template <typename T>
T reduce_sum(const T* a, int m) {
    T s = 0;
    for (int i = 0; i < m; ++i) s += a[i];
    return s;
}
#pragma clang fp reassociate(off)

// Identical to fit_solve in the kernel: rank check before damping.
template <typename T>
bool solve(const T (&h)[4][4], const T* gin, T lambda, int n, T* step) {
    T l[4][4] = {}, g[4];
    for (int i = 0; i < n; ++i) g[i] = gin[i];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            T a = h[i][j] + (i == j ? lambda : T(0));
            for (int k = 0; k < j; ++k) a -= l[i][k]*l[j][k];
            if (i == j && !(a > T(1e-6))) return false;
            l[i][j] = i == j ? std::sqrt(a) : a/l[j][j];
        }
        for (int j = 0; j < i; ++j) g[i] -= l[i][j]*g[j];
        g[i] /= l[i][i];
    }
    for (int i = n-1; i >= 0; --i) {
        for (int j = i+1; j < n; ++j) g[i] -= l[j][i]*step[j];
        step[i] = g[i]/l[i][i];
    }
    return true;
}

template <typename T>
void fit_row(const T* x, const T* y, const T* init, T* out, T* rss, int32_t* status,
             int32_t* iterations, int m, int n, int limit, bool vforce, Scratch<T>& s) {
    const bool gaussian = n == 4;
    const int width = gaussian ? 2 : 1;
    T p[4] = {0, 0, 0, 0};
    for (int j = 0; j < n; ++j) p[j] = init[j];
    T lambda = T(1e-3), cost = INFINITY;
    int code = 1, attempts = 0;
    for (int j = 0; j < n; ++j) if (!std::isfinite(p[j])) code = 2;
    if (!(p[width] > 0)) code = 2;
    T lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < m; ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) code = 2;
        lo = std::min(lo, y[i]); hi = std::max(hi, y[i]);
    }
    if (code == 1 && lo == hi) code = 3;
    T *z = s.z.data(), *arg = s.arg.data(), *v = s.v.data(), *j1 = s.j1.data(),
      *j2 = s.j2.data(), *r = s.r.data(), *aux = s.aux.data(), *aux2 = s.aux2.data();
    while (code == 1) {
        const T A = p[0], c = p[1], w = p[2], off = p[n-1];
        if (gaussian) {
            for (int i = 0; i < m; ++i) { z[i] = (x[i]-c)/w; arg[i] = T(-0.5)*z[i]*z[i]; }
        } else {
            for (int i = 0; i < m; ++i) { z[i] = x[i]/c; arg[i] = -z[i]; }
        }
        vexp(v, arg, m, vforce);
        const T den = gaussian ? w : c;
        for (int i = 0; i < m; ++i) {
            T av = A*v[i];
            j1[i] = av*z[i]/den;
            j2[i] = av*z[i]*z[i]/den;  // only used for the Gaussian
            r[i] = y[i] - (av + off);
        }
        Sums<T> S = accumulate(v, j1, j2, r, m, gaussian);
        cost = S.cost;
        if (!std::isfinite(cost)) { code = 2; break; }
        T scale[4], g[4], h[4][4] = {};
        bool ok = true;
        for (int k = 0; k < n; ++k) {
            scale[k] = std::sqrt(S.h[k][k]);
            ok = ok && std::isfinite(scale[k]) && scale[k] > 0;
        }
        if (!ok) { code = 3; break; }
        for (int k = 0; k < n; ++k) {
            g[k] = S.g[k]/scale[k];
            for (int l = 0; l < n; ++l) h[k][l] = (S.h[k][l]/scale[k])/scale[l];
        }
        T step[4] = {0, 0, 0, 0};
        if (!solve(h, g, T(0), n, step)) { code = 3; break; }
        T units[4];
        for (int k = 0; k < n; ++k) units[k] = std::fabs(p[k]);
        units[n-1] = std::max(units[n-1], std::fabs(p[0]));
        // Test the correction before rounding p + delta, independent of origin.
        if (gaussian) units[1] = p[2];
        bool small[4] = {true, true, true, true};
        for (int k = 0; k < n; ++k) small[k] = std::fabs(step[k]/scale[k]) <= T(2e-5)*units[k];
        if (small[0] && small[2] && small[3]) {
            if (small[1]) { code = 0; break; }
            // Only the center remains out of tolerance, but it cannot move.
            if (gaussian && p[1] + step[1]/scale[1] == p[1]) { code = 4; break; }
        }
        if (attempts >= limit) break;
        bool accepted = false;
        while (attempts < limit && lambda <= T(1e6)) {
            ++attempts;
            if (!solve(h, g, lambda, n, step)) break;
            T q[4] = {0, 0, 0, 0};
            bool finite = true;
            for (int k = 0; k < n; ++k) { q[k] = p[k] + step[k]/scale[k]; finite = finite && std::isfinite(q[k]); }
            if (finite && q[width] > 0) {
                // Same cancellation-free improvement as the kernel:
                // sum change*(2 r - change), change = q-model - p-model.
                const T dA = q[0]-p[0], dOff = q[n-1]-p[n-1], qA = q[0];
                bool large = false;
                for (int i = 0; i < m; ++i) {
                    T dz = gaussian ? ((p[1]-q[1]) + z[i]*(p[2]-q[2]))/q[2]
                                    : z[i]*(p[1]-q[1])/q[1];
                    T de = gaussian ? -dz*(z[i] + T(0.5)*dz) : -dz;
                    aux[i] = de;
                    large |= !(std::fabs(de) < T(0.0625));
                }
                if (large) {  // exact q-model exponentials, as fit_basis(x, q)
                    if (gaussian) {
                        for (int i = 0; i < m; ++i) { T zq = (x[i]-q[1])/q[2]; aux2[i] = T(-0.5)*zq*zq; }
                    } else {
                        for (int i = 0; i < m; ++i) aux2[i] = -(x[i]/q[1]);
                    }
                    vexp(aux2, aux2, m, vforce);
                }
                for (int i = 0; i < m; ++i) {
                    T de = aux[i];
                    T em1 = de*(1 + de*(T(0.5) + de*(T(1.0)/6 + de*(T(1.0)/24 + de/120))));
                    T change = std::fabs(de) < T(0.0625) ? v[i]*(dA + qA*em1)
                                                         : qA*aux2[i] - p[0]*v[i];
                    change += dOff;
                    aux[i] = change*(2*r[i] - change);
                }
                if (reduce_sum(aux, m) > 0) {
                    for (int k = 0; k < n; ++k) p[k] = q[k];
                    lambda = std::max(lambda*T(0.25), T(1e-7));
                    accepted = true;
                    break;
                }
            }
            lambda *= 10;
        }
        if (!accepted) { if (attempts < limit) code = 4; break; }
    }
    for (int j = 0; j < n; ++j) out[j] = p[j];
    *rss = cost; *status = code; *iterations = attempts;
}

template <typename T>
int run(const T* x, const T* y, const T* init, T* params, T* rss, int32_t* status,
        int32_t* iterations, int64_t batch, int64_t samples, int n, int limit,
        int threads, int exp_mode) {
    try {
        if (!x || !y || !init || !params || !rss || !status || !iterations ||
            batch < 1 || samples < n || (n != 3 && n != 4) || limit < 1 || limit > 256 ||
            samples > (1 << 30) || batch > INT32_MAX / samples) return 1;
        const bool vforce = exp_mode == 0;
        const int m = int(samples);
        constexpr int64_t kChunk = 64;  // rows per task; amortises scheduling
        const int64_t chunks = (batch + kChunk - 1)/kChunk;
        auto work = [&](int64_t chunk, Scratch<T>& s) {
            int64_t end = std::min(batch, (chunk+1)*kChunk);
            for (int64_t row = chunk*kChunk; row < end; ++row)
                fit_row(x, y + row*samples, init + row*n, params + row*n, rss + row,
                        status + row, iterations + row, m, n, limit, vforce, s);
        };
        if (threads == 1 || chunks == 1) {
            Scratch<T> s; s.resize(m);
            for (int64_t c = 0; c < chunks; ++c) work(c, s);
        } else if (threads <= 0) {
            // Never unwind across a dispatch boundary or retain large TLS buffers.
            std::atomic<bool> failed{false};
            auto* error = &failed;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(size_t(chunks), q, ^(size_t c) {
                try {
                    Scratch<T> s; s.resize(m);
                    work(int64_t(c), s);
                } catch (...) { error->store(true); }
            });
            if (failed.load()) return 2;
#ifdef FIT_CPU_BENCHMARK
        } else {
            std::atomic<int64_t> next{0};
            std::vector<std::thread> pool;
            for (int t = 0; t < threads; ++t)
                pool.emplace_back([&] {
                    Scratch<T> s; s.resize(m);
                    for (int64_t c; (c = next.fetch_add(1)) < chunks;) work(c, s);
                });
            for (auto& t : pool) t.join();
#endif
        }
        return 0;
    } catch (const std::exception&) {
        return 2;
    } catch (...) {
        return 3;
    }
}

}  // namespace

extern "C" {
#ifndef FIT_CPU_BENCHMARK
int metal_cpu_curve_fit_f32(const float* x, const float* y, const float* init, float* params,
                            float* rss, int32_t* status, int32_t* iterations, int64_t batch,
                            int64_t samples, int n, int limit) {
    return run(x, y, init, params, rss, status, iterations, batch, samples, n, limit, 0, 0);
}
int metal_cpu_curve_fit_f64(const double* x, const double* y, const double* init, double* params,
                            double* rss, int32_t* status, int32_t* iterations, int64_t batch,
                            int64_t samples, int n, int limit) {
    return run(x, y, init, params, rss, status, iterations, batch, samples, n, limit, 0, 0);
}
#else
// threads: 1 serial, 0 GCD dispatch_apply, k>1 std::thread pool of k.
// exp_mode: 0 vForce, 1 libm. Returns 0 on success.
int fit_cpu_f32(const float* x, const float* y, const float* init, float* params,
                float* rss, int32_t* status, int32_t* iterations, int64_t batch,
                int64_t samples, int n, int limit, int threads, int exp_mode) {
    return run(x, y, init, params, rss, status, iterations, batch, samples, n, limit,
               threads, exp_mode);
}
int fit_cpu_f64(const double* x, const double* y, const double* init, double* params,
                double* rss, int32_t* status, int32_t* iterations, int64_t batch,
                int64_t samples, int n, int limit, int threads, int exp_mode) {
    return run(x, y, init, params, rss, status, iterations, batch, samples, n, limit,
               threads, exp_mode);
}
#endif
}

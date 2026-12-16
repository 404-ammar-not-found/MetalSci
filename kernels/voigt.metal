// Area-normalized Voigt profile and its analytic parameter derivatives, f32.
//
// This file is a header-like fragment: it defines helpers and
//
//   inline float voigt(float delta, float sigma, float gamma,
//                      thread float& dcenter, thread float& dsigma,
//                      thread float& dgamma);
//
// and NO kernel entry point. It is concatenated in front of a fit kernel.
// All helper names are prefixed `voigt_` / `VOIGT_` to avoid collisions.
//
//   V(delta; sigma, gamma) = Re w(z) / (sigma*sqrt(2*pi)),
//   z = (delta + i*gamma) / (sigma*sqrt(2)),  delta = x - center,
//
// which equals scipy.special.voigt_profile(delta, sigma, gamma) for sigma, gamma >= 0.
// Outputs: dcenter = dV/dcenter = -dV/ddelta, dsigma = dV/dsigma, dgamma = dV/dgamma.
//
// Faddeeva function w(z), Im z >= 0, two regions:
//  * |z| < 5 and Im z < 2: Weideman (1994) rational approximation, N = 24,
//    L = sqrt(N/sqrt(2)):
//      w = 2 p(Z)/u^2 + 1/(sqrt(pi) u),  u = L - i z,  Z = (L + i z)/u.
//    f64 truncation error <= 8e-11 abs (far below f32 rounding). w' is obtained by
//    differentiating the rational form (not via w' = -2 z w + 2i/sqrt(pi)), so it
//    carries no extra cancellation.
//  * otherwise: Laplace continued fraction, 20 levels (f64 rel. error of w <= 2e-9,
//    of w + z w' <= 7e-8 at the worst corner Im z = 2, |Re z| ~ 0). The Im z >= 2
//    part keeps w + z w' (~1/z^3, needed for dsigma) out of the cancelling Weideman form.
//      w = (i/sqrt(pi)) / (z - T),  T = (1/2)/(z - T2),  T2 = 1/(z - 3/2/(z - ...)),
//    plus the exponentially small exp(-z^2) term when Im z < 1 (needed for relative
//    accuracy of Re w near the real axis, e.g. the Gaussian tail when gamma ~ 0).
//    w' = -2 T w and w + z w' = -2 T T2 w are formed from the CF directly; the
//    textbook identities cancel catastrophically for large |z|.
//
// d/dsigma uses g = w + z w' = -w''/2 (heat equation dV/dsigma = sigma d2V/ddelta2):
//   dV/dsigma = -Re(w + z w') / (sigma * s * sqrt(pi)),  s = sigma*sqrt(2).
//
// Conventions outside sigma, gamma > 0 (deliberately NOT scipy's analytic continuation):
//  * sigma < 0 -> |sigma| (V even in sigma; dsigma sign-flipped). Smooth through 0.
//  * gamma < 0 -> |gamma| (V even in gamma; dgamma sign-flipped). Kink at 0.
//  * sigma <= 1e-4*gamma (incl. sigma == 0) -> Lorentzian + (sigma^2/2) L'' with
//    dsigma = sigma L'' (error <= ~1e-8 relative); avoids f32 underflow of w'.
//  * sigma == gamma == 0 -> delta function: +inf at delta == 0, else 0; derivatives 0.
// Requires safe math (no fast-math reassociation); uses only explicit operations.

#include <metal_stdlib>
using namespace metal;

constant constexpr float VOIGT_SQRT2      = 1.41421356237309505f;
constant constexpr float VOIGT_INV_SQRTPI = 0.564189583547756287f;  // 1/sqrt(pi)
constant constexpr float VOIGT_INV_PI     = 0.318309886183790672f;
constant constexpr float VOIGT_WEID_L     = 4.119534287814235f;     // sqrt(24/sqrt(2))

// Weideman N=24 coefficients a_0..a_23, highest power first (np.polyval order).
constant constexpr float VOIGT_WEID_A[24] = {
    -1.513746536e-10f,  4.904820374e-09f,  1.331045354e-09f, -3.008282355e-08f,
    -1.912225884e-08f,  1.873834345e-07f,  2.568264134e-07f, -1.085647580e-06f,
    -3.038893184e-06f,  4.139461724e-06f,  3.047106608e-05f,  2.433141546e-05f,
    -2.074843151e-04f, -7.816642996e-04f, -4.936426901e-04f,  6.215006363e-03f,
     3.372336686e-02f,  1.083872348e-01f,  2.654963960e-01f,  5.361139536e-01f,
     9.257087139e-01f,  1.394819673e+00f,  1.856286499e+00f,  2.197858937e+00f};

inline float2 voigt_cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Error-free sum: a + b = s + err exactly (requires safe math).
inline float voigt_two_sum(float a, float b, thread float& err) {
    const float s = a + b, bb = s - a;
    err = (a - (s - bb)) + (b - bb);
    return s;
}

// Smith's algorithm: a / b without overflowing |b|^2 for large |b|.
inline float2 voigt_cdiv(float2 a, float2 b) {
    if (fabs(b.x) >= fabs(b.y)) {
        float r = b.y / b.x, d = b.x + b.y * r;
        return float2((a.x + a.y * r) / d, (a.y - a.x * r) / d);
    } else {
        float r = b.x / b.y, d = b.x * r + b.y;
        return float2((a.x * r + a.y) / d, (a.y * r - a.x) / d);
    }
}

// w(z), w'(z) and g = w + z w' for z = (x, y), y >= 0.
inline void voigt_faddeeva(float x, float y, thread float2& w, thread float2& dw,
                           thread float2& g) {
    const float2 z = float2(x, y);
    if (x * x + y * y < 25.0f && y < 2.0f) {
        const float L = VOIGT_WEID_L;
        const float2 u = float2(L + y, -x);                         // L - i z
        const float2 v = voigt_cdiv(float2(1.0f, 0.0f), u);         // 1/u
        const float2 Z = voigt_cmul(float2(L - y, x), v);           // (L + i z)/u
        // Compensated complex Horner (Graillat-style, error-free fma products and
        // two_sum): plain f32 Horner here costs ~1.4e-7 abs in w (sum |a_k| ~ 10),
        // compensation brings p to ~1 ulp. p' (smaller weight in w') stays plain.
        float2 p = float2(VOIGT_WEID_A[0], 0.0f), dp = float2(0.0f, 0.0f);
        float2 e = float2(0.0f, 0.0f);                              // running error of p
        for (int k = 1; k < 24; ++k) {
            dp = voigt_cmul(dp, Z) + p;
            const float rr = p.x * Z.x, rre = fma(p.x, Z.x, -rr);
            const float ii = p.y * Z.y, iie = fma(p.y, Z.y, -ii);
            const float ri = p.x * Z.y, rie = fma(p.x, Z.y, -ri);
            const float ir = p.y * Z.x, ire = fma(p.y, Z.x, -ir);
            float er, ei;
            const float sr = voigt_two_sum(rr, -ii, er);
            const float si = voigt_two_sum(ri, ir, ei);
            float ea;
            const float nr = voigt_two_sum(sr, VOIGT_WEID_A[k], ea);
            e = voigt_cmul(e, Z) + float2(rre - iie + er + ea, rie + ire + ei);
            p = float2(nr, si);
        }
        p += e;
        const float2 v2 = voigt_cmul(v, v);
        // w = v (2 p v + c)
        w = voigt_cmul(v, 2.0f * voigt_cmul(p, v) + float2(VOIGT_INV_SQRTPI, 0.0f));
        // w' = i v^2 (4 L p' v^2 + 4 p v + c)
        const float2 t = 4.0f * L * voigt_cmul(dp, v2) + 4.0f * voigt_cmul(p, v)
                       + float2(VOIGT_INV_SQRTPI, 0.0f);
        const float2 q = voigt_cmul(v2, t);
        dw = float2(-q.y, q.x);
        g = w + voigt_cmul(z, dw);
    } else {
        float2 T2 = float2(0.0f, 0.0f);
        for (int k = 20; k >= 2; --k)
            T2 = voigt_cdiv(float2(0.5f * float(k), 0.0f), z - T2);
        const float2 T = voigt_cdiv(float2(0.5f, 0.0f), z - T2);
        w = voigt_cdiv(float2(0.0f, VOIGT_INV_SQRTPI), z - T);
        dw = -2.0f * voigt_cmul(T, w);
        g = -2.0f * voigt_cmul(voigt_cmul(T, T2), w);
        const float ex = y * y - x * x;                             // Re(-z^2)
        if (y < 1.0f && ex > -104.0f) {
            const float m = exp(ex), ph = -2.0f * x * y;            // Im(-z^2)
            const float2 E = float2(m * cos(ph), m * sin(ph));      // exp(-z^2)
            const float2 zz = voigt_cmul(z, z);
            w  += E;
            dw += -2.0f * voigt_cmul(z, E);
            g  += voigt_cmul(E, float2(1.0f - 2.0f * zz.x, -2.0f * zz.y));
        }
    }
}

inline float voigt(float delta, float sigma, float gamma,
                   thread float& dcenter, thread float& dsigma, thread float& dgamma) {
    const float ssg = sigma < 0.0f ? -1.0f : 1.0f;
    const float gsg = gamma < 0.0f ? -1.0f : 1.0f;
    sigma = fabs(sigma);
    gamma = fabs(gamma);

    if (sigma == 0.0f && gamma == 0.0f) {                           // delta function
        dcenter = 0.0f; dsigma = 0.0f; dgamma = 0.0f;
        return delta == 0.0f ? INFINITY : 0.0f;
    }
    if (sigma <= 1e-4f * gamma) {
        // Lorentzian limit (includes sigma == 0). V = L + (sigma^2/2) L'' + O(sigma^4),
        // neglected terms <= ~1e-8 relative. Avoids the underflow of w' ~ (s/delta)^2
        // that would otherwise zero the derivatives for tiny sigma. Written in
        // q = 1/(1+r^2), rq = r q, r2q = r^2 q so that huge |r| cannot overflow.
        const float r = delta / gamma;
        float q, rq, r2q;
        if (fabs(r) > 1.0f) {
            const float ir = 1.0f / r, dd = 1.0f + ir * ir;
            q = ir * ir / dd; rq = ir / dd; r2q = 1.0f / dd;
        } else {
            q = 1.0f / (1.0f + r * r); rq = r * q; r2q = r * rq;
        }
        const float L = VOIGT_INV_PI * q / gamma;
        const float L2 = 2.0f * L * (3.0f * r2q - q) * q / gamma / gamma;   // d2L/ddelta2
        dcenter = 2.0f * L * rq / gamma;                            // -dL/ddelta
        dgamma = gsg * L * (r2q - q) / gamma;
        dsigma = ssg * sigma * L2;                                  // heat equation
        return L + 0.5f * sigma * sigma * L2;
    }

    const float s = sigma * VOIGT_SQRT2;
    float2 w, dw, g;
    voigt_faddeeva(delta / s, gamma / s, w, dw, g);
    const float c = VOIGT_INV_SQRTPI / s;                           // 1/(s sqrt(pi))
    const float V = w.x * c;
    // Divide before multiplying by c: c/s alone overflows for tiny sigma.
    dcenter = -(dw.x / s) * c;
    dgamma = -gsg * (dw.y / s) * c;
    dsigma = -ssg * (g.x / sigma) * c;
    return V;
}

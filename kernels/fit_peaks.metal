#include <metal_stdlib>
using namespace metal;

// N=4 Lorentzian; N=6 axis-aligned 2D Gaussian. Coordinates are stored
// in contiguous planes. Each SIMD group owns one independent fit.
template <uint N>
inline float peak_value(device const float* x, uint i, uint m,
                        thread const float* p, thread float* j) {
    if (N == 4) {
        float z = (x[i]-p[1])/p[2];
        float v = 1/(1+z*z);
        j[0] = v;
        j[1] = 2*p[0]*z*v*v/p[2];
        j[2] = j[1]*z;
        j[3] = 1;
        return p[0]*v+p[3];
    } else {
        float u = (x[i]-p[1])/p[3], v = (x[i+m]-p[2])/p[4];
        float e = exp(-0.5f*(u*u+v*v));
        j[0] = e;
        j[1] = p[0]*e*u/p[3];
        j[2] = p[0]*e*v/p[4];
        j[3] = j[1]*u;
        j[4] = j[2]*v;
        j[5] = 1;
        return p[0]*e+p[5];
    }
}

// Normalize columns before factoring. Factor the undamped system first to
// detect rank loss and test convergence independently of the damping schedule.
template <uint N>
inline bool peak_step(thread const float (&h)[N][N], thread const float* g,
                      float damping, thread float* step) {
    float l[N][N];
    for (uint i=0; i<N; ++i) {
        step[i] = g[i];
        for (uint j=0; j<=i; ++j) {
            float s = h[i][j];
            for (uint k=0; k<j; ++k) s -= l[i][k]*l[j][k];
            if (i == j) {
                if (!(s+damping > 1e-6f)) return false;
                l[i][i] = sqrt(s+damping);
            } else {
                l[i][j] = s/l[j][j];
                step[i] -= l[i][j]*step[j];
            }
        }
        step[i] /= l[i][i];
    }
    for (int i=int(N)-1; i>=0; --i) {
        for (uint j=i+1; j<N; ++j) step[i] -= l[j][i]*step[j];
        step[i] /= l[i][i];
    }
    return true;
}

template <uint N>
inline void fit_peak(device const float* x, device const float* y,
                     device const float* start, device float* out,
                     device float* rss, device int* status, device int* iterations,
                     uint m, uint limit, uint row, uint lane) {
    y += row*m;
    float p[N], j[N], damping = .001f, cost = INFINITY;
    int code = 1;
    uint tries = 0;
    for (uint k=0; k<N; ++k) {
        p[k] = start[row*N+k];
        if (!isfinite(p[k])) code = 2;
    }
    if (!(p[N-2]>0) || (N==6 && !(p[3]>0))) code = 2;
    float lo = INFINITY, hi = -INFINITY;
    bool valid = true;
    for (uint i=lane; i<m; i+=32) {
        valid = valid && isfinite(y[i]);
        lo = min(lo,y[i]); hi = max(hi,y[i]);
    }
    if (!simd_all(valid)) code = 2;
    if (code == 1 && simd_min(lo)==simd_max(hi)) code = 3;
    while (code == 1) {
        float h[N][N] = {}, g[N] = {}, scale[N], step[N];
        float sum = 0;
        for (uint i=lane; i<m; i+=32) {
            float r = y[i]-peak_value<N>(x,i,m,p,j);
            sum += r*r;
            for (uint a=0; a<N; ++a) {
                g[a] += j[a]*r;
                for (uint b=0; b<=a; ++b) h[a][b] += j[a]*j[b];
            }
        }
        cost = simd_sum(sum);
        if (!isfinite(cost)) { code=2; break; }
        for (uint a=0; a<N; ++a) {
            scale[a] = sqrt(simd_sum(h[a][a]));
            if (!(scale[a]>0) || !isfinite(scale[a])) code=3;
            g[a] = simd_sum(g[a])/scale[a];
            for (uint b=0; b<=a; ++b) h[a][b] = simd_sum(h[a][b])/scale[a]/scale[b];
        }
        if (code==3 || !peak_step<N>(h,g,0,step)) { code=3; break; }
        bool small = true;
        for (uint k=0; k<N; ++k) {
            float unit = abs(p[k]);
            if (k==N-1) unit = max(unit,abs(p[0]));
            if (k==1 || (N==6 && k==2)) unit = p[k+(N==6 ? 2 : 1)];
            small = small && abs(step[k]/scale[k]) <= 2e-5f*unit;
        }
        if (small) { code=0; break; }
        bool accepted = false;
        while (tries<limit && damping<=1e6f) {
            ++tries;
            if (!peak_step<N>(h,g,damping,step)) break;
            float q[N];
            for (uint k=0; k<N; ++k) q[k] = p[k]+step[k]/scale[k];
            if (q[N-2]>0 && (N==4 || q[3]>0)) {
                float gain = 0;
                for (uint i=lane; i<m; i+=32) {
                    float r = y[i]-peak_value<N>(x,i,m,p,j);
                    float change;
                    if (N == 4) {
                        // Difference of Lorentzians without subtracting two
                        // rounded heights at the bottom of a noisy fit.
                        float z = (x[i]-p[1])/p[2];
                        float dz = (p[1]-q[1] + z*(p[2]-q[2]))/q[2];
                        float next = z + dz;
                        change = ((q[0]-p[0]) - p[0]*j[0]*dz*(z+next))/(1+next*next)
                                 + (q[3]-p[3]);
                    } else {
                        float old_value = p[0]*j[0]+p[5];
                        change = peak_value<N>(x,i,m,q,j) - old_value;
                    }
                    gain += change*(2*r-change);
                }
                if (simd_sum(gain)>0) {
                    for (uint k=0; k<N; ++k) p[k]=q[k];
                    damping=max(1e-7f,damping*.25f);
                    accepted=true;
                    break;
                }
            }
            damping *= 10;
        }
        if (!accepted) { code=tries>=limit ? 1 : 4; break; }
    }
    if (lane==0) {
        for (uint k=0; k<N; ++k) out[row*N+k]=p[k];
        rss[row]=cost; status[row]=code; iterations[row]=tries;
    }
}

kernel void fit_peaks_f32(device const float* x [[buffer(0)]],
                          device const float* y [[buffer(1)]],
                          device const float* start [[buffer(2)]],
                          device float* out [[buffer(3)]], device float* rss [[buffer(4)]],
                          device int* status [[buffer(5)]], device int* iterations [[buffer(6)]],
                          constant uint* dims [[buffer(7)]], uint tid [[thread_position_in_grid]]) {
    if (dims[1]==4) fit_peak<4>(x,y,start,out,rss,status,iterations,dims[0],dims[2],tid/32,tid%32);
    else fit_peak<6>(x,y,start,out,rss,status,iterations,dims[0],dims[2],tid/32,tid%32);
}

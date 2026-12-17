#include <metal_stdlib>
using namespace metal;

// N=3 exponential, 4 Gaussian or Lorentzian, 5 Voigt, 6 image. Coordinates are stored
// in contiguous planes. Each SIMD group owns one independent fit.
template <uint N>
inline float peak_value(device const float* x, uint i, uint m,
                        thread const float* p, thread float* j, bool lorentz) {
    if (N == 3) {
        float z = x[i]/p[1];
        j[0] = exp(-z);
        j[1] = p[0]*j[0]*z/p[1];
        j[2] = 1;
        return p[0]*j[0]+p[2];
    } else if (N == 5) {
        j[0] = voigt(x[i]-p[1],p[2],p[3],j[1],j[2],j[3]);
        for (uint a=1; a<4; ++a) j[a] *= p[0];
        j[4] = 1;
        return p[0]*j[0]+p[4];
    } else if (N == 4) {
        if (!lorentz) {
            float z = (x[i]-p[1])/p[2];
            j[0] = exp(-.5f*z*z);
            j[1] = p[0]*j[0]*z/p[2];
            j[2] = j[1]*z;
            j[3] = 1;
            return p[0]*j[0]+p[3];
        }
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

// Scale before squaring: neither c*c nor (a/c)^2 need fit in float.
inline float peak_norm(float a, float c) {
    float t = min(a,c)/max(a,c);
    return max(a,c)*sqrt(1+t*t);
}

// Whiten before applying the loss. Return rho in squared data units and
// replace w by the IRLS weight (derivative with respect to r^2).
inline float peak_loss(float r, thread float& w, uint loss, float c) {
    if (!loss) return w*r*r;
    float a = sqrt(w)*abs(r);
    if (loss==1) {
        if (a<=c) return a*a;
        w *= c/a;
        return c*(a+(a-c));
    }
    float t = c/peak_norm(a,c);
    w *= t;
    return (a*t)*a*(2/(1+t));
}

// Secant of rho, not the frozen IRLS surrogate. Factor out r^2-r_new^2
// to retain small decreases even when the two rounded costs coincide.
inline float peak_gain(float r, float change, float w, uint loss, float c) {
    if (loss) {
        float a = sqrt(w)*abs(r), b = sqrt(w)*abs(r-change);
        if (loss==2) {
            float u = peak_norm(a,c), v = peak_norm(b,c);
            w *= c/(min(u,v)+.5f*abs(u-v));
        } else if (min(a,b)>=c) {
            w *= c/(min(a,b)+.5f*abs(a-b));
        } else if (max(a,b)>c) {
            float excess = max(a,b)-c;
            w *= 1-(excess/abs(a-b))*(excess/(a+b));
        }
    }
    return w*change*(2*r-change);
}

// Difference of exponentials for nearby Gaussian/decay proposals. Metal
// lacks expm1; the degree-five expansion is accurate for |de| < 1/16.
template <uint N>
inline float peak_change(device const float* x, uint i, uint m,
                         thread const float* p, thread const float* q, thread float* j) {
    float de = 0;
    if (N==3) {
        de = (x[i]/p[1])*((q[1]-p[1])/q[1]);
    } else {
        for (uint k=0; k<(N==6 ? 2 : 1); ++k) {
            uint center=1+k, width=N/2+k;
            float z=(x[i+k*m]-p[center])/p[width];
            float dz=(p[center]-q[center]+z*(p[width]-q[width]))/q[width];
            de -= dz*(z+.5f*dz);
        }
    }
    float v=j[0], delta;
    if (abs(de)<.0625f) {
        float em1=de*(1+de*(.5f+de*(1.0f/6+de*(1.0f/24+de/120))));
        delta=v*((q[0]-p[0])+q[0]*em1);
    } else {
        peak_value<N>(x,i,m,q,j,false);
        delta=q[0]*j[0]-p[0]*v;
    }
    return delta+(q[N-1]-p[N-1]);
}

template <uint N>
inline void fit_peak(device const float* x, device const float* y,
                     device const float* start, device float* out,
                     device float* rss, device int* status, device int* iterations,
                     device const float* weights, device const float* bounds, device float* cov,
                     device float* objectives, constant uint* dims, uint row, uint lane) {
    uint m=dims[0], limit=dims[2], loss=dims[7];
    float c=as_type<float>(dims[8]), objective=INFINITY;
    bool lorentz=dims[3], weighted=dims[4];
    if (weighted) weights += row*m;
    if (dims[5]) {
        cov += row*N*N;
        for (uint k=lane; k<N*N; k+=32) cov[k]=NAN;
    }
    y += row*m;
    float p[N], j[N], damping = .001f, cost = INFINITY;
    int code = 1;
    uint tries = 0;
    for (uint k=0; k<N; ++k) {
        p[k] = start[row*N+k];
        if (!isfinite(p[k]) || p[k]<bounds[k] || p[k]>bounds[N+k]) code = 2;
    }
    uint used = 0;
    float lo = INFINITY, hi = -INFINITY;
    bool valid = true;
    for (uint i=lane; i<m; i+=32) {
        valid = valid && isfinite(y[i]) &&
                (!weighted || (isfinite(weights[i]) && weights[i]>=0));
        if (weighted && weights[i]==0) continue;
        ++used;
        lo = min(lo,y[i]); hi = max(hi,y[i]);
    }
    used = simd_sum(used);
    if (!simd_all(valid)) code = 2;
    if (code==1 && used<N) code=3;
    if (code == 1 && simd_min(lo)==simd_max(hi)) code = 3;
    while (code == 1) {
        float h[N][N] = {}, g[N] = {}, scale[N], step[N];
        float sum = 0;
        objective = 0;
        for (uint i=lane; i<m; i+=32) {
            float r = y[i]-peak_value<N>(x,i,m,p,j,lorentz);
            float w = weighted ? weights[i] : 1;
            sum += r*r;
            objective += peak_loss(r,w,loss,c);
            for (uint a=0; a<N; ++a) {
                g[a] += w*j[a]*r;
                for (uint b=0; b<=a; ++b) h[a][b] += w*j[a]*j[b];
            }
        }
        objective = simd_sum(objective);
        cost = simd_sum(sum);
        if (!isfinite(cost) || !isfinite(objective)) { code=2; break; }
        for (uint a=0; a<N; ++a) {
            scale[a] = sqrt(simd_sum(h[a][a]));
            if (!(scale[a]>0) || !isfinite(scale[a])) { code=3; break; }
            g[a] = simd_sum(g[a])/scale[a];
            for (uint b=0; b<=a; ++b) h[a][b] = simd_sum(h[a][b])/scale[a]/scale[b];
        }
        if (code==3 || !peak_step<N>(h,g,0,step)) { code=3; break; }
        // Remove outward-pointing variables at active bounds. Solve again in
        // the free subspace; simply clipping the unconstrained step can stall.
        bool constrained=false;
        for (uint k=0; k<N; ++k) {
            if (p[k]==bounds[k] || p[k]==bounds[N+k]) constrained=true;
            if ((p[k]==bounds[k] && g[k]<0) || (p[k]==bounds[N+k] && g[k]>0)) {
                g[k]=0;
                for (uint a=0; a<N; ++a) h[max(k,a)][min(k,a)] = a==k ? 1 : 0;
            }
        }
        if (constrained && !peak_step<N>(h,g,0,step)) { code=3; break; }
        bool small = true;
        for (uint k=0; k<N; ++k) {
            float unit = abs(p[k]);
            if (k==N-1) unit = max(unit,abs(p[0]));
            if ((N!=3 && k==1) || (N==6 && k==2)) unit = p[k+(N==6 ? 2 : 1)];
            small = small && abs(step[k]/scale[k]) <= 2e-5f*unit;
        }
        if (small) {
            code=0;
            if (dims[5] && !constrained && (dims[6] || used>N) && lane<N) {
                float rhs[N]={}; rhs[lane]=1;
                float variance = dims[6] ? 1 : objective/float(used-N);
                peak_step<N>(h,rhs,0,step);
                for (uint a=0; a<N; ++a) cov[lane*N+a]=variance*step[a]/scale[a]/scale[lane];
            }
            break;
        }
        bool accepted = false;
        while (tries<limit && damping<=1e6f) {
            ++tries;
            if (!peak_step<N>(h,g,damping,step)) break;
            float q[N];
            for (uint k=0; k<N; ++k) q[k] = clamp(p[k]+step[k]/scale[k],bounds[k],bounds[k+N]);
            if (q[N-2]>1e-37f && (N<5 || q[N-3]>1e-37f)) {
                // When changes are tiny, differencing two rounded Faddeeva
                // evaluations obscures the decrease. Use the analytic tangent
                // only inside a small neighborhood, then retest the actual
                // undamped step at the new point before reporting convergence.
                bool tangent = N==5;
                if (N==5) {
                    for (uint k=0; k<N; ++k) {
                        float unit = k==1 ? p[2] : (k==4 ? max(abs(p[k]),abs(p[0])/p[2]) : abs(p[k]));
                        tangent = tangent && abs(q[k]-p[k]) < 5e-4f*unit;
                    }
                }
                float gain = 0;
                for (uint i=lane; i<m; i+=32) {
                    float r = y[i]-peak_value<N>(x,i,m,p,j,lorentz);
                    float change;
                    if (tangent) {
                        change = 0;
                        for (uint k=0; k<N; ++k) change += (q[k]-p[k])*j[k];
                    } else if (N == 4 && lorentz) {
                        // Difference of Lorentzians without subtracting two
                        // rounded heights at the bottom of a noisy fit.
                        float z = (x[i]-p[1])/p[2];
                        float dz = (p[1]-q[1] + z*(p[2]-q[2]))/q[2];
                        float next = z + dz;
                        change = ((q[0]-p[0]) - p[0]*j[0]*dz*(z+next))/(1+next*next)
                                 + (q[N-1]-p[N-1]);
                    } else if (N!=5) {
                        change = peak_change<N>(x,i,m,p,q,j);
                    } else {
                        float old_value = p[0]*j[0]+p[N-1];
                        change = peak_value<N>(x,i,m,q,j,lorentz) - old_value;
                    }
                    gain += peak_gain(r,change,weighted ? weights[i] : 1,loss,c);
                }
                gain = simd_sum(gain);
                if (isfinite(gain) && gain>0) {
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
        if (dims[9]) objectives[row]=objective;
        rss[row]=cost; status[row]=code; iterations[row]=tries;
    }
}

kernel void fit_peaks_f32(device const float* x [[buffer(0)]],
                          device const float* y [[buffer(1)]],
                          device const float* start [[buffer(2)]],
                          device float* out [[buffer(3)]], device float* rss [[buffer(4)]],
                          device int* status [[buffer(5)]], device int* iterations [[buffer(6)]],
                          device const float* weights [[buffer(7)]], device const float* bounds [[buffer(8)]],
                          device float* cov [[buffer(9)]], device float* obj [[buffer(10)]],
                          constant uint* dims [[buffer(11)]], uint tid [[thread_position_in_grid]]) {
    switch (dims[1]) {
        case 3: fit_peak<3>(x,y,start,out,rss,status,iterations,weights,bounds,cov,obj,dims,tid/32,tid%32); break;
        case 4: fit_peak<4>(x,y,start,out,rss,status,iterations,weights,bounds,cov,obj,dims,tid/32,tid%32); break;
        case 5: fit_peak<5>(x,y,start,out,rss,status,iterations,weights,bounds,cov,obj,dims,tid/32,tid%32); break;
        case 6: fit_peak<6>(x,y,start,out,rss,status,iterations,weights,bounds,cov,obj,dims,tid/32,tid%32); break;
    }
}

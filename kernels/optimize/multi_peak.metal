// Appended to voigt.metal. One SIMD group owns a spectrum. At most three
// components, with 4 parameters each and two background coefficients.
constant constexpr uint MP = 14;
struct Spectrum {
    uint samples, peaks, model, bg, limit;
    uint linear_count() const thread { return peaks+bg; }
    uint stride() const thread { return model==2 ? 3 : 2; }
    uint size() const thread { return linear_count()+peaks*stride(); }
};

inline float spectrum(float x, Spectrum d, thread const float* p, thread float* j) {
    j[d.peaks]=1;
    float f=p[d.peaks];
    if (d.bg==2) {
        j[d.peaks+1]=x;
        f+=p[d.peaks+1]*x;
    }
    for (uint k=0; k<d.peaks; ++k) {
        uint a=d.linear_count()+k*d.stride();
        float delta=x-p[a], w=p[a+1];
        if (d.model==2) {
            j[k]=voigt(delta,w,p[a+2],j[a],j[a+1],j[a+2]);
            j[a]*=p[k]; j[a+1]*=p[k]; j[a+2]*=p[k];
        } else {
            float z=delta/w;
            float v=d.model==0 ? exp(-.5f*z*z) : 1/(1+z*z);
            j[k]=v;
            j[a]=p[k]*v*z/w*(d.model==0 ? 1 : 2*v);
            j[a+1]=j[a]*z;
        }
        f+=p[k]*j[k];
    }
    return f;
}

// Column-scaled normal equations. Undamped pivots test identifiability;
// damping applies ONLY to nonlinear variables (Schur complement LM).
template<uint N>
inline bool solve_system(thread float (&h)[N][N], thread float* g, uint n, uint linear,
                         float damping, thread float* step) {
    float l[N][N];
    for (uint a=0; a<n; ++a) {
        step[a]=g[a];
        for (uint b=0; b<=a; ++b) {
            float t=h[a][b];
            for (uint c=0; c<b; ++c) t-=l[a][c]*l[b][c];
            if (a==b) {
                if (a>=linear) t+=damping;
                if (!(t>1e-5f)) return false;
                l[a][a]=sqrt(t);
            } else {
                l[a][b]=t/l[b][b];
                step[a]-=l[a][b]*step[b];
            }
        }
        step[a]/=l[a][a];
    }
    for (int a=int(n)-1; a>=0; --a) {
        for (uint b=a+1; b<n; ++b) step[a]-=l[b][a]*step[b];
        step[a]/=l[a][a];
        if (!isfinite(step[a])) return false;
    }
    return true;
}

// MLX can bind small inputs in constant rather than device address space.
template<uint N, typename X, typename Y>
inline bool gram(X x, Y y, Spectrum d,
                 thread const float* p, uint lane, uint n, thread float (&h)[N][N],
                 thread float* g, thread float* scale) {
    float j[MP];
    for (uint i=lane; i<d.samples; i+=32) {
        float r=y[i]-spectrum(x[i],d,p,j);
        for (uint a=0; a<n; ++a) {
            g[a]+=j[a]*r;
            for (uint b=0; b<=a; ++b) h[a][b]+=j[a]*j[b];
        }
    }
    for (uint a=0; a<n; ++a) {
        scale[a]=sqrt(simd_sum(h[a][a]));
        if (!(scale[a]>0) || !isfinite(scale[a])) return false;
        g[a]=simd_sum(g[a])/scale[a];
        for (uint b=0; b<=a; ++b) h[a][b]=simd_sum(h[a][b])/scale[a]/scale[b];
    }
    return true;
}

// Re-optimize amplitudes and background at every trial shape. Solve for a
// correction, not absolute coefficients, for accuracy near the solution.
template<typename X, typename Y>
inline bool project(X x, Y y, Spectrum d,
                    thread float* p, uint lane) {
    uint n=d.linear_count();
    float h[5][5]={}, g[5]={}, scale[5], step[5];
    if (!gram<5>(x,y,d,p,lane,n,h,g,scale) || !solve_system<5>(h,g,n,n,0,step)) return false;
    for (uint a=0; a<n; ++a) p[a]+=step[a]/scale[a];
    return true;
}

template<typename X, typename Y, typename P>
inline void fit_spectrum(X x, Y y, P initial, device float* params, device float* residual,
                         device int* status, device int* iterations, Spectrum d,
                         uint row, uint lane) {
    uint n=d.size(), first=d.linear_count(), tries=0;
    y+=row*d.samples; residual+=row*d.samples; params+=row*n;
    float p[MP], j[MP], damping=.001f;
    int code=1;
    for (uint a=0; a<n; ++a) {
        p[a]=initial[row*n+a];
        if (!isfinite(p[a]) || (a>=first && (a-first)%d.stride()!=0 && p[a]<=0)) code=2;
    }
    bool valid=true;
    float lo=INFINITY, hi=-INFINITY;
    for (uint i=lane; i<d.samples; i+=32) {
        valid=valid && isfinite(y[i]);
        lo=min(lo,y[i]); hi=max(hi,y[i]);
    }
    if (!simd_all(valid)) code=2;
    // Direct initial projection avoids cancellation against arbitrary user
    // amplitudes; subsequent proposals use corrections near the solution.
    for (uint a=0; a<first; ++a) p[a]=0;
    if (code==1 && (simd_min(lo)==simd_max(hi) || !project(x,y,d,p,lane))) code=3;
    if (code==2) {
        for (uint i=lane; i<d.samples; i+=32) residual[i]=NAN;
    }
    while (code!=2) {
        float rss=0;
        for (uint i=lane; i<d.samples; i+=32) {
            float r=y[i]-spectrum(x[i],d,p,j);
            residual[i]=r;
            rss+=r*r;
        }
        if (code!=1) break;
        if (!isfinite(simd_sum(rss))) { code=2; break; }
        float h[MP][MP]={}, g[MP]={}, scale[MP], step[MP];
        if (!gram<MP>(x,y,d,p,lane,n,h,g,scale) || !solve_system<MP>(h,g,n,first,0,step)) {
            code=3; break;
        }
        // Column normalization alone hides a missing component: its shape
        // derivatives vanish with amplitude. Data have unit half-range.
        for (uint k=0; k<d.peaks; ++k) {
            if (abs(p[k])*scale[k] < 1e-6f*sqrt(float(d.samples))) code=3;
        }
        if (code==3) break;
        bool small=true;
        for (uint a=0; a<first; ++a) small=small && abs(step[a])<=3e-5f*sqrt(float(d.samples));
        for (uint a=first; a<n; ++a) {
            float unit=(a-first)%d.stride()==0 ? p[a+1] : p[a];
            small=small && abs(step[a]/scale[a])<=3e-5f*unit;
        }
        if (small) { code=0; break; }
        bool accepted=false;
        while (tries<d.limit && damping<=1e6f) {
            ++tries;
            if (!solve_system<MP>(h,g,n,first,damping,step)) break;
            float q[MP];
            bool ok=true;
            for (uint a=0; a<n; ++a) {
                q[a]=p[a]+step[a]/scale[a];
                if (!isfinite(q[a]) || (a>=first && (a-first)%d.stride()!=0 && q[a]<=0)) ok=false;
            }
            if (ok && project(x,y,d,q,lane)) {
                // Below a small relative step, rounded profile differences
                // can swamp the improvement on noisy rows. Use the tangent
                // for acceptance only; retest the actual undamped step above.
                bool tangent=true;
                for (uint a=0; a<n; ++a) {
                    float unit=a<first ? max(abs(p[a]),1e-3f) :
                        ((a-first)%d.stride()==0 ? p[a+1] : p[a]);
                    tangent=tangent && abs(q[a]-p[a])<5e-4f*unit;
                }
                float gain=0;
                for (uint i=lane; i<d.samples; i+=32) {
                    float r=residual[i], change;
                    if (tangent) {
                        spectrum(x[i],d,p,j);
                        change=0;
                        for (uint a=0; a<n; ++a) change+=j[a]*(q[a]-p[a]);
                    } else {
                        change=r-(y[i]-spectrum(x[i],d,q,j));
                    }
                    gain+=change*(2*r-change);
                }
                if (simd_sum(gain)>0) {
                    for (uint a=0; a<n; ++a) p[a]=q[a];
                    accepted=true;
                    damping=max(1e-7f,damping*.25f);
                    break;
                }
            }
            damping*=10;
        }
        if (!accepted) { code=tries>=d.limit ? 1 : 4; break; }
    }
    if (lane==0) {
        for (uint a=0; a<n; ++a) params[a]=p[a];
        status[row]=code; iterations[row]=tries;
    }
}

#ifndef METALSCI_MLX
kernel void multi_peak(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                       device float* params [[buffer(2)]], device float* residual [[buffer(3)]],
                       device int* status [[buffer(4)]], device int* iterations [[buffer(5)]],
                       constant Spectrum& d [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    fit_spectrum(x,y,params,params,residual,status,iterations,d,row,lane);
}
#endif

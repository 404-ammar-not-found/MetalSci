#include <metal_stdlib>
using namespace metal;

// One thread per small square matrix. Scale before rotations to avoid
// squaring the input magnitudes; the orthogonal factor is scale independent.
inline float load_matrix(device const float* x, thread float* a, thread float* q,
                         uint n, bool symmetric) {
  float scale=0;
  for (uint i=0; i<n; ++i) for (uint j=0; j<n; ++j) {
    float v=x[symmetric && j>i ? j*n+i : i*n+j];
    if (!isfinite(v)) return -1;
    scale=max(scale,abs(v));
    a[i*n+j]=v;
    q[i*n+j]=float(i==j);
  }
  if (scale==0) return 1;
  for (uint i=0; i<n*n; ++i) a[i]/=scale;
  return scale;
}
inline void rotate(thread float& x, thread float& y, float c, float s) {
  float first=c*x+s*y;
  y=c*y-s*x;
  x=first;
}
inline void columns(thread float* a, uint n, uint i, uint j, float c, float s) {
  for (uint k=0; k<n; ++k) rotate(a[k*n+i],a[k*n+j],c,s);
}

kernel void tiny_qr(device const float* x [[buffer(0)]], device float* left [[buffer(1)]],
                    device float* right [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                    constant uint& n [[buffer(4)]], uint batch [[thread_position_in_grid]]) {
  uint base=batch*n*n;
  float a[64],q[64];
  float scale=load_matrix(x+base,a,q,n,false);
  if (scale<0) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
  for (uint j=0; j<n; ++j) for (uint i=j+1; i<n; ++i) {
    float u=a[j*n+j], v=a[i*n+j];
    if (v==0) continue;
    float m=max(abs(u),abs(v));
    u/=m; v/=m;
    float r=sqrt(u*u+v*v), c=u/r, s=v/r;
    for (uint k=j; k<n; ++k) rotate(a[j*n+k],a[i*n+k],c,s);
    a[i*n+j]=0;
    columns(q,n,j,i,c,s);
  }
  for (uint i=0; i<n*n; ++i) {
    left[base+i]=q[i];
    float value=a[i]*scale;
    if (!isfinite(value)) atomic_store_explicit(status,1u,memory_order_relaxed);
    right[base+i]=value;
  }
}

kernel void tiny_eigh(device const float* x [[buffer(0)]], device float* values [[buffer(1)]],
                      device float* vectors [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
                      constant uint& n [[buffer(4)]], uint batch [[thread_position_in_grid]]) {
  uint base=batch*n*n;
  float a[64], q[64];
  float scale=load_matrix(x+base,a,q,n,true);
  if (scale<0) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
  bool converged=false;
  for (uint sweep=0; sweep<32; ++sweep) {
    converged=true;
    for (uint i=0; i<n; ++i) for (uint j=i+1; j<n; ++j) {
      float b=a[i*n+j];
      if (abs(b)<=1.1920929e-7f) continue;
      converged=false;
      float d=(a[i*n+i]-a[j*n+j])*0.5f;
      float t=b/(d+copysign(sqrt(d*d+b*b),d));
      float c=1.f/sqrt(1+t*t), s=c*t;
      a[i*n+i]+=t*b;
      a[j*n+j]-=t*b;
      a[i*n+j]=a[j*n+i]=0;
      for (uint k=0; k<n; ++k) if (k!=i && k!=j) {
        rotate(a[k*n+i],a[k*n+j],c,s);
        a[i*n+k]=a[k*n+i]; a[j*n+k]=a[k*n+j];
      }
      columns(q,n,i,j,c,s);
    }
    if (converged) break;
  }
  if (!converged) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
  for (uint i=0; i<n; ++i) {
    uint p=i;
    for (uint j=i+1; j<n; ++j) if (a[j*n+j]<a[p*n+p]) p=j;
    float value=a[p*n+p]*scale;
    if (!isfinite(value)) atomic_store_explicit(status,1u,memory_order_relaxed);
    values[batch*n+i]=value;
    a[p*n+p]=a[i*n+i];
    for (uint k=0; k<n; ++k) {
      vectors[base+k*n+i]=q[k*n+p];
      q[k*n+p]=q[k*n+i];
    }
  }
}

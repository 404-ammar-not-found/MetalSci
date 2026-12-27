#include <metal_stdlib>
using namespace metal;

// One lane owns a panel. Swaps include previous L columns and the unprocessed
// right block. packed stores strict-lower L (unit diagonal) and upper U.
kernel void lu_panel(device const float* input, device float* packed, device int* perm,
                     device atomic_uint* bad, constant uint4& p, uint b [[thread_position_in_grid]]) {
  uint n=p.x, start=p.y, end=p.z;
  device float* a=packed+b*n*n;
  device int* rows=perm+b*n;
  if (!start) {
    for (uint i=0;i<n;++i) rows[i]=int(i);
    for (uint i=0;i<n*n;++i) a[i]=input[b*n*n+i];
  }
  for (uint k=start;k<end;++k) {
    uint pivot=k;
    for (uint i=k+1;i<n;++i) if (abs(a[i*n+k])>abs(a[pivot*n+k])) pivot=i;
    float d=a[pivot*n+k];
    if (!isfinite(d) || d==0) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
    if (pivot!=k) {
      int r=rows[k]; rows[k]=rows[pivot]; rows[pivot]=r;
      for (uint j=0;j<n;++j) {
        float t=a[k*n+j]; a[k*n+j]=a[pivot*n+j]; a[pivot*n+j]=t;
      }
    }
    for (uint i=k+1;i<n;++i) {
      float f=a[i*n+k]/d;
      a[i*n+k]=f;
      for (uint j=k+1;j<end;++j) a[i*n+j]=fma(-f,a[k*n+j],a[i*n+j]);
    }
  }
}

kernel void lu_upper(device float* packed, constant uint4& p, uint id [[thread_position_in_grid]]) {
  uint n=p.x, width=n-p.z, col=p.z+id%width;
  device float* a=packed+(id/width)*n*n;
  for (uint i=p.y;i<p.z;++i) {
    float v=a[i*n+col];
    for (uint j=p.y;j<i;++j) v=fma(-a[i*n+j],a[j*n+col],v);
    a[i*n+col]=v;
  }
}

kernel void lu_update(device float* packed, constant uint4& p, uint id [[thread_position_in_grid]]) {
  uint n=p.x, w=n-p.z, row=p.z+(id/w)%w, col=p.z+id%w;
  device float* a=packed+(id/w/w)*n*n;
  float v=a[row*n+col];
  for (uint j=p.y;j<p.z;++j) v=fma(-a[row*n+j],a[j*n+col],v);
  a[row*n+col]=v;
}

kernel void lu_check(device const float* packed, device atomic_uint* bad, uint i [[thread_position_in_grid]]) {
  if (!isfinite(packed[i])) atomic_store_explicit(bad,1u,memory_order_relaxed);
}

// Independent columns solve L U x = P e_j. No explicit permutation matrix.
kernel void lu_inverse(device const float* packed, device const int* perm, device float* dst,
                       device atomic_uint* bad, constant uint& n, uint id [[thread_position_in_grid]]) {
  uint b=id/n, col=id%n;
  device const float* a=packed+b*n*n;
  device float* x=dst+b*n*n+col;
  for (uint i=0;i<n;++i) {
    float v=float(perm[b*n+i]==int(col));
    for (uint j=0;j<i;++j) v=fma(-a[i*n+j],x[j*n],v);
    x[i*n]=v;
  }
  for (int i=int(n)-1;i>=0;--i) {
    float v=x[i*n];
    for (uint j=i+1;j<n;++j) v=fma(-a[i*n+j],x[j*n],v);
    x[i*n]=v/a[i*n+i];
    if (!isfinite(x[i*n])) atomic_store_explicit(bad,1u,memory_order_relaxed);
  }
}

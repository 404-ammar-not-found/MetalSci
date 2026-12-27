#include <metal_stdlib>
using namespace metal;
// No fill or pivoting. Intersect sorted rows to update only stored columns.
kernel void csr_ilu0(device const int* ptr, device const int* col, device const float* data,
                     device float* lu, device atomic_uint* bad, constant int& n,
                     uint lane [[thread_position_in_grid]]) {
  for (int i=0;i<n;++i) {
    int end=ptr[i+1];
    for (int j=ptr[i];j<end;++j) lu[j]=data[j];
    int j=ptr[i];
    for (;j<end && col[j]<i;++j) {
      int k=col[j], t=ptr[k];
      while (t<ptr[k+1] && col[t]<k) ++t;
      // Earlier rows have already passed the pivot check.
      float factor=lu[j]/lu[t];
      lu[j]=factor;
      int l=j+1;
      for (++t;t<ptr[k+1] && l<end;++t) {
        while (l<end && col[l]<col[t]) ++l;
        if (l<end && col[l]==col[t]) lu[l]=fma(-factor,lu[t],lu[l]);
      }
    }
    if (j==end || col[j]!=i || lu[j]==0) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
    for (int t=ptr[i];t<end;++t) if (!isfinite(lu[t])) {
      atomic_store_explicit(bad,1u,memory_order_relaxed); return;
    }
  }
}

kernel void csr_product(device const int* ptr [[buffer(0)]], device const int* col [[buffer(1)]],
                        device const float* data [[buffer(2)]], device const float* x [[buffer(3)]],
                        device float* y [[buffer(4)]], constant uint& width [[buffer(5)]],
                        uint i [[thread_position_in_grid]]) {
  uint row=i/width;
  float sum=0;
  for (int j=ptr[row]; j<ptr[row+1]; ++j) sum=fma(data[j],x[uint(col[j])*width+i%width],sum);
  y[i]=sum;
}
// Group similar loop lengths in SIMD groups without changing any dot product.
kernel void csr_ordered(device const int* ptr [[buffer(0)]], device const int* col [[buffer(1)]],
                        device const float* data [[buffer(2)]], device const float* x [[buffer(3)]],
                        device float* y [[buffer(4)]], device const uint* order [[buffer(5)]],
                        constant uint& width [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  uint row=order[i/width], c=i%width;
  float sum=0;
  for (int j=ptr[row]; j<ptr[row+1]; ++j) sum=fma(data[j],x[uint(col[j])*width+c],sum);
  y[row*width+c]=sum;
}
// Each lane processes four RHS columns, retaining the CSR traversal and
// explicit FMA sequence for every individual result (including duplicates).
kernel void csr_spmm4(device const int* ptr [[buffer(0)]], device const int* col [[buffer(1)]],
                      device const float* data [[buffer(2)]], device const float4* x [[buffer(3)]],
                      device float4* y [[buffer(4)]], constant uint& width [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  uint stride=width/4, row=i/stride;
  float4 sum=0;
  for (int j=ptr[row]; j<ptr[row+1]; ++j)
    sum=fma(float4(data[j]),x[uint(col[j])*stride+i%stride],sum);
  y[i]=sum;
}
struct CGArgs { uint n, jacobi, op; float tol; };
// state: rho, alpha, beta, target squared norm, status, iterations, scale, residual squared.
// Preserve the ordinary path; only normalise extreme RHS magnitudes. No host readback.
kernel void cg_scale(device const float* b [[buffer(0)]], device float* state [[buffer(1)]],
                     constant CGArgs& a [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup float peaks[256];
  float peak = 0;
  for (uint j=i; j<a.n; j+=256) peak = max(peak, fabs(b[j]));
  peaks[i] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s=128; s; s>>=1) {
    if (i<s) peaks[i] = max(peaks[i], peaks[i+s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!i) {
    float v = peaks[0];
    state[6] = v > 0 && (v < 1e-10f || v > 1e10f) ? v : 1.f;
  }
}
kernel void cg_update(device const float* b [[buffer(0)]], device float* x [[buffer(1)]],
                      device float* r [[buffer(2)]], device float* z [[buffer(3)]],
                      device float* p [[buffer(4)]], device const float* ap [[buffer(5)]],
                      device const float* diagonal [[buffer(6)]], device const float* state [[buffer(7)]],
                      constant CGArgs& a [[buffer(8)]], uint i [[thread_position_in_grid]]) {
  if (a.op == 3 || a.op == 4) {
    if ((a.op == 4 || state[4] > 0) && state[6] != 1.f) x[i] *= state[6];
    return;
  }
  if (a.op && state[4]!=0) return;
  if (a.op==2) { p[i]=fma(state[2],p[i],z[i]); return; }
  x[i]=a.op ? fma(state[1],p[i],x[i]) : 0.f;
  r[i]=a.op ? fma(-state[1],ap[i],r[i]) : b[i]/state[6];
  z[i]=a.jacobi ? r[i]/diagonal[i] : r[i];
  if (!a.op) p[i]=z[i];
}
kernel void cg_metrics(device const float* u [[buffer(0)]], device const float* v [[buffer(1)]],
                       device const float* r [[buffer(2)]], device float* state [[buffer(3)]],
                       constant CGArgs& a [[buffer(4)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup float2 partial[256];
  float2 sum=0;
  for (uint j=i; j<a.n; j+=256) sum+=float2(u[j]*v[j],r[j]*r[j]);
  partial[i]=sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s=128; s; s>>=1) {
    if (i<s) partial[i]+=partial[i+s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (i) return;
  if (!a.op) { state[4]=0; state[5]=0; state[3]=partial[0].y*a.tol*a.tol; }
  if (state[4]!=0) return;
  state[7]=partial[0].y;
  float dot=partial[0].x;
  if (a.op==2) state[5]+=1;
  if (!all(isfinite(partial[0]))) state[4]=-1;
  else if (partial[0].y<=state[3]) state[4]=1;
  else if (dot<=0) state[4]=-1;
  else if (a.op==1) state[1]=state[0]/dot;
  else {
    if (a.op) state[2]=dot/state[0];
    state[0]=dot;
  }
}

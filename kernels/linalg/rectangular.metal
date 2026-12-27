#include <metal_stdlib>
using namespace metal;

// Reduced Householder QR and one-sided Jacobi SVD. One small matrix per lane.
// Input scaling keeps column norms and inner products in float32 range.
inline float column_norm(thread float* a, uint m, uint n, uint j, uint start) {
  float scale=0, ss=0;
  for (uint i=start;i<m;++i) scale=max(scale,abs(a[i*n+j]));
  if (!scale) return 0;
  for (uint i=start;i<m;++i) { float v=a[i*n+j]/scale; ss+=v*v; }
  return scale*sqrt(ss);
}
inline float dot_columns(thread float* a, uint m, uint n, uint p, uint q) {
  float sum=0;
  for (uint i=0;i<m;++i) sum+=a[i*n+p]*a[i*n+q];
  return sum;
}
inline void turn(thread float* a,uint m,uint n,uint p,uint q,float c,float s) {
  for (uint i=0;i<m;++i) {
    float x=a[i*n+p], y=a[i*n+q];
    a[i*n+p]=c*x+s*y;
    a[i*n+q]=c*y-s*x;
  }
}
inline bool jacobi(thread float* a,thread float* v,thread float* sigma,uint m,uint n) {
  for (uint j=0;j<n*n;++j) v[j]=float(j/n==j%n);
  bool done=false;
  for (uint sweep=0;sweep<40;++sweep) {
    done=true;
    for (uint p=0;p<n;++p) for (uint q=p+1;q<n;++q) {
      float x=dot_columns(a,m,n,p,p), y=dot_columns(a,m,n,q,q), b=dot_columns(a,m,n,p,q);
      if (min(x,y)<1e-28f || abs(b)<=4.7683716e-7f*sqrt(x)*sqrt(y)) continue;
      done=false;
      float d=(x-y)*.5f, scale=max(abs(d),abs(b));
      d/=scale; b/=scale;
      float t=b/(d+copysign(sqrt(d*d+b*b),d));
      float c=1.f/sqrt(1+t*t), s=c*t;
      turn(a,m,n,p,q,c,s); turn(v,n,n,p,q,c,s);
    }
    if (done) break;
  }
  if (!done) return false;
  for (uint j=0;j<n;++j) sigma[j]=column_norm(a,m,n,j,0);
  for (uint p=0;p<n;++p) {
    uint best=p;
    for (uint j=p+1;j<n;++j) if (sigma[j]>sigma[best]) best=j;
    if (best!=p) {
      turn(a,m,n,p,best,0,1); turn(v,n,n,p,best,0,1);
      float tmp=sigma[p]; sigma[p]=sigma[best]; sigma[best]=tmp;
    }
    if (sigma[p]>1e-14f) {
      for (uint i=0;i<m;++i) a[i*n+p]/=sigma[p];
    } else {
      // Complete a numerical null space with reorthogonalised coordinate vectors.
      sigma[p]=0;
      bool found=false;
      for (uint k=0;k<m && !found;++k) {
        for (uint i=0;i<m;++i) a[i*n+p]=float(i==k);
        for (uint pass=0;pass<2;++pass) for (uint j=0;j<p;++j) {
          float dot=dot_columns(a,m,n,p,j);
          for (uint i=0;i<m;++i) a[i*n+p]-=dot*a[i*n+j];
        }
        float norm=column_norm(a,m,n,p,0);
        if (norm>.1f) { for (uint i=0;i<m;++i) a[i*n+p]/=norm; found=true; }
      }
      if (!found) return false;
    }
  }
  return true;
}
inline void reflect(thread float* a, thread float* v, uint m, uint n, uint k, uint start) {
  for (uint j=start;j<n;++j) {
    float dot=0;
    for (uint i=k;i<m;++i) dot+=v[i*n+k]*a[i*n+j];
    for (uint i=k;i<m;++i) a[i*n+j]-=2*dot*v[i*n+k];
  }
}
inline void householder(thread float* a,thread float* v,uint m,uint n) {
  for (uint k=0;k<n;++k) {
    float norm=column_norm(a,m,n,k,k);
    for (uint i=k;i<m;++i) v[i*n+k]=a[i*n+k];
    v[k*n+k]+=copysign(norm,a[k*n+k]);
    float length=column_norm(v,m,n,k,k);
    if (length>0) for (uint i=k;i<m;++i) v[i*n+k]/=length;
    reflect(a,v,m,n,k,k);
  }
}
// Real 2x2 matrices, returning complex pairs. Use det/lambda to avoid
// cancellation in the smaller real root, and the longer null-vector candidate.
kernel void general_pair(device const float4* input [[buffer(0)]], device float2* values [[buffer(1)]],
                         device float2* vectors [[buffer(2)]],device atomic_uint* status [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  float4 a=input[i];
  if (!all(isfinite(a))) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
  float scale=max(max(abs(a.x),abs(a.y)),max(abs(a.z),abs(a.w)));
  if (scale==0) scale=1;
  a/=scale;
  float mid=(a.x+a.w)*.5f, diff=(a.x-a.w)*.5f;
  float disc=diff*diff+a.y*a.z;
  float root=mid+copysign(sqrt(max(0.f,disc)),mid);
  for (uint j=0;j<2;++j) {
    float2 lambda=disc<0 ? float2(mid,(j ? -1.f : 1.f)*sqrt(-disc)) :
        float2(j && root!=0 ? (a.x*a.w-a.y*a.z)/root : root,0);
    float2 x=float2(a.y,0), y=lambda-float2(a.x,0);
    float2 u=lambda-float2(a.w,0), v=float2(a.z,0);
    if (dot(u,u)+dot(v,v)>dot(x,x)+dot(y,y)) { x=u; y=v; }
    float norm=sqrt(dot(x,x)+dot(y,y));
    if (a.y==0 && a.z==0 && a.x==a.w) { x=float2(float(j==0),0); y=float2(float(j==1),0); }
    else if (norm>0) { x/=norm; y/=norm; }
    else { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
    if (!all(isfinite(lambda*scale))) atomic_store_explicit(status,1u,memory_order_relaxed);
    values[2*i+j]=lambda*scale;
    vectors[4*i+j]=x;
    vectors[4*i+j+2]=y;
  }
}

struct FactorArgs { uint m,n,mode; float cutoff; uint nrhs,wide; };
template<uint Capacity>
kernel void factor_matrix(device const float* input [[buffer(0)]],device const float* rhs [[buffer(1)]],
                        device float* first [[buffer(2)]],device float* second [[buffer(3)]],
                        device float* third [[buffer(4)]],device atomic_uint* status [[buffer(5)]],
                        constant FactorArgs& p [[buffer(6)]],uint batch [[thread_position_in_grid]]) {
  uint m=p.m,n=p.n,base=batch*m*n;
  float a[Capacity],v[Capacity],sigma[16];
  float scale=0;
  for (uint i=0;i<m*n;++i) {
    a[i]=input[base+(p.wide ? (i%n)*m+i/n : i)];
    if (!isfinite(a[i])) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
    scale=max(scale,abs(a[i]));
  }
  if (scale==0) scale=1;
  for (uint i=0;i<m*n;++i) a[i]/=scale;
  if (p.mode==0) {
    householder(a,v,m,n);
    for (uint i=0;i<n*n;++i) second[batch*n*n+i]=i/n<=i%n ? a[i]*scale : 0;
    for (uint i=0;i<m*n;++i) a[i]=float(i/n==i%n);
    for (uint j=n;j>0;--j) reflect(a,v,m,n,j-1,0);
    for (uint i=0;i<m*n;++i) first[base+i]=a[i];
  } else {
    if (!jacobi(a,v,sigma,m,n)) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
    if (p.mode==1) {
      for (uint i=0;i<m*n;++i) first[base+i]=a[i];
      for (uint i=0;i<n;++i) second[batch*n+i]=sigma[i]*scale;
      for (uint i=0;i<n*n;++i) third[batch*n*n+i]=v[(i%n)*n+i/n];
    } else {
      // Reuse both singular bases across all RHS columns. In wide mode
      // the factors are those of A^T, so swap left and right roles.
      uint rows=p.wide ? n : m, cols=p.wide ? m : n;
      for (uint k=0;k<p.nrhs;++k) {
      float bscale=0, weights[16];
      for (uint i=0;i<rows;++i) {
        float b=rhs[(batch*rows+i)*p.nrhs+k];
        if (!isfinite(b)) { atomic_store_explicit(status,1u,memory_order_relaxed); return; }
        bscale=max(bscale,abs(b));
      }
      if (!bscale) bscale=1;
      float threshold=sigma[0]*p.cutoff;
      for (uint j=0;j<n;++j) {
        float dot=0;
        for (uint i=0;i<rows;++i)
          dot+=(p.wide ? v[i*n+j] : a[i*n+j])*(rhs[(batch*rows+i)*p.nrhs+k]/bscale);
        weights[j]=sigma[j]>threshold ? dot/sigma[j] : 0;
      }
      for (uint i=0;i<cols;++i) {
        float value=0;
        for (uint j=0;j<n;++j) value+=(p.wide ? a[i*n+j] : v[i*n+j])*weights[j];
        // Apply the exponent difference only after combining the mantissas.
        int be,ae;
        float bm=frexp(bscale,be), am=frexp(scale,ae);
        first[(batch*cols+i)*p.nrhs+k]=ldexp(value*(bm/am),be-ae);
      }
      }
    }
  }
  uint count=p.mode==2 ? (p.wide ? m : n)*p.nrhs : m*n;
  for (ulong i=0;i<count;++i)
    if (!isfinite(first[batch*count+i])) atomic_store_explicit(status,1u,memory_order_relaxed);
  if (p.mode!=2) for (uint i=0;i<(p.mode==0 ? n*n : n);++i)
    if (!isfinite(second[batch*(p.mode==0 ? n*n : n)+i])) atomic_store_explicit(status,1u,memory_order_relaxed);
}
#define FACTOR(name,capacity) template [[host_name(name)]] kernel void factor_matrix<capacity>( \
  device const float*,device const float*,device float*,device float*,device float*, \
  device atomic_uint*,constant FactorArgs&,uint);
FACTOR("rectangular",256)
FACTOR("tall_factor",512)

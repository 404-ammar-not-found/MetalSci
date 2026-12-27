#include <metal_stdlib>
using namespace metal;

// Complex shifted QR, one scaled real input matrix per lane. Store the
// accumulated unitary basis so right eigenvectors need only a triangular solve.
using Pair = float2;
inline Pair cmul(Pair x,Pair y) { return Pair(x.x*y.x-x.y*y.y,x.y*y.x+x.x*y.y); }
inline Pair star(Pair x) { return Pair(x.x,-x.y); }
inline float mag(Pair x) {
  float s=max(abs(x.x),abs(x.y));
  return s==0 ? 0 : s*length(x/s);
}
inline Pair quotient(Pair x,Pair y) {
  float s=mag(y);
  return cmul(x/s,star(y/s));
}
inline Pair square_root(Pair x) {
  float t=sqrt(.5f*(mag(x)+abs(x.x)));
  if (!t) return Pair(0);
  return x.x>=0 ? Pair(t,x.y/(2*t)) : Pair(abs(x.y)/(2*t),copysign(t,x.y));
}
// G = [c s; -conj(s) c] annihilates the lower component.
struct Rotation { float c; Pair s; };
inline Rotation rotation(Pair a,Pair b) {
  float x=mag(a), y=mag(b), scale=max(x,y);
  if (y==0) return {1,Pair(0)};
  float h=scale*length(Pair(x,y)/scale);
  return {x/h,cmul(x==0 ? Pair(1,0) : a/x,star(b)/h)};
}
inline void rows(thread Pair* a,uint n,uint p,uint start,Rotation g) {
  for (uint j=start;j<n;++j) {
    uint k=p*n+j;
    Pair x=a[k], y=a[k+n];
    a[k]=g.c*x+cmul(g.s,y);
    a[k+n]=g.c*y-cmul(star(g.s),x);
  }
}
inline void columns(thread Pair* a,uint n,uint p,Rotation g) {
  for (uint i=0;i<n;++i) {
    uint k=i*n+p;
    Pair x=a[k],y=a[k+1];
    a[k]=g.c*x+cmul(star(g.s),y);
    a[k+1]=g.c*y-cmul(g.s,x);
  }
}
inline bool schur(thread Pair* a,thread Pair* q,uint n) {
  for (uint j=0;j+2<n;++j) for (uint i=n-1;i>j+1;--i) {
    Rotation g=rotation(a[(i-1)*n+j],a[i*n+j]);
    rows(a,n,i-1,j,g);
    a[i*n+j]=0;
    columns(a,n,i-1,g); columns(q,n,i-1,g);
  }
  for (uint last=n-1;last>0;--last) {
    uint k=last*n+last;
    uint step=0;
    while (mag(a[k-1])>2.3841858e-7f*(mag(a[k])+mag(a[k-n-1])+1e-6f)) {
      if (++step>96) return false;
      Pair delta=(a[k-n-1]-a[k])*.5f;
      Pair root=square_root(cmul(delta,delta)+cmul(a[k-n],a[k-1]));
      Pair shift=a[k]+delta+(mag(delta+root)<mag(delta-root) ? root : -root);
      if (step%12==0) shift=a[k]+Pair(0,mag(a[k-1]));
      Rotation rot[16];
      for (uint i=0;i<=last;++i) a[i*n+i]-=shift;
      for (uint j=0;j<last;++j) {
        rot[j]=rotation(a[j*n+j],a[(j+1)*n+j]);
        rows(a,n,j,j,rot[j]); a[(j+1)*n+j]=0;
      }
      for (uint j=0;j<last;++j) {
        columns(a,n,j,rot[j]); columns(q,n,j,rot[j]);
      }
      for (uint i=0;i<=last;++i) a[i*n+i]+=shift;
    }
    a[k-1]=0;
  }
  return true;
}
kernel void general_schur(device const float* src [[buffer(0)]], device Pair* eigen [[buffer(1)]],
                          device Pair* vectors [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                          constant uint& n [[buffer(4)]],uint batch [[thread_position_in_grid]]) {
  Pair a[256], q[256];
  uint base=batch*n*n;
  float scale=0;
  for (uint i=0;i<n*n;++i) {
    float x=src[base+i];
    if (!isfinite(x)) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
    scale=max(scale,abs(x));
    a[i]=Pair(x,0); q[i]=Pair(float(i%n==i/n),0);
  }
  if (scale==0) scale=1;
  for (uint i=0;i<n*n;++i) a[i]/=scale;
  if (!schur(a,q,n)) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
  for (uint j=0;j<n;++j) {
    Pair lambda=a[j*n+j], x[16];
    if (!all(isfinite(lambda*scale))) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
    eigen[batch*n+j]=lambda*scale;
    x[j]=Pair(1,0);
    for (int i=int(j)-1;i>=0;--i) {
      Pair sum=0;
      for (uint k=i+1;k<=j;++k) sum+=cmul(a[i*n+k],x[k]);
      Pair denom=lambda-a[i*n+i];
      if (mag(denom)<1.1920929e-7f) denom=Pair(1.1920929e-7f,0);
      x[i]=quotient(sum,denom);
      float s=max(1.f,mag(x[i]));
      for (uint k=i;k<=j;++k) x[k]/=s;
    }
    float norm=0;
    for (uint i=0;i<n;++i) {
      Pair v=0;
      for (uint k=0;k<=j;++k) v+=cmul(q[i*n+k],x[k]);
      vectors[base+i*n+j]=v;
      norm+=dot(v,v);
    }
    if (!(norm>0) || !isfinite(norm)) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
    for (uint i=0;i<n;++i) vectors[base+i*n+j]/=sqrt(norm);
  }
}

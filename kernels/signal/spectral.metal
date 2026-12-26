#include <metal_stdlib>
using namespace metal;

// Radix-2 decimation in time: only stage 1 reads bit-reversed indices.
struct Stage { uint n, width, inverse, real_input; };
kernel void fft_stage(device const float2* x [[buffer(0)]], device float2* out [[buffer(1)]],
                      constant Stage& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint h = p.width/2, j = i%h, k = (i/h)*p.width+j;
  uint u = k, v = k+h;
  if (p.width == 2) {
    u = reverse_bits(u) >> (clz(p.n)+1);
    v = reverse_bits(v) >> (clz(p.n)+1);
  }
  float angle = (p.inverse ? 2.f : -2.f)*M_PI_F*float(j)/float(p.width);
  float c = cos(angle), s = sin(angle);
  device const float* real = reinterpret_cast<device const float*>(x);
  float2 a = p.real_input ? float2(real[u], 0.f) : x[u];
  float2 b = p.real_input ? float2(real[v], 0.f) : x[v];
  float2 t = float2(c*b.x-s*b.y, s*b.x+c*b.y);
  float scale = p.inverse ? 0.5f : 1.f;
  out[k] = (a+t)*scale;
  out[k+h] = (a-t)*scale;
}

struct MixedStage { uint n, inner, radix, width, inverse, real; };
inline float2 complex_mul(float2 a, float2 b) {
  return float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
}

// One lane performs R adjacent binary butterflies in registers. At the first
// stage the low log2(R) bits are reversed as separate radix-2 digits, not
// as one base-R digit. All remaining odd digits are zero in this stage.
template <uint R>
inline void binary_block(device const float* x, device float2* y, constant MixedStage& p, uint tid) {
  uint prev = p.width/R, lane = tid%p.inner;
  uint q = tid/p.inner, k = q%prev;
  uint base = (q/prev)*p.width*p.inner + lane;
  float2 v[R];
  #pragma unroll
  for (uint j=0; j<R; ++j) {
    uint a = base + (k+j*prev)*p.inner;
    if (prev == 1) {
      uint line = (a/p.inner)%p.n;
      uint bits = ctz(p.n);
      uint reversed = (reverse_bits(line) >> (32-bits)) * (p.n >> bits);
      uint rest = p.n >> bits, odd = line >> bits;
      for (uint r=3; rest>1; r+=2) {
        if (r > rest/r) r=rest;
        while (rest>1 && rest%r==0) { rest/=r; reversed+=(odd%r)*rest; odd/=r; }
      }
      a = a-line*p.inner+reversed*p.inner;
    }
    v[j] = p.real ? float2(x[a],0.f) : float2(x[2*a],x[2*a+1]);
  }
  #pragma unroll
  for (uint h=1; h<R; h*=2) {
    #pragma unroll
    for (uint j=0; j<R/2; ++j) {
      uint u = (j/h)*2*h+j%h;
      float angle = (p.inverse ? 1.f : -1.f)*M_PI_F*float(k+(j%h)*prev)/float(h*prev);
      float2 a = v[u], b = complex_mul(v[u+h],float2(cos(angle),sin(angle)));
      float scale = p.inverse ? 0.5f : 1.f;
      v[u] = (a+b)*scale;
      v[u+h] = (a-b)*scale;
    }
  }
  #pragma unroll
  for (uint j=0; j<R; ++j) y[base+(k+j*prev)*p.inner] = v[j];
}
#define BINARY_BLOCK(R) \
kernel void fft_block_##R(device const float* x [[buffer(0)]], device float2* y [[buffer(1)]], \
                         constant MixedStage& p [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
  binary_block<R>(x,y,p,i); \
}
BINARY_BLOCK(2)
BINARY_BLOCK(4)
BINARY_BLOCK(8)
BINARY_BLOCK(16)

struct ChirpArgs { uint n, inner, padded, inverse, real; };
kernel void chirp_pack(device const float* x [[buffer(0)]], device float2* y [[buffer(1)]],
                       device const float2* chirp [[buffer(2)]], constant ChirpArgs& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  uint j=i%p.padded, row=i/p.padded;
  if (j>=p.n) { y[i]=0; return; }
  uint a=(row/p.inner*p.n+j)*p.inner+row%p.inner;
  y[i]=complex_mul(p.real ? float2(x[a],0.f) : float2(x[2*a],x[2*a+1]),chirp[j]);
}
kernel void chirp_product(device float2* x [[buffer(0)]], device const float2* b [[buffer(1)]],
                          constant ChirpArgs& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  x[i]=complex_mul(x[i],b[i%p.padded]);
}
kernel void chirp_unpack(device const float2* x [[buffer(0)]], device float2* y [[buffer(1)]],
                         device const float2* chirp [[buffer(2)]], constant ChirpArgs& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  uint j=(i/p.inner)%p.n, row=i/(p.n*p.inner)*p.inner+i%p.inner;
  float2 value=complex_mul(x[row*p.padded+j],chirp[j]);
  y[i]=p.inverse ? value/float(p.n) : value;
}

// Each lane computes one output in one strided line, batching all other axes.
kernel void fft_mixed(device const float* x [[buffer(0)]], device float2* y [[buffer(1)]],
                      constant MixedStage& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint line=(i/p.inner)%p.n, base=i-line*p.inner;
  uint prev=p.width/p.radix, k=line%p.width;
  float2 sum=0;
  for (uint j=0; j<p.radix; ++j) {
    uint q=line-k+k%prev+j*prev;
    if (prev==1) {
      // Reverse mixed-radix digits once at the first stage of this axis.
      uint rest=p.n, rev=0, r=2;
      while (rest>1) {
        while (r<=rest/r && rest%r) ++r;
        if (r>rest/r) r=rest;
        rest/=r;
        rev+=(q%r)*rest;
        q/=r;
      }
      q=rev;
    }
    uint a=base+q*p.inner;
    float2 value=p.real ? float2(x[a],0.f) : float2(x[2*a],x[2*a+1]);
    float angle=(p.inverse ? 2.f : -2.f)*M_PI_F*float((ulong(j)*k)%p.width)/float(p.width);
    float c=cos(angle), s=sin(angle);
    sum+=float2(c*value.x-s*value.y,s*value.x+c*value.y);
  }
  y[i]=p.inverse ? sum/float(p.radix) : sum;
}

kernel void convolve_full(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                          device float* out [[buffer(2)]], constant uint2& dims [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
  uint start = i >= dims.y ? i-dims.y+1 : 0;
  float sum = 0;
  for (uint j = start; j <= min(i,dims.x-1); ++j) sum = fma(a[j], b[i-j], sum);
  out[i] = sum;
}

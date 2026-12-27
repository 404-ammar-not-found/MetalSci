// Hand-written Metal Shading Language (MSL) elementwise arithmetic kernels.
//
// These are compiled at runtime (newLibraryWithSource:) by KernelLibrary and
// embedded into the binary as a string by cmake/EmbedMetal.cmake.
// Buffer binding convention for the float32 kernels:
//   binary op:  a=[[buffer(0)]] b=[[buffer(1)]] out=[[buffer(2)]] n=[[buffer(3)]]
//   unary op:   a=[[buffer(0)]] out=[[buffer(1)]] n=[[buffer(2)]]
// The trailing `n` is the element count, passed as a push constant so kernels
// can guard against over-dispatch.

#include <metal_stdlib>
using namespace metal;

kernel void ew_integer_fill(device int* out [[buffer(0)]], constant int& value [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) { out[i]=value; }

kernel void ew_integer(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]],
                       device uint* out [[buffer(2)]], constant uint4& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  uint x=a[i], y=p.z ? b[i] : p.y;
  int sx=as_type<int>(x), sy=as_type<int>(y);
  switch (p.x) {
    case 0: out[i]=x+y; break;
    case 1: out[i]=p.w ? y-x : x-y; break;
    case 2: out[i]=x*y; break;
    case 4: out[i]=sx>sy ? x : y; break;
    case 5: out[i]=sx<sy ? x : y; break;
    case 6: out[i]=0u-x; break;
    case 7: out[i]=sx<0 ? 0u-x : x; break;
  }
}

// ---- binary ----
kernel void ew_add(device const float* a   [[buffer(0)]],
                   device const float* b   [[buffer(1)]],
                   device float*       out [[buffer(2)]],
                   constant uint&      n   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = a[gid] + b[gid];
}

kernel void ew_sub(device const float* a   [[buffer(0)]],
                   device const float* b   [[buffer(1)]],
                   device float*       out [[buffer(2)]],
                   constant uint&      n   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = a[gid] - b[gid];
}

kernel void ew_mul(device const float* a   [[buffer(0)]],
                   device const float* b   [[buffer(1)]],
                   device float*       out [[buffer(2)]],
                   constant uint&      n   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = a[gid] * b[gid];
}

kernel void ew_div(device const float* a   [[buffer(0)]],
                   device const float* b   [[buffer(1)]],
                   device float*       out [[buffer(2)]],
                   constant uint&      n   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = a[gid] / b[gid];
}

kernel void ew_max(device const float* a   [[buffer(0)]],
                   device const float* b   [[buffer(1)]],
                   device float*       out [[buffer(2)]],
                   constant uint&      n   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = max(a[gid], b[gid]);
}

kernel void ew_min(device const float* a   [[buffer(0)]],
                   device const float* b   [[buffer(1)]],
                   device float*       out [[buffer(2)]],
                   constant uint&      n   [[buffer(3)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = min(a[gid], b[gid]);
}

// A singleton dimension advances neither the storage pointer nor the allocation.
struct BroadcastArgs { uint rank, op, size[16], x[16], y[16]; };
inline uint2 broadcast_indices(uint i, constant BroadcastArgs& p) {
  uint q = i, x = 0, y = 0;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    uint j = q % p.size[d];
    q /= p.size[d];
    x += j * p.x[d];
    y += j * p.y[d];
  }
  return uint2(x, y);
}

kernel void ew_i32_broadcast(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]],
                            device uint* out [[buffer(2)]], constant BroadcastArgs& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  uint2 idx = broadcast_indices(i,p);
  uint x = a[idx.x], y = b[idx.y];
  switch (p.op) {
    case 0: out[i] = x+y; break;
    case 1: out[i] = x-y; break;
    case 2: out[i] = x*y; break;
    case 4: out[i] = as_type<int>(x)>as_type<int>(y) ? x : y; break;
    case 5: out[i] = as_type<int>(x)<as_type<int>(y) ? x : y; break;
  }
}

struct CompareArgs { uint op, tensor; float scalar; };
kernel void ew_compare(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       device uchar* out [[buffer(2)]], constant CompareArgs& p [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  float x = a[i], y = p.tensor ? b[i] : p.scalar;
  switch (p.op) {
    case 0: out[i] = x < y; break;
    case 1: out[i] = x <= y; break;
    case 2: out[i] = x > y; break;
    case 3: out[i] = x >= y; break;
    case 4: out[i] = x == y; break;
    case 5: out[i] = x != y; break;
  }
}

struct WhereArgs { uint lhs, rhs; float yes, no; };
kernel void ew_where(device const uchar* mask [[buffer(0)]], device const float* a [[buffer(1)]],
                     device const float* b [[buffer(2)]], device float* out [[buffer(3)]],
                     constant WhereArgs& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  out[i] = mask[i] ? (p.lhs ? a[i] : p.yes) : (p.rhs ? b[i] : p.no);
}

kernel void ew_broadcast(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]], constant BroadcastArgs& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  uint2 idx = broadcast_indices(i,p);
  uint x = idx.x, y = idx.y;
  switch (p.op) {
    case 0: out[i] = a[x] + b[y]; break;
    case 1: out[i] = a[x] - b[y]; break;
    case 2: out[i] = a[x] * b[y]; break;
    case 3: out[i] = a[x] / b[y]; break;
    case 4: out[i] = max(a[x], b[y]); break;
    case 5: out[i] = min(a[x], b[y]); break;
  }
}

// One thread per output, fixed-order compensated sum. Requires safe math.
struct AxisArgs { uint width, inner, mean, square; };
inline float2 compensated_add(float2 a, float v) {
  float t = a.x + v;
  if (isfinite(t)) a.y += fabs(a.x) >= fabs(v) ? (a.x - t) + v : (v - t) + a.x;
  return float2(t, a.y);
}

kernel void ew_pack_half(device const float* a [[buffer(0)]], device half* out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { out[i] = half(a[i]); }
kernel void ew_unpack_half(device const half* a [[buffer(0)]], device float* out [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) { out[i] = float(a[i]); }
kernel void ew_unpack_int(device const int* a [[buffer(0)]], device float* out [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) { out[i] = float(a[i]); }
kernel void ew_pack_bf(device const uint* a [[buffer(0)]], device ushort* out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
  uint bits = a[i];
  // Round to nearest even; preserve NaNs even if all payload bits are discarded.
  out[i] = ushort((bits & 0x7fffffffu) > 0x7f800000u ? ((bits >> 16) | 64u)
                 : ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16));
}
kernel void ew_unpack_bf(device const ushort* a [[buffer(0)]], device uint* out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { out[i] = uint(a[i]) << 16; }
kernel void ew_longsum(device const ulong* a [[buffer(0)]],device ulong* out [[buffer(1)]],
                       constant uint2& dims [[buffer(2)]],uint i [[thread_position_in_grid]]) {
  uint base=(i/dims.y)*dims.x*dims.y+i%dims.y;
  ulong sum=0;
  for (ulong j=0;j<dims.x;++j) sum+=a[base+j*dims.y];
  out[i]=sum;
}
kernel void ew_longfloat(device const long* a [[buffer(0)]],device float* out [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { out[i]=float(a[i]); }
kernel void ew_extend(device const int* a [[buffer(0)]],device long* out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { out[i]=long(a[i]); }

kernel void ew_complex(device const float2* a [[buffer(0)]],device const float2* b [[buffer(1)]],
                       device float2* out [[buffer(2)]],constant uint& op [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
  float2 x=a[i],y=b[i];
  if (op==0) out[i]=x+y;
  else if (op==1) out[i]=x-y;
  else if (op==2) out[i]=float2(x.x*y.x-x.y*y.y,x.x*y.y+x.y*y.x);
  else if (op==4) out[i]=float2(x.x,-x.y);
  else {
    float scale=max(abs(y.x),abs(y.y));
    y/=scale; x/=scale;
    out[i]=float2(dot(x,y),x.y*y.x-x.x*y.y)/dot(y,y);
  }
}

kernel void ew_intsum(device const uint* a [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant uint2& dims [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint base = (i/dims.y)*dims.x*dims.y + i%dims.y, value = 0;
  for (uint j=0; j<dims.x; ++j) value += a[base+j*dims.y];
  out[i] = value;
}
kernel void ew_biquad(device const float* a [[buffer(0)]], device const float* c [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint& width [[buffer(3)]],
                       uint row [[thread_position_in_grid]]) {
  float z1=0, z2=0;
  for (uint j=0; j<width; ++j) {
    uint k=row*width+j;
    float x=a[k], y=c[0]*x+z1;
    z1=(c[1]*x-c[3]*y)+z2;
    z2=c[2]*x-c[4]*y;
    out[k]=y;
  }
}
struct Quadrature { uint width, inner; float dx; };
kernel void ew_simpson(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                       constant Quadrature& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint base=(i/p.inner)*p.width*p.inner+i%p.inner;
  float2 acc=0;
  for (uint j=0; j<p.width; ++j) {
    float weight=(j==0 || j==p.width-1) ? 1.f : ((j&1) ? 4.f : 2.f);
    acc=compensated_add(acc,weight*a[base+j*p.inner]);
  }
  out[i]=((acc.x+acc.y)/3.f)*p.dx;
}

kernel void ew_fir(device const float* a [[buffer(0)]], device const float* taps [[buffer(1)]],
                   device float* out [[buffer(2)]], constant uint2& dims [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
  float2 acc = 0;
  uint count = min(i%dims.x+1, dims.y);
  for (uint j=0; j<count; ++j) acc = compensated_add(acc, a[i-j]*taps[j]);
  out[i] = acc.x+acc.y;
}
inline float apply_binary(uint op, float x, float y) {
  switch (op) {
    case 0: return x+y;
    case 1: return x-y;
    case 2: return x*y;
    default: return x/y;
  }
}
struct MapArgs { uint op, tail, mode, width, inner; float scalar; };
kernel void ew_map(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                   device float* out [[buffer(2)]], constant MapArgs& p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
  uint base = (i/p.inner)*p.width*p.inner + i%p.inner;
  float2 acc = 0;
  for (uint j=0; j<p.width; ++j) {
    uint k = base+j*p.inner;
    float v = apply_binary(p.op,a[k],b[k]);
    if (p.tail<4) v = apply_binary(p.tail,v,p.scalar);
    if (!p.mode) { out[i]=v; return; }
    acc = compensated_add(acc,p.mode==2 ? v*v : v);
  }
  float value = acc.x+acc.y;
  if (p.mode==3 && !isfinite(value)) {
    float scale = exp2(ceil(log2(float(p.width))));
    acc = 0;
    for (uint j=0; j<p.width; ++j) {
      uint k=base+j*p.inner;
      float v=apply_binary(p.op,a[k],b[k]);
      if (p.tail<4) v = apply_binary(p.tail,v,p.scalar);
      acc = compensated_add(acc,v/scale);
    }
    value = ((acc.x+acc.y)/float(p.width))*scale;
  } else if (p.mode==3) value /= float(p.width);
  out[i] = value;
}

// Retry only overflowing means. The common path keeps its original order.
inline float scaled_axis_mean(device const float* x, uint width, uint inner) {
  float scale = exp2(ceil(log2(float(width))));
  float2 acc = 0;
  for (uint j=0; j<width; ++j) acc = compensated_add(acc, x[j*inner]/scale);
  return ((acc.x+acc.y)/float(width))*scale;
}

kernel void ew_axis_parallel(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                             constant AxisArgs& p [[buffer(2)]], uint i [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float2 part[256];
  uint start = (i / p.inner) * p.width * p.inner + i % p.inner;
  float2 acc = 0;
  for (ulong j = lane; j < p.width; j += 256) {
    float x = a[start + j * p.inner];
    acc = compensated_add(acc, p.square ? x*x : x);
  }
  part[lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = 128; d; d >>= 1) {
    if (lane < d) {
      float2 b = part[lane+d];
      part[lane] = compensated_add(compensated_add(part[lane], b.x), b.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!lane) {
    float value = part[0].x + part[0].y;
    out[i] = p.mean && !p.square && !isfinite(value) ? scaled_axis_mean(a+start,p.width,p.inner)
           : p.mean ? value / float(p.width) : value;
  }
}

struct Layout { long offset, stride[16]; uint size[16], rank; };
inline long gather_position(constant Layout& p, uint i) {
  long pos = p.offset;
  uint q = i;
  for (int k = int(p.rank)-1; k >= 0; --k) {
    pos += (q % p.size[k]) * p.stride[k];
    q /= p.size[k];
  }
  return pos;
}
kernel void ew_gather(device const uint* a, device uint* out, constant Layout& p,
                      uint i [[thread_position_in_grid]]) {
  out[i] = a[gather_position(p,i)];
}
kernel void ew_gather64(device const ulong* a, device ulong* out, constant Layout& p,
                        uint i [[thread_position_in_grid]]) {
  out[i] = a[gather_position(p,i)];
}

// Linear interpolation on a uniform index grid, clamped to endpoints.
kernel void ew_interp(device const float* table [[buffer(0)]], device const float* q [[buffer(1)]],
                      device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
  float x = q[i];
  if (isnan(x)) { out[i] = x; return; }
  if (x <= 0) { out[i] = table[0]; return; }
  if (x >= float(n-1)) { out[i] = table[n-1]; return; }
  uint j = uint(x);
  float t = x - float(j);
  out[i] = t == 0 ? table[j] : (1-t)*table[j] + t*table[j+1];
}

kernel void ew_axis(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                    constant AxisArgs& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint start = (i / p.inner) * p.width * p.inner + i % p.inner;
  float s = 0, c = 0;
  for (uint j = 0; j < p.width; ++j) {
    float v = a[start + j * p.inner];
    if (p.square) v *= v;
    float t = s + v;
    if (isfinite(t)) c += fabs(s) >= fabs(v) ? (s - t) + v : (v - t) + s;
    s = t;
  }
  out[i] = p.mean && !p.square && !isfinite(s+c) ? scaled_axis_mean(a+start,p.width,p.inner)
         : p.mean ? (s + c) / float(p.width) : s + c;
}

// Shared serial order with ew_axis. One lane owns each output.
// Deterministic accumulation by destination. Invalid labels match no bin.
kernel void ew_group(device const float* ids [[buffer(0)]], device const float* values [[buffer(1)]],
                     device float* out [[buffer(2)]], constant uint* p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  float2 acc = 0;
  for (uint j=0; j<p[0]; ++j) {
    if (ids[j] == float(i/p[1]))
      acc = compensated_add(acc, p[2] ? values[j*p[1]+i%p[1]] : 1.f);
  }
  out[i] = acc.x+acc.y;
}

kernel void ew_bucket_sum(device const uint* rows [[buffer(0)]], device const uint* offsets [[buffer(1)]],
                          device const float* values [[buffer(2)]], device float* out [[buffer(3)]],
                          constant uint* p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  float2 acc=0;
  uint g=i/p[2], f=i%p[2];
  for (uint t=0; t<p[0]; ++t) {
    uint base=t*(p[1]+1)+g;
    for (uint j=offsets[base]; j<offsets[base+1]; ++j)
      acc=compensated_add(acc,p[3] ? values[rows[j]*p[2]+f] : 1.f);
  }
  out[i]=acc.x+acc.y;
}

struct AxisProgram { uint width, inner, op, ddof; float scale; uint root; };

// One SIMD group per output; order differs from the serial two-pass sum.
kernel void ew_moments_simd(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                            constant AxisProgram& p [[buffer(2)]], uint i [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
  uint base = (i/p.inner)*p.width*p.inner + i%p.inner;
  float2 acc = 0;
  for (ulong j=lane; j<p.width; j+=lanes) acc = compensated_add(acc, a[base+j*p.inner]);
  float center = simd_sum(acc.x+acc.y)/float(p.width);
  if (!isfinite(center)) center = scaled_axis_mean(a+base,p.width,p.inner);
  acc = 0;
  for (ulong j=lane; j<p.width; j+=lanes) {
    float delta = a[base+j*p.inner]-center;
    acc = compensated_add(acc, delta*delta);
  }
  float variance = simd_sum(acc.x+acc.y)/float(p.width-p.ddof);
  if (!lane) out[i] = p.root ? sqrt(variance) : variance;
}
kernel void ew_program(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                       constant AxisProgram& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint base = (i/p.inner)*p.width*p.inner+i%p.inner;
  if (p.op == 19 || p.op == 20) {
    uint idx = 0;
    float best = a[base];
    for (uint j=1; j<p.width; ++j) {
      float x = a[base+j*p.inner];
      if (!isnan(best) && (isnan(x) || (p.op == 19 ? x < best : x > best))) {
        best = x;
        idx = j;
      }
    }
    out[i] = float(idx);
    return;
  }
  float2 acc = 0;
  if (p.op == 18) {
    for (uint j=1; j<p.width; ++j) {
      uint t = base+j*p.inner;
      acc = compensated_add(acc, a[t-p.inner]*0.5f + a[t]*0.5f);
    }
    out[i] = (acc.x+acc.y)*p.scale;
    return;
  }
  for (uint j=0; j<p.width; ++j) acc = compensated_add(acc, a[base+j*p.inner]);
  float center = (acc.x+acc.y)/float(p.width);
  if (!isfinite(center)) center = scaled_axis_mean(a+base,p.width,p.inner);
  acc = 0;
  for (uint j=0; j<p.width; ++j) {
    float delta = a[base+j*p.inner]-center;
    acc = compensated_add(acc, delta*delta);
  }
  float variance = (acc.x+acc.y)/float(p.width-p.ddof);
  out[i] = p.root ? sqrt(variance) : variance;
}

kernel void ew_table(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                     device float2* table [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  table[i] = float2(x[i], y[i]);
}
kernel void ew_grid(device const float2* grid [[buffer(0)]], device const float* q [[buffer(1)]],
                        device float* out [[buffer(2)]], constant uint& n [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
  float x = q[i];
  uint lo = 0, hi = n-1;
  if (isnan(x)) { out[i] = x; return; }
  if (x <= grid[lo].x) { out[i] = grid[lo].y; return; }
  if (x >= grid[hi].x) { out[i] = grid[hi].y; return; }
  while (hi-lo > 1) {
    uint mid = lo+(hi-lo)/2;
    if (grid[mid].x <= x) lo = mid; else hi = mid;
  }
  float width = grid[hi].x-grid[lo].x;
  float t = isfinite(width) ? (x-grid[lo].x)/width
                            : (x*.5f-grid[lo].x*.5f)/(grid[hi].x*.5f-grid[lo].x*.5f);
  out[i] = t == 0 ? grid[lo].y : (1-t)*grid[lo].y+t*grid[hi].y;
}

// Bit-preserving copy before destructive factorizations (including subnormals).
kernel void ew_copy(device const uint* a [[buffer(0)]], device uint* out [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  out[i] = a[i];
}

// ---- unary ----
kernel void ew_neg(device const float* a   [[buffer(0)]],
                   device float*       out [[buffer(1)]],
                   constant uint&      n   [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = -a[gid];
}

kernel void ew_abs(device const float* a   [[buffer(0)]],
                   device float*       out [[buffer(1)]],
                   constant uint&      n   [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = fabs(a[gid]);
}

kernel void ew_exp(device const float* a   [[buffer(0)]],
                   device float*       out [[buffer(1)]],
                   constant uint&      n   [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = exp(a[gid]);
}

kernel void ew_sqrt(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) out[i] = sqrt(a[i]);
}

// Uniform operation and argument order: no scalar-sized GPU allocations.
struct ScalarArgs { float value; uint op; uint first; uint n; };
kernel void ew_scalar(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                      constant ScalarArgs& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  float x = p.first ? p.value : a[i];
  float y = p.first ? a[i] : p.value;
  switch (p.op) {
    case 0: out[i] = x + y; break;
    case 1: out[i] = x - y; break;
    case 2: out[i] = x * y; break;
    case 3: out[i] = x / y; break;
    case 4: out[i] = max(x, y); break;
    case 5: out[i] = min(x, y); break;
  }
}

// The opcodes are uniform across the grid. Keep each original rounding point.
struct ChainArgs { uint count, op[16], bits[16]; };
kernel void ew_chain(device const float* a [[buffer(0)]], device float* out [[buffer(1)]],
                     constant ChainArgs& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float x = a[i];
  for (uint j=0; j<p.count; ++j) {
    float y = as_type<float>(p.bits[j]);
    switch (p.op[j]) {
      case 0: x += y; break;
      case 1: x -= y; break;
      case 2: x *= y; break;
      case 3: x /= y; break;
    }
  }
  out[i] = x;
}

struct FillArgs { float value; uint cols; uint n; };
kernel void ew_fill(device float* out [[buffer(0)]], constant FillArgs& p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = (p.cols == 0 || i / p.cols == i % p.cols) ? p.value : 0.0f;
}

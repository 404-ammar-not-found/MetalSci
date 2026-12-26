// Hand-written Metal Shading Language (MSL) elementwise arithmetic kernels.
//
// These are compiled at runtime (newLibraryWithSource:) by KernelLibrary and
// embedded into the binary as a string by cmake/EmbedMetal.cmake. All compute
// is f32 for now. Buffer binding convention:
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
kernel void ew_broadcast(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]], constant BroadcastArgs& p [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  uint q = i, x = 0, y = 0;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    uint j = q % p.size[d];
    q /= p.size[d];
    x += j * p.x[d];
    y += j * p.y[d];
  }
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
kernel void ew_gather(device const uint* a [[buffer(0)]], device uint* out [[buffer(1)]],
                      constant Layout& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  long pos = p.offset;
  uint q = i;
  for (int k = int(p.rank)-1; k >= 0; --k) {
    pos += (q % p.size[k]) * p.stride[k];
    q /= p.size[k];
  }
  out[i] = a[pos];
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

struct AxisProgram { uint width, inner, op, ddof; float scale; };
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
  out[i] = (acc.x+acc.y)/float(p.width-p.ddof);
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

struct FillArgs { float value; uint cols; uint n; };
kernel void ew_fill(device float* out [[buffer(0)]], constant FillArgs& p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = (p.cols == 0 || i / p.cols == i % p.cols) ? p.value : 0.0f;
}

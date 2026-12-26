#include <metal_stdlib>
using namespace metal;

// One running minimum per sample, no batch-by-cluster distance matrix.
kernel void nearest_center(device const float* x [[buffer(0)]],
                           device const float* centers [[buffer(1)]],
                           device float* labels [[buffer(2)]],
                           constant uint* dims [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    float best = INFINITY;
    uint label = 0;
    for (uint j = 0; j < dims[1]; ++j) {
        float distance = 0;
        for (uint d = 0; d < dims[0]; ++d) {
            float diff = x[i*dims[0]+d] - centers[j*dims[0]+d];
            distance = fma(diff, diff, distance);
        }
        if (distance < best) { best = distance; label = j; }
    }
    labels[i] = float(label);
}

struct LayoutArgs {
  long offset, stride[16], other, step[16];
  uint size[16], rank, op, rhs;
  float scalar;
};

// For reductions the recorded layout puts the reduced dimension last.
kernel void layout_compute(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                           device float* out [[buffer(2)]], constant LayoutArgs& p [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
  long pos = p.offset, other = p.other;
  uint q = i;
  for (int k = int(p.rank)-1-int(p.op >= 10); k >= 0; --k) {
    pos += long(q % p.size[k])*p.stride[k];
    if (p.rhs == 2) other += long(q % p.size[k])*p.step[k];
    q /= p.size[k];
  }
  if (p.op >= 10) {
    float s = 0, c = 0;
    uint n = p.size[p.rank-1];
    for (uint j = 0; j < n; ++j) {
      float x = a[pos + long(j)*p.stride[p.rank-1]], t = s+x;
      if (isfinite(t)) c += fabs(s) >= fabs(x) ? (s-t)+x : (x-t)+s;
      s = t;
    }
    if (p.op == 11 && !isfinite(s+c)) {
      float scale=exp2(ceil(log2(float(n))));
      s=0; c=0;
      for (uint j=0; j<n; ++j) {
        float x=a[pos+long(j)*p.stride[p.rank-1]]/scale, t=s+x;
        if (isfinite(t)) c += fabs(s)>=fabs(x) ? (s-t)+x : (x-t)+s;
        s=t;
      }
      out[i]=((s+c)/float(n))*scale;
    } else out[i] = p.op == 11 ? (s+c)/float(n) : s+c;
    return;
  }
  float x = a[pos], y = p.scalar;
  if (p.rhs == 1) y = b[i];
  if (p.rhs == 2) y = b[other];
  if (p.rhs == 3) { y = x; x = p.scalar; }
  switch (p.op) {
    case 0: out[i] = x+y; break;
    case 1: out[i] = x-y; break;
    case 2: out[i] = x*y; break;
    case 3: out[i] = x/y; break;
    case 4: out[i] = max(x,y); break;
    case 5: out[i] = min(x,y); break;
    case 6: out[i] = -x; break;
    case 7: out[i] = fabs(x); break;
    case 8: out[i] = exp(x); break;
    case 9: out[i] = sqrt(x); break;
  }
}

struct Region { uint src, dst, width, start, target; };
kernel void copy_region(device const uint* a [[buffer(0)]], device uint* out [[buffer(1)]],
                        constant Region& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint row = i / p.width, col = i % p.width;
  out[row*p.dst+p.target+col] = a[row*p.src+p.start+col];
}

kernel void grid_interp(device const float2* grid [[buffer(0)]], device const float* q [[buffer(1)]],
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

kernel void special_unary(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                          constant uint& op [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float a = x[i];
  if (op == 0) {
    out[i] = a > 0 ? 1/(1+exp(-a)) : exp(a)/(1+exp(a));
  } else {
    // Abramowitz & Stegun 7.1.26, max approximation error 1.5e-7 before f32 rounding.
    float t = 1/(1+0.3275911f*fabs(a));
    float y = (((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;
    out[i] = a == 0 ? a : copysign(1-y*exp(-a*a), a);
  }
}

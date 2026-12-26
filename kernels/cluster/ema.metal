#include <metal_stdlib>
using namespace metal;

// The order buffer is uploaded or generated once per epoch. Labels use original row order.
struct Batch { uint n, d, k, start, count, mode, seed; float alpha, threshold; uint tiles; };
kernel void assign_rows(device const float* data [[buffer(0)]], device const float* centers [[buffer(1)]],
                        device const uint* order [[buffer(2)]], device uint* labels [[buffer(3)]],
                        constant Batch& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint row = p.mode ? i : order[p.start+i];
  float best = INFINITY;
  uint group = 0;
  for (uint j=0; j<p.k; ++j) {
    float dist = 0;
    for (uint f=0; f<p.d; ++f) {
      float dx = data[row*p.d+f]-centers[j*p.d+f];
      dist = fma(dx, dx, dist);
    }
    if (dist < best) { best = dist; group = j; }
  }
  labels[row] = group;
}

// Four queries per lane reuse each centroid load. Same feature and tie order.
kernel void assign_tile(device const float* x [[buffer(0)]], device const float* c [[buffer(1)]],
                        device const uint* order [[buffer(2)]], device uint* labels [[buffer(3)]],
                        constant Batch& p [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  uint4 row;
  for (uint r=0; r<4; ++r) {
    uint i=min(tid*4+r,p.count-1);
    row[r]=p.mode ? i : order[p.start+i];
  }
  float4 best=INFINITY;
  uint4 group=0;
  for (uint j=0; j<p.k; ++j) {
    float4 dist=0;
    for (uint f=0; f<p.d; ++f) {
      float4 a;
      for (uint r=0; r<4; ++r) a[r]=x[row[r]*p.d+f];
      float4 delta=a-c[j*p.d+f];
      dist=fma(delta,delta,dist);
    }
    group=select(group,uint4(j),dist<best);
    best=min(best,dist);
  }
  for (uint r=0; r<4 && tid*4+r<p.count; ++r) labels[row[r]]=group[r];
}

// A permutation of the next power-of-two domain, restricted by cycle walking.
// Each operation is invertible modulo 2^bits (odd multipliers, xor shifts).
kernel void parallel_rows(device uint* order [[buffer(0)]], constant uint2& p [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
  uint bits=32u-clz(max(1u,p.x-1u)), mask=(1u<<bits)-1u;
  uint shift=max(1u,bits/2u), x=i;
  do {
    x=(x+p.y)&mask;
    x=((x^(x>>shift))*0x7feb352du+(p.y>>16))&mask;
    x=((x^(x>>max(1u,bits/3u)))*0x846ca68bu+(p.y>>8))&mask;
    x=((x^(x>>shift))*0x9e3779b9u+(p.y>>4))&mask;
    x^=x>>shift;
  } while (x>=p.x);
  order[i]=x;
}

// Seeded Fisher-Yates. Reject incomplete ranges instead of biased modulo draws.
kernel void shuffle_rows(device uint* order [[buffer(0)]], constant uint2& p [[buffer(1)]]) {
  uint state=p.y;
  for (uint i=0; i<p.x; ++i) {
    uint bound=i+1, limit=(0u-bound)%bound;
    uint draw;
    do {
      state+=0x9e3779b9u;
      draw=state;
      draw=(draw^(draw>>16))*0x7feb352du;
      draw=(draw^(draw>>15))*0x846ca68bu;
      draw^=draw>>16;
    } while (draw<limit);
    uint j=draw%bound;
    if (j!=i) order[i]=order[j];
    order[j]=i;
  }
}

// One writer per cluster/feature. Feature zero publishes the next count.
// Recompute the count locally to avoid a second dispatch or a read/write race.
kernel void ema_rows(device const float* data [[buffer(0)]], device float* centers [[buffer(1)]],
                     device const uint* rows [[buffer(2)]], device const uint* offsets [[buffer(3)]],
                     device float* sums [[buffer(4)]], device const float* counts [[buffer(5)]],
                     device float* next [[buffer(6)]], constant Batch& p [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
  uint j = i/p.d;
  float count = p.mode ? 0.f : (1-p.alpha)*counts[j];
  float sum = p.mode ? 0.f : (1-p.alpha)*sums[i];
  uint hits = 0;
  for (uint t=0; t<p.tiles; ++t) {
    uint base=t*(p.k+1)+j;
    for (uint r=offsets[base]; r<offsets[base+1]; ++r) {
      sum += p.alpha * data[rows[r]*p.d+i%p.d];
      ++hits;
    }
  }
  count += p.alpha * float(hits);
  if (i%p.d == 0) next[j] = count;
  sums[i] = sum;
  if (count > 0) centers[i] = sum/count;
}

// Serial weighted sampling without replacement. Freeze eligibility before splitting.
kernel void revive_rows(device float* centers [[buffer(0)]], device float* sums [[buffer(1)]],
                        device float* counts [[buffer(2)]], device uint* flags [[buffer(3)]],
                        device uint* revivals [[buffer(4)]], constant Batch& p [[buffer(5)]]) {
  float total = 0;
  for (uint j=0; j<p.k; ++j) total += counts[j];
  float cutoff = p.threshold*(total/float(p.k));
  for (uint j=0; j<p.k; ++j) flags[j] = counts[j] < cutoff ? 0 : 1;
  uint state = p.seed;
  for (uint j=0; j<p.k; ++j) {
    if (flags[j]) continue;
    float weight = 0;
    for (uint l=0; l<p.k; ++l) if (flags[l]==1) weight += counts[l];
    if (weight <= 0) break;
    state = 1664525u*state+1013904223u;
    float draw = weight*(float(state>>8)/16777216.f);
    uint donor = 0;
    for (uint l=0; l<p.k; ++l) if (flags[l]==1) {
      donor = l;
      draw -= counts[l];
      if (draw < 0) break;
    }
    flags[donor] = 2;
    counts[donor] *= .5f;
    counts[j] = counts[donor];
    for (uint f=0; f<p.d; ++f) {
      uint a = j*p.d+f, b = donor*p.d+f;
      float delta = (f%2 ? -1.f : 1.f)/1024.f;
      float part = sums[b]*.5f;
      sums[a] = part*(1+delta);
      sums[b] = part*(1-delta);
      centers[a] = sums[a]/counts[j];
      centers[b] = sums[b]/counts[j];
    }
    revivals[0] += 1;
  }
}

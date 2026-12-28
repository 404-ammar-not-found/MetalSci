#include <metal_stdlib>
using namespace metal;

// Philox4x32-10: disjoint counters for sample, stream and draw within a stream.
inline uint4 random_block(uint seed, uint sample_id, uint stream, uint draw) {
  uint4 c(sample_id, stream, draw, 0);
  uint2 key(seed, 0);
  for (uint round = 0; round < 10; ++round) {
    uint2 mult(0xD2511F53u, 0xCD9E8D57u);
    uint2 high = mulhi(mult, c.xz);
    uint2 low = mult * c.xz;
    c = uint4(high.y ^ c.y ^ key.x, low.y, high.x ^ c.w ^ key.y, low.x);
    key += uint2(0x9E3779B9u, 0xBB67AE85u);
  }
  return c;
}

inline float uniform01(uint bits) { return (float(bits >> 9) + 0.5f) * 0x1p-23f; }

struct Draw { uint seed, stream, normal; };
kernel void draw_samples(device float* out [[buffer(0)]], constant Draw& p [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
  uint4 r = random_block(p.seed, i, p.stream, 0);
  float u = uniform01(r.x);
  out[i] = p.normal ? sqrt(-2.f * log(u)) * cos(6.283185307f * uniform01(r.y)) : u;
}

struct Density { uint n, width, minimum, capacity, border; float eps; };

inline float separation(device const float* x, uint i, uint j, uint width) {
  float sum = 0;
  for (uint d=0; d<width; ++d) {
    float delta = x[i*width+d]-x[j*width+d];
    sum = fma(delta,delta,sum);
  }
  return sqrt(sum);
}

// Store short rows inline. Dense rows are revisited rather than truncated.
kernel void density_core(device const float* x [[buffer(0)]], device uint* roots [[buffer(1)]],
                         device uint* degree [[buffer(2)]], device uint* edges [[buffer(3)]],
                         device atomic_uint* bad [[buffer(4)]], constant Density& p [[buffer(5)]],
                         uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint count = 0;
  for (uint base=0; base<p.n; base+=32) {
    uint j = base+lane;
    float d = j<p.n ? separation(x,i,j,p.width) : 0;
    if (!isfinite(d)) atomic_store_explicit(bad,1u,memory_order_relaxed);
    uint hit = j<p.n && d<=p.eps;
    uint pos = count+simd_prefix_exclusive_sum(hit);
    if (hit && pos<p.capacity) edges[i*p.capacity+pos] = j;
    count += simd_sum(hit);
  }
  if (!lane) {
    degree[i] = count;
    roots[i] = count>=p.minimum ? i : UINT_MAX;
  }
}

inline uint root(device atomic_uint* roots, uint i) {
  while (i != UINT_MAX) {
    uint next = atomic_load_explicit(roots+i, memory_order_relaxed);
    if (next >= i) return next;
    i = next;
  }
  return UINT_MAX;
}

inline bool link_roots(device atomic_uint* roots, uint i, uint j) {
  uint a = root(roots, i), b = root(roots, j);
  if (a == UINT_MAX || b == UINT_MAX) return false;
  // Only link a larger root to a smaller one. A failed CAS means another edge won.
  while (a != b) {
    uint hi = max(a,b), lo = min(a,b);
    if (atomic_compare_exchange_weak_explicit(roots+hi, &hi, lo, memory_order_relaxed,
                                               memory_order_relaxed)) return true;
    a = root(roots, a);
    b = root(roots, b);
  }
  return false;
}

kernel void density_connect(device const float* x [[buffer(0)]], device atomic_uint* roots [[buffer(1)]],
                            device const uint* degree [[buffer(2)]], device const uint* edges [[buffer(3)]],
                            device uint* labels [[buffer(4)]], constant Density& p [[buffer(5)]],
                            uint i [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  bool border = p.border;
  bool core = degree[i]>=p.minimum;
  if (core && border) { if (!lane) labels[i]=root(roots,i); return; }
  if (!core && !border) return;
  bool dense = degree[i]>p.capacity;
  uint label = UINT_MAX;
  for (uint e=lane; e<(dense ? p.n : degree[i]); e+=32) {
    uint j = dense ? e : edges[i*p.capacity+e];
    if ((!border && j>=i) || degree[j]<p.minimum) continue;
    if (dense && separation(x,i,j,p.width)>p.eps) continue;
    if (border) label=min(label,root(roots,j));
    else link_roots(roots,i,j);
  }
  label = simd_min(label);
  if (border && !lane) labels[i]=label;
}

struct Tree { uint n, width, k; };

kernel void closest_outside(device const float* x [[buffer(0)]], device const float* knn [[buffer(1)]],
                            device const uint* groups [[buffer(2)]], device uint* targets [[buffer(3)]],
                            device float* costs [[buffer(4)]], device atomic_uint* best [[buffer(5)]],
                            constant Tree& p [[buffer(6)]], uint i [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  uint target = UINT_MAX;
  float cost = INFINITY, core = knn[i*p.k+p.k-1];
  for (uint j=lane; j<p.n; j+=32) {
    if (groups[j]==groups[i]) continue;
    float v = max(separation(x,i,j,p.width),max(core,knn[j*p.k+p.k-1]));
    if (v<cost) { cost=v; target=j; }
  }
  float value = simd_min(cost);
  uint id = simd_min(cost==value ? target : UINT_MAX);
  if (!lane) {
    costs[i]=value;
    targets[i]=id;
    atomic_fetch_min_explicit(best+groups[i],as_type<uint>(value),memory_order_relaxed);
  }
}

kernel void choose_source(device const uint* groups [[buffer(0)]], device const float* costs [[buffer(1)]],
                          device const float* best [[buffer(2)]], device atomic_uint* sources [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
  if (costs[i]==best[groups[i]]) atomic_fetch_min_explicit(sources+groups[i],i,memory_order_relaxed);
}

kernel void merge_tree(device atomic_uint* roots [[buffer(0)]], device const uint* sources [[buffer(1)]],
                       device const uint* targets [[buffer(2)]], device const float* costs [[buffer(3)]],
                       device uint2* edges [[buffer(4)]], device float* weights [[buffer(5)]],
                       device atomic_uint* count [[buffer(6)]], uint group [[thread_position_in_grid]]) {
  uint i = sources[group];
  if (i==UINT_MAX) return;
  uint j = targets[i];
  if (j!=UINT_MAX && link_roots(roots,i,j)) {
    uint slot = atomic_fetch_add_explicit(count,1u,memory_order_relaxed);
    edges[slot] = uint2(i,j);
    weights[slot] = costs[i];
  }
}

kernel void tree_round(device atomic_uint* roots [[buffer(0)]], device uint* groups [[buffer(1)]],
                       device uint* sources [[buffer(2)]], device float* best [[buffer(3)]],
                       constant uint& start [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (start) atomic_store_explicit(roots+i,i,memory_order_relaxed);
  groups[i] = start ? i : root(roots,i);
  sources[i] = UINT_MAX;
  best[i] = INFINITY;
}

struct Layout { uint n, epoch, epochs, negatives, seed; float a, b, rate; };
kernel void umap_step(device const float2* xy [[buffer(0)]], device float2* next [[buffer(1)]],
                      device const uint* offsets [[buffer(2)]], device const uint* ids [[buffer(3)]],
                      device const float* weights [[buffer(4)]], constant Layout& p [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  float2 x = xy[i], delta = 0;
  for (uint e = offsets[i]; e < offsets[i+1]; ++e) {
    if (uniform01(random_block(p.seed,e,p.epoch,0).x) > weights[e]) continue;
    float2 diff = x - xy[ids[e]];
    float r = dot(diff,diff);
    if (r > 0) {
      float ar = p.a * pow(r,p.b);
      delta += clamp((-2*p.b * ar / (r*(1+ar))) * diff, -4.f, 4.f);
    }
    for (uint k = 0; k < p.negatives; ++k) {
      uint j = mulhi(random_block(p.seed,e,p.epoch,k+1).x,p.n);
      diff = x - xy[j];
      r = dot(diff,diff);
      float force = 2*p.b / ((0.001f + r)*(1+p.a*pow(r,p.b)));
      delta += clamp(force * diff, -4.f, 4.f);
    }
  }
  float alpha = p.rate * (1.f - float(p.epoch)/p.epochs);
  next[i] = x + alpha * clamp(delta, -4.f, 4.f);
}

inline float group_sum(float x, threadgroup float* partial, uint i) {
  partial[i]=x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride=128; stride; stride/=2) {
    if (i<stride) partial[i]+=partial[i+stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float sum = partial[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}

struct Ridge { uint width, outputs, steps; };

// One independent system per group; keep the CG recurrence in shared memory.
kernel void ridge_cg(device const float* gram [[buffer(0)]], device const float* rhs [[buffer(1)]],
                     device const float* penalty [[buffer(2)]], device float* result [[buffer(3)]],
                     constant Ridge& p [[buffer(4)]], uint col [[threadgroup_position_in_grid]],
                     uint i [[thread_index_in_threadgroup]]) {
  threadgroup float direction[256], partial[256];
  uint index = i*p.outputs+col;
  float x = 0, r = i<p.width ? rhs[index] : 0;
  direction[i] = r;
  float norm = group_sum(r*r,partial,i);
  float limit = norm*1e-10f;
  for (uint step=0; step<p.steps && norm>limit; ++step) {
    float image = 0;
    if (i<p.width) {
      for (uint j=0; j<p.width; ++j) image = fma(gram[i*p.width+j],direction[j],image);
      image = fma(penalty[i],direction[i],image);
    }
    float alpha = norm/group_sum(image*direction[i],partial,i);
    x = fma(alpha,direction[i],x);
    r = fma(-alpha,image,r);
    float next = group_sum(r*r,partial,i);
    direction[i] = fma(next/norm,direction[i],r);
    norm = next;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (i<p.width) result[index] = x;
}

struct Filter { uint n, width, seed, stream, covariance; };
kernel void weight_scan(device const float* logw [[buffer(0)]], device float* weights [[buffer(1)]],
                        device float* cdf [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                        constant Filter& p [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  threadgroup float peak, total;
  uint block = (p.n+255)/256;
  uint start = t*block, end = min(start+block,p.n);
  float top = -INFINITY;
  for (uint i = start; i < end; ++i) {
    if (isnan(logw[i])) atomic_store_explicit(bad,1u,memory_order_relaxed);
    top = max(top, logw[i]);
  }
  top = simd_max(top);
  if (!lane) partial[group] = top;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!t) {
    peak = partial[0];
    for (uint g=1; g<8; ++g) peak = max(peak,partial[g]);
    if (!isfinite(peak)) atomic_store_explicit(bad,1u,memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0;
  for (uint i = start; i < end; ++i) {
    weights[i] = exp(logw[i]-peak);
    sum += weights[i];
    cdf[i] = sum;
  }
  float offset = simd_prefix_exclusive_sum(sum);
  float subtotal = simd_sum(sum);
  if (!lane) partial[group] = subtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!t) {
    total = 0;
    for (uint g=0; g<8; ++g) { float v = partial[g]; partial[g] = total; total += v; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = start; i < end; ++i) {
    weights[i] /= total;
    cdf[i] = (partial[group] + (offset + cdf[i])) / total;
  }
}

kernel void systematic(device const float* cdf [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* out [[buffer(2)]], constant Filter& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  float u = (i + uniform01(random_block(p.seed,0,p.stream,1).x)) / p.n;
  uint left = 0, right = p.n-1;
  while (left < right) {
    uint mid = (left+right)/2;
    if (cdf[mid] <= u) left = mid+1;
    else right = mid;
  }
  for (uint j=0; j<p.width; ++j) out[i*p.width+j] = x[left*p.width+j];
}

kernel void particle_moments(device const float* x [[buffer(0)]], device const float* weights [[buffer(1)]],
                             device float* means [[buffer(2)]], device float* cov [[buffer(3)]],
                             constant Filter& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[8];
  uint a = group%p.width, b = group/p.width;
  float sum = 0;
  for (uint i=t; i<p.n; i+=256) {
    float v = x[i*p.width+a];
    if (p.covariance) v = (v-means[a])*(x[i*p.width+b]-means[b]);
    sum = fma(weights[i],v,sum);
  }
  float block = simd_sum(sum);
  if (!lane) partial[sg] = block;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!t) {
    float result = 0;
    for (uint j=0; j<8; ++j) result += partial[j];
    if (p.covariance) cov[group] = result;
    else means[a] = result;
  }
}

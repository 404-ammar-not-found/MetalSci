#include <metal_stdlib>
using namespace metal;

struct Spatial { uint metric, rows, count, width, k; };

inline float score(device const float* a, device const float* b, constant Spatial& p) {
  float acc = 0;
  if (p.metric < 2) {
    for (uint i = 0; i < p.width; ++i) {
      float delta = a[i] - b[i];
      acc = fma(delta, delta, acc);
    }
    return p.metric == 0 ? acc : sqrt(acc);
  }
  float aa = 0, bb = 0;
  for (uint i = 0; i < p.width; ++i) {
    acc = fma(a[i], b[i], acc);
    if (p.metric == 2) {
      aa = fma(a[i], a[i], aa);
      bb = fma(b[i], b[i], bb);
    }
  }
  if (p.metric == 3) return acc;
  if (!isfinite(aa) || !isfinite(bb) || !isfinite(acc) || aa == 0 || bb == 0) return NAN;
  return 1 - clamp((acc / sqrt(aa)) / sqrt(bb), -1.f, 1.f);
}

kernel void pair_scores(device const float* q [[buffer(0)]], device const float* db [[buffer(1)]],
                        device float* out [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                        constant Spatial& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  float v = score(q + (i / p.count) * p.width, db + (i % p.count) * p.width, p);
  if (!isfinite(v)) atomic_store_explicit(bad, 1u, memory_order_relaxed);
  out[i] = v;
}

// Each lane keeps its ordered candidates. Only the winning lane advances.
struct Winners {
  float value[32];
  uint id[32];
  uint size;

  void insert(float v, uint j, uint k) {
    uint pos = size;
    while (pos && (v < value[pos-1] || (v == value[pos-1] && j < id[pos-1]))) {
      if (pos < k) {
        value[pos] = value[pos-1];
        id[pos] = id[pos-1];
      }
      --pos;
    }
    if (pos < k) {
      value[pos] = v;
      id[pos] = j;
      size = min(size + 1, k);
    }
  }

  void write(device float* out, device uint* ids, uint k, uint lane, bool reverse) {
    uint pos = 0;
    for (uint rank = 0; rank < k; ++rank) {
      float v = pos < size ? value[pos] : INFINITY;
      float best = simd_min(v);
      uint j = pos < size && v == best ? id[pos] : UINT_MAX;
      uint winner = simd_min(j);
      if (lane == 0) {
        out[rank] = reverse ? -best : best;
        ids[rank] = winner;
      }
      if (j == winner) ++pos;
    }
  }
};

inline void write_tile(thread float* scores, uint begin, uint lane, uint k,
                       device float* out, device uint* ids) {
  for (uint rank=0; rank<k; ++rank) {
    float v = scores[0];
    #pragma unroll
    for (uint i=1; i<8; ++i) v=min(v,scores[i]);
    float best=simd_min(v);
    uint j=UINT_MAX;
    #pragma unroll
    for (uint i=0; i<8; ++i) {
      if (scores[i]==best && isfinite(best)) j=min(j,begin+32*i);
    }
    uint winner=simd_min(j);
    if (!lane) { out[rank]=best; ids[rank]=winner; }
    #pragma unroll
    for (uint i=0; i<8; ++i) if (begin+32*i==winner) scores[i]=INFINITY;
  }
}

kernel void l2_single(device const float* q [[buffer(0)]], device const float* db [[buffer(1)]],
                      device float* out [[buffer(2)]], device uint* ids [[buffer(3)]],
                      device atomic_uint* bad [[buffer(4)]], constant Spatial& p [[buffer(5)]],
                      uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint begin = tile*256+lane;
  float scores[8];
  for (uint i=0; i<8; ++i) {
    uint j = begin+32*i;
    scores[i] = INFINITY;
    if (j>=p.count) continue;
    scores[i] = score(q,db+j*p.width,p);
    if (!isfinite(scores[i])) atomic_store_explicit(bad,1u,memory_order_relaxed);
  }
  write_tile(scores,begin,lane,p.k,out+tile*p.k,ids+tile*p.k);
}

kernel void query_norms(device const float* q [[buffer(0)]], device float* norms [[buffer(1)]],
                        constant Spatial& p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  float v = 0;
  for (uint i=lane; i<p.width; i+=32) {
    float x = q[row*p.width+i];
    v = fma(x,x,v);
  }
  float sum = simd_sum(v);
  if (!lane) norms[row]=sum;
}

kernel void l2_screen(device const float* q [[buffer(0)]], device const float* db [[buffer(1)]],
                      device const float* norms [[buffer(2)]], device const float* query [[buffer(3)]],
                      device const float* dots [[buffer(4)]], device float* out [[buffer(5)]],
                      device uint* ids [[buffer(6)]], device atomic_uint* bad [[buffer(7)]],
                      constant Spatial& p [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]],
                      uint2 grid [[threadgroups_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint begin = g.x*256+lane, row = g.y;
  float lower[8], upper[8];
  for (uint i=0; i<8; ++i) {
    uint j = begin+32*i;
    lower[i] = upper[i] = INFINITY;
    if (j>=p.count) continue;
    float scale = norms[j]+query[row];
    float dist = fma(-2.f,dots[row*p.count+j],scale);
    // Bound both dot-product and direct summation error by a multiple of width*eps.
    float error = 8.f*FLT_EPSILON*p.width*scale + 16.f*p.width*FLT_MIN;
    bool safe = isfinite(dist) && scale < FLT_MAX*0.25f;
    lower[i] = safe ? dist-error : -INFINITY;
    upper[i] = safe ? dist+error : INFINITY;
  }
  float cutoff = INFINITY;
  for (uint rank=0; rank<p.k; ++rank) {
    float best = upper[0];
    for (uint i=1; i<8; ++i) best=min(best,upper[i]);
    cutoff=simd_min(best);
    // Removing all ties at once can only widen the screen.
    for (uint i=0; i<8; ++i) if (upper[i]==cutoff) upper[i]=INFINITY;
  }
  threadgroup uint selected[256];
  uint count = 0;
  for (uint i=0; i<8; ++i) {
    uint j = begin+32*i;
    uint keep = j<p.count && lower[i]<=cutoff;
    uint slot = count+simd_prefix_exclusive_sum(keep);
    if (keep) selected[slot] = j;
    count += simd_sum(keep);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  Winners candidates;
  candidates.size = 0;
  for (uint i=lane; i<count; i+=32) {
    uint j = selected[i];
    float v = score(q+row*p.width,db+j*p.width,p);
    if (!isfinite(v)) atomic_store_explicit(bad,1u,memory_order_relaxed);
    candidates.insert(v,j,p.k);
  }
  uint offset = (row*grid.x+g.x)*p.k;
  candidates.write(out+offset,ids+offset,p.k,lane,false);
}

// A tile reuses each database load across four queries. At most eight rows per lane.
kernel void l2_tile(device const float* q [[buffer(0)]], device const float* db [[buffer(1)]],
                    device float* out [[buffer(2)]], device uint* ids [[buffer(3)]],
                    device atomic_uint* bad [[buffer(4)]], constant Spatial& p [[buffer(5)]],
                    uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint row = 4*group.y, start = group.x*256;
  uint count = min(4u, p.rows-row);
  float4 values[8] = {};
  uint begin = start+lane;
  uint valid = begin<p.count ? min(8u,1+(p.count-1-begin)/32) : 0;
  for (uint d=0; d<p.width; d+=4) {
    uint a = row*p.width+d;
    device const float4* query = (device const float4*)(q+a);
    uint stride = p.width/4;
    float4x4 x = transpose(float4x4(query[0],query[min(1u,count-1)*stride],
                                   query[min(2u,count-1)*stride],query[(count-1)*stride]));
    #pragma unroll
    for (uint i=0; i<8; ++i) {
      if (i>=valid) continue;
      float4 b = *(device const float4*)(db+(begin+32*i)*p.width+d);
      for (uint t=0; t<4; ++t) {
        float4 delta = x[t]-b[t];
        values[i] = fma(delta,delta,values[i]);
      }
    }
  }
  for (uint i=0; i<8; ++i) {
    if (!all(isfinite(values[i]))) atomic_store_explicit(bad,1u,memory_order_relaxed);
    if (p.metric) values[i] = sqrt(values[i]);
    if (i>=valid) values[i] = INFINITY;
  }
  for (uint r=0; r<count; ++r) {
    uint offset = ((row+r)*grid.x+group.x)*p.k;
    float scores[8];
    for (uint i=0; i<8; ++i) scores[i]=values[i][r];
    write_tile(scores, begin, lane, p.k, out+offset, ids+offset);
  }
}

kernel void select_rows_k(device const float* q [[buffer(0)]], device const float* db [[buffer(1)]],
                          device float* out [[buffer(2)]], device uint* ids [[buffer(3)]],
                          device atomic_uint* bad [[buffer(4)]], constant Spatial& p [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint row = group.y, tile = group.x;
  uint start = uint(ulong(tile) * p.count / grid.x);
  uint end = uint(ulong(tile + 1) * p.count / grid.x);
  bool reverse = p.metric == 3 || p.metric == 5;
  Winners candidates;
  candidates.size = 0;
  for (uint j = start + lane; j < end; j += 32) {
    float v = p.metric >= 4 ? q[row*p.count + j] : score(q + row*p.width, db + j*p.width, p);
    if (!isfinite(v)) atomic_store_explicit(bad, 1u, memory_order_relaxed);
    candidates.insert(reverse ? -v : v, j, p.k);
  }
  uint offset = (row * grid.x + tile) * p.k;
  candidates.write(out + offset, ids + offset, p.k, lane, reverse && grid.x == 1);
}

struct Training { uint rows, width, lists, tiles; };

kernel void assign_list(device const float* x [[buffer(0)]], device const float* centers [[buffer(1)]],
                        device uint* labels [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                        constant Training& p [[buffer(4)]], uint i [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  float best = INFINITY;
  uint id = UINT_MAX;
  for (uint j=lane; j<p.lists; j+=32) {
    float v = 0;
    for (uint d=0; d<p.width; ++d) {
      float delta = x[i*p.width+d]-centers[j*p.width+d];
      v = fma(delta,delta,v);
    }
    if (!isfinite(v)) atomic_store_explicit(bad,1u,memory_order_relaxed);
    if (v<best) { best=v; id=j; }
  }
  uint winner = simd_min(best==simd_min(best) ? id : UINT_MAX);
  if (!lane) labels[i]=min(winner,p.lists-1);
}

kernel void update_centers(device const float* x [[buffer(0)]], device const uint* rows [[buffer(1)]],
                           device const uint* offsets [[buffer(2)]], device float* centers [[buffer(3)]],
                           constant Training& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint g = i/p.width, d = i%p.width, n = 0;
  float sum = 0;
  for (uint t=0; t<p.tiles; ++t) {
    uint a = t*(p.lists+1)+g;
    uint start=offsets[a], end=offsets[a+1];
    for (uint j=start; j<end; ++j) sum += x[rows[j]*p.width+d];
    n += end-start;
  }
  if (n) centers[i]=sum/n;
}

kernel void list_sizes(device const uint* offsets [[buffer(0)]], device uint* sizes [[buffer(1)]],
                       constant Training& p [[buffer(2)]], uint g [[thread_position_in_grid]]) {
  uint n = 0;
  for (uint t=0; t<p.tiles; ++t) {
    uint a = t*(p.lists+1)+g;
    n += offsets[a+1]-offsets[a];
  }
  sizes[g+1]=n;
}

kernel void list_prefix(device uint* sizes [[buffer(0)]], constant Training& p [[buffer(1)]]) {
  sizes[0]=0;
  for (uint g=0; g<p.lists; ++g) sizes[g+1]+=sizes[g];
}

kernel void list_order(device const uint* rows [[buffer(0)]], device const uint* offsets [[buffer(1)]],
                       device const uint* starts [[buffer(2)]], device uint* order [[buffer(3)]],
                       constant Training& p [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint pos = starts[g];
  for (uint t=0; t<p.tiles; ++t) {
    uint a = t*(p.lists+1)+g;
    uint start=offsets[a], end=offsets[a+1];
    for (uint j=lane; j<end-start; j+=32) order[pos+j]=rows[start+j];
    pos+=end-start;
  }
}

struct Lists { Spatial shape; uint lists, probes; };

kernel void ivf_search(device const float* q [[buffer(0)]], device const float* db [[buffer(1)]],
                       device const uint* offsets [[buffer(2)]], device const uint* order [[buffer(3)]],
                       device const uint* selected [[buffer(4)]], device float* out [[buffer(5)]],
                       device uint* ids [[buffer(6)]], device atomic_uint* bad [[buffer(7)]],
                       constant Lists& args [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                       uint2 grid [[threadgroups_per_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constant Spatial& p = args.shape;
  uint row = group.y;
  Winners candidates;
  candidates.size = 0;
  for (uint i = group.x; i < args.probes; i += grid.x) {
    uint list = selected[row * args.probes + i];
    if (list >= args.lists) {
      atomic_store_explicit(bad, 1u, memory_order_relaxed);
      continue;
    }
    uint end = min(offsets[list+1], p.count);
    for (uint j = min(offsets[list], end) + lane; j < end; j += 32) {
      uint id = order[j];
      float v = score(q + row*p.width, db + j*p.width, p);
      if (id >= p.count || !isfinite(v)) atomic_store_explicit(bad, 1u, memory_order_relaxed);
      candidates.insert(v, id, p.k);
    }
  }
  uint offset = (row * grid.x + group.x) * p.k;
  candidates.write(out + offset, ids + offset, p.k, lane, false);
}

kernel void merge_rows_k(device const float* values [[buffer(0)]], device const uint* indices [[buffer(1)]],
                         device float* out [[buffer(2)]], device uint* ids [[buffer(3)]],
                         constant Spatial& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint base = row * p.count * p.k;
  Winners candidates;
  candidates.size = 0;
  for (uint i = lane; i < p.count * p.k; i += 32)
    candidates.insert(values[base+i], indices[base+i], p.k);
  candidates.write(out + row*p.k, ids + row*p.k, p.k, lane, p.metric == 3 || p.metric == 5);
}

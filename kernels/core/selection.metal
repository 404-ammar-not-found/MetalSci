#include <metal_stdlib>
using namespace metal;

// Normalise each advanced operand before broadcast. A flat bounds test alone
// would incorrectly accept out-of-range coordinates that cancel across axes.
kernel void selection_normalise(device const int* ids [[buffer(0)]],device uint* out [[buffer(1)]],
                               device atomic_uint* bad [[buffer(2)]],constant uint& width [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
  long x=ids[i];
  if (x<0) x+=long(width);
  if (x<0 || x>=long(width)) atomic_store_explicit(bad,1u,memory_order_relaxed);
  else out[i]=uint(x);
}

kernel void selection_iota(device int* dst [[buffer(0)]],uint i [[thread_position_in_grid]]) {
  dst[i]=int(i);
}
// Serial ordered stores provide last-write-wins semantics for repeated indices.
// Validate every coordinate before writing anything.
template<typename T>
kernel void selection_assign(device T* dst [[buffer(0)]], device const int* ids [[buffer(1)]],
                             device const T* values [[buffer(2)]],device atomic_uint* bad [[buffer(3)]],
                             constant uint4& p [[buffer(4)]],uint lane [[thread_position_in_grid]]) {
  for (ulong i=0;i<p.y;++i) if (uint(ids[i])>=p.x) {
    atomic_store_explicit(bad,1u,memory_order_relaxed); return;
  }
  for (ulong i=0;i<p.y;++i) dst[ids[i]]=values[p.z==1 ? 0 : i];
}

// Winner positions are one-based, leaving zero for untouched destinations.
kernel void clear_winners(device atomic_uint* winners, uint i [[thread_position_in_grid]]) {
  atomic_store_explicit(winners+i,0u,memory_order_relaxed);
}
kernel void elect_winners(device const uint* ids, device atomic_uint* winners,
                          device atomic_uint* bad, constant uint4& p, uint i [[thread_position_in_grid]]) {
  if (ids[i]>=p.x) atomic_store_explicit(bad,1u,memory_order_relaxed);
  else atomic_fetch_max_explicit(winners+ids[i],i+1,memory_order_relaxed);
}
template<typename T>
kernel void store_winners(device T* dst, device const uint* ids, device const T* values,
                          device atomic_uint* winners, device atomic_uint* bad, constant uint4& p,
                          uint i [[thread_position_in_grid]]) {
  if (atomic_load_explicit(bad,memory_order_relaxed)) return;
  if (atomic_load_explicit(winners+ids[i],memory_order_relaxed)==i+1)
    dst[ids[i]]=values[p.z==1 ? 0 : i];
}

#define ASSIGN(T, SERIAL, PARALLEL) \
template [[host_name(SERIAL)]] kernel void selection_assign<T>(device T*,device const int*,device const T*,device atomic_uint*,constant uint4&,uint); \
template [[host_name(PARALLEL)]] kernel void store_winners<T>(device T*,device const uint*,device const T*,device atomic_uint*,device atomic_uint*,constant uint4&,uint);
ASSIGN(uint,"selection_assign","store_winners")
ASSIGN(ulong,"selection_assign64","store_winners64")

// Ordered block counts and offsets avoid nondeterministic atomic append order.
kernel void selection_counts(device const uchar* mask [[buffer(0)]], device uint* counts [[buffer(1)]],
                             constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint count = 0;
  for (ulong j=ulong(i)*256; j<min(ulong(n),ulong(i+1)*256); ++j) count += mask[j]!=0;
  counts[i]=count;
}
kernel void selection_scan(device const uint* counts [[buffer(0)]], device uint* offsets [[buffer(1)]],
                           constant uint& blocks [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  uint pos=0;
  for (uint j=0; j<blocks; ++j) { offsets[j]=pos; pos+=counts[j]; }
  offsets[blocks]=pos;
}
template<typename T>
kernel void selection_write(device const T* x [[buffer(0)]], device const uchar* mask [[buffer(1)]],
                            device const uint* offsets [[buffer(2)]], device T* out [[buffer(3)]],
                            constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint pos=offsets[i];
  for (ulong j=ulong(i)*256; j<min(ulong(n),ulong(i+1)*256); ++j) if (mask[j]) out[pos++]=x[j];
}
template<typename T>
kernel void selection_axis(device const T* x [[buffer(0)]], device const int* ids [[buffer(1)]],
                           device T* out [[buffer(2)]], device atomic_uint* bad [[buffer(3)]],
                           constant uint4& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint row=i/p.y;
  long j=ids[row%p.z];
  if (j<0) j+=long(p.x);
  if (j<0 || j>=long(p.x)) { atomic_store_explicit(bad,1u,memory_order_relaxed); return; }
  out[i]=x[(row/p.z*p.x+uint(j))*p.y+i%p.y];
}
#define GATHER(T, WRITE, AXIS) \
template [[host_name(WRITE)]] kernel void selection_write<T>(device const T*,device const uchar*,device const uint*,device T*,constant uint&,uint); \
template [[host_name(AXIS)]] kernel void selection_axis<T>(device const T*,device const int*,device T*,device atomic_uint*,constant uint4&,uint);
GATHER(uint,"selection_write","selection_axis")
GATHER(ulong,"selection_write64","selection_axis64")

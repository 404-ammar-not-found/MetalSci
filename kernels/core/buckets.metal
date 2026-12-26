#include <metal_stdlib>
using namespace metal;

// Each tile owns a private range in rows and a disjoint table of offsets.
// Counting sort is stable, so walking tiles in order preserves serial roundoff.
struct Bucket { uint count, groups, start, mode, tile; };
inline uint bucket_id(device const uint* ids, uint row, constant Bucket& p) {
  if (p.mode) return ids[row];
  float x=as_type<float>(ids[row]);
  return x>=0 && x<float(p.groups) && floor(x)==x ? uint(x) : p.groups;
}
kernel void bucket_rows(device const uint* ids [[buffer(0)]], device const uint* order [[buffer(1)]],
                        device uint* rows [[buffer(2)]], device uint* offsets [[buffer(3)]],
                        constant Bucket& p [[buffer(4)]], uint t [[thread_position_in_grid]]) {
  uint start=t*p.tile, end=start+min(p.tile,p.count-start);
  device uint* table=offsets+t*(p.groups+1);
  for (uint j=0; j<=p.groups; ++j) table[j]=0;
  for (uint i=start; i<end; ++i) {
    uint row=p.mode==1 ? order[i+p.start] : i;
    uint g=bucket_id(ids,row,p);
    if (g<p.groups) ++table[g+1];
  }
  table[0]=start;
  for (uint j=1; j<=p.groups; ++j) table[j]+=table[j-1];
  // Reverse scatter decrements end offsets into start offsets.
  uint finish=table[p.groups];
  for (uint i=end; i>start; --i) {
    uint row=p.mode==1 ? order[i-1+p.start] : i-1;
    uint g=bucket_id(ids,row,p);
    if (g<p.groups) rows[--table[g+1]]=row;
  }
  for (uint j=0; j<p.groups; ++j) table[j]=table[j+1];
  table[p.groups]=finish;
}

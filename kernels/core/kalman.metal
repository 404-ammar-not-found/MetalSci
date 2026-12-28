#include <metal_stdlib>
using namespace metal;

struct Kalman { uint steps, batch, n, m, schedules; };

// A[t] = (I - K[t] H) F. A single schedule can serve every track.
kernel void kalman_scan(device const float* a [[buffer(0)]],
                        device const float* gain [[buffer(1)]],
                        device const float* z [[buffer(2)]],
                        device const float* initial [[buffer(3)]],
                        device float* states [[buffer(4)]],
                        constant Kalman& p [[buffer(5)]], uint track [[thread_position_in_grid]]) {
  float x[16], next[16];
  for (uint i = 0; i < p.n; ++i) x[i] = initial[track*p.n+i];
  for (uint t = 0; t < p.steps; ++t) {
    uint row = t*p.batch + track;
    for (uint i = 0; i < p.n; ++i) {
      uint r = (p.schedules == 1 ? t : row)*p.n + i;
      float value = 0;
      for (uint j = 0; j < p.n; ++j) value = fma(a[r*p.n+j], x[j], value);
      for (uint j = 0; j < p.m; ++j) value = fma(gain[r*p.m+j], z[row*p.m+j], value);
      next[i] = value;
      states[row*p.n+i] = value;
    }
    for (uint i = 0; i < p.n; ++i) x[i] = next[i];
  }
}

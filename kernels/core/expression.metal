#include <metal_stdlib>
using namespace metal;

struct Program {
  uint count, code[32], bits[32], rank, dims[16], strides[8][16];
};

template<typename T>
inline T execute_expr(thread const T* inputs, constant Program& p) {
  T stack[16], saved[16];
  uint top=0;
  for (uint j=0; j<p.count; ++j) {
    uint op=p.code[j];
    if (op<8) stack[top++]=inputs[op];
    else if (op==8) stack[top++]=T(as_type<float>(p.bits[j]));
    else if (op==13) saved[p.bits[j]]=stack[top-1];
    else if (op==14) stack[top++]=saved[p.bits[j]];
    else {
      T y=stack[--top], x=stack[top-1];
      switch (op) {
        case 9: stack[top-1]=x+y; break;
        case 10: stack[top-1]=x-y; break;
        case 11: stack[top-1]=x*y; break;
        case 12: stack[top-1]=x/y; break;
      }
    }
  }
  return stack[0];
}

// Unsigned instructions define wraparound without signed overflow or float conversions.
template<>
inline uint execute_expr<uint>(thread const uint* inputs, constant Program& p) {
  uint stack[16], saved[16];
  uint top=0;
  for (uint j=0; j<p.count; ++j) {
    uint op=p.code[j];
    if (op<8) stack[top++]=inputs[op];
    else if (op==8) stack[top++]=p.bits[j];
    else if (op==13) saved[p.bits[j]]=stack[top-1];
    else if (op==14) stack[top++]=saved[p.bits[j]];
    else {
      uint y=stack[--top], x=stack[top-1];
      stack[top-1]=op==9 ? x+y : op==10 ? x-y : x*y;
    }
  }
  return stack[0];
}

template<>
inline ulong execute_expr<ulong>(thread const ulong* inputs, constant Program& p) {
  ulong stack[16], saved[16];
  uint top=0;
  for (uint j=0;j<p.count;++j) {
    uint op=p.code[j];
    if (op<8) stack[top++]=inputs[op];
    else if (op==8) stack[top++]=ulong(long(as_type<int>(p.bits[j])));
    else if (op==13) saved[p.bits[j]]=stack[top-1];
    else if (op==14) stack[top++]=saved[p.bits[j]];
    else {
      ulong y=stack[--top], x=stack[top-1];
      stack[top-1]=op==9 ? x+y : op==10 ? x-y : x*y;
    }
  }
  return stack[0];
}

#define EXPR_KERNEL(name,T) \
kernel void name(device const T* a [[buffer(0)]], device const T* b [[buffer(1)]], \
                 device const T* c [[buffer(2)]], device const T* d [[buffer(3)]], \
                 device const T* e [[buffer(4)]], device const T* f [[buffer(5)]], \
                 device const T* g [[buffer(6)]], device const T* h [[buffer(7)]], \
                 device T* out [[buffer(8)]], constant Program& p [[buffer(9)]], \
                 uint i [[thread_position_in_grid]]) { \
  uint idx[8]={i,i,i,i,i,i,i,i}; \
  if (p.rank) { \
    for (uint j=0;j<8;++j) idx[j]=0; \
    uint pos=i; \
    for (uint k=p.rank;k>0;--k) { \
      uint dim=p.dims[k-1], coord=pos%dim; pos/=dim; \
      for (uint j=0;j<8;++j) idx[j]+=coord*p.strides[j][k-1]; \
    } \
  } \
  T inputs[]={a[idx[0]],b[idx[1]],c[idx[2]],d[idx[3]],e[idx[4]],f[idx[5]],g[idx[6]],h[idx[7]]}; \
  out[i]=execute_expr(inputs,p); \
}
EXPR_KERNEL(expr_float,float)
EXPR_KERNEL(expr_half,half)
EXPR_KERNEL(expr_integer,uint)
EXPR_KERNEL(expr_long,ulong)
#ifdef ENABLE_BFLOAT
EXPR_KERNEL(expr_bfloat,bfloat)
#endif

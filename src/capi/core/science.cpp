#include "metalsci/capi/metal_capi.h"
#include "metalsci/ops/fft.h"
#include "metalsci/ops/sparse.h"
#include "plan_adapter.h"
using namespace metalsci;

void* metal_fftn_create(int rank,const int64_t* dims,int count,const int* axes,int inverse) {
  if (!dims || !axes || rank<1 || rank>16 || count<1 || count>rank) return nullptr;
  try { return new FFTPlan({dims,dims+rank},{axes,axes+count},inverse); }
  catch (...) { return nullptr; }
}
void metal_fftn_free(void* plan) { delete static_cast<FFTPlan*>(plan); }
int metal_fftn_run(void* plan,void* input,void* output) {
  if (!plan || !input || !output) return 2;
  try { static_cast<FFTPlan*>(plan)->execute(*storage(input),*storage(output)); return 0; }
  catch (...) { return 1; }
}
void* metal_csr_create(int m,int n,int nz,const int32_t* ptr,const int32_t* idx,const float* data) {
  try { return new CSR(m,n,nz,ptr,idx,data); } catch (...) { return nullptr; }
}
void metal_csr_free(void* matrix) { delete static_cast<CSR*>(matrix); }
int metal_csr_matmul(void* matrix,void* x,void* out) {
  return metal_csr_scheduled(matrix,x,out,0);
}
int metal_csr_scheduled(void* matrix,void* x,void* out,int schedule) {
  if (!matrix || !x || !out || schedule<0 || schedule>2) return 2;
  try { static_cast<CSR*>(matrix)->multiply(*storage(x),*storage(out),static_cast<CSR::Schedule>(schedule)); return 0; }
  catch (...) { return 1; }
}
int metal_csr_cg_metrics(void* matrix,void* rhs,void* x,int steps,float tol,int jacobi,double* residual) {
  if (!matrix || !rhs || !x || !residual) return -2;
  try { return static_cast<CSR*>(matrix)->cg_metrics(*storage(rhs),*storage(x),steps,tol,jacobi,*residual); }
  catch (...) { return -2; }
}
int metal_csr_cg(void* matrix,void* rhs,void* x,int steps,float tol,int jacobi) {
  if (!matrix || !rhs || !x) return -2;
  try { return static_cast<CSR*>(matrix)->cg(*storage(rhs),*storage(x),steps,tol,jacobi); }
  catch (...) { return -2; }
}

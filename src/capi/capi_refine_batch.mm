// C ABI for S6 (include/jaxmetal/capi/metal_capi_refine_batch.h).
#include "jaxmetal/capi/metal_capi_refine_batch.h"

#include "jaxmetal/metal/metal_context.h"
#include "jaxmetal/ops/refine_batch.h"

#include <stdexcept>

using namespace jaxmetal;

extern "C" int metal_refine_batch_f64(const double* A, const double* b, double* x,
                                      float* pivmin, float* corr, int64_t batch, int64_t n,
                                      int iters, int limbs) {
  if (batch < 0 || (batch > 0 && (!A || !b || !x))) return 2;
  try {
    refine_batch_solve_f64(A, b, x, pivmin, corr, batch, n, iters, limbs);
    return 0;
  } catch (const MetalUnavailable&) {
    return 3;
  } catch (const std::invalid_argument&) {
    return 2;
  } catch (...) {
    return 1;
  }
}

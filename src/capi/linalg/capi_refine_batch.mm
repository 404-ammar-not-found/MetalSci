// C ABI for refined batches (include/metalsci/capi/metal_capi_refine_batch.h).
#include "../last_error.h"
#include "metalsci/capi/metal_capi_refine_batch.h"

#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/refine_batch.h"

#include <stdexcept>

using namespace metalsci;

extern "C" int metal_refine_batch_f64(const double *A, const double *b,
                                      double *x, float *pivmin, float *corr,
                                      int64_t batch, int64_t n, int iters,
                                      int limbs) {
  metalsci::capi::clear_last_error();
  if (batch < 0 || (batch > 0 && (!A || !b || !x)))
    return 2;
  try {
    refine_batch_solve_f64(A, b, x, pivmin, corr, batch, n, iters, limbs);
    return 0;
  } catch (const MetalUnavailable &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

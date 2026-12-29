// C ABI for iterative refinement (include/metalsci/capi/metal_capi_refine.h).
#include "metalsci/capi/metal_capi_refine.h"

#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/refine.h"

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace metalsci;

extern "C" {

int metal_refine_solve_spd(const double *A, const double *b, double *x,
                           int64_t n, int max_iter, int reproducible,
                           int groups, int tg, int *iters, int *converged,
                           double *bwd_err, double *factor_ms) {
  RefineInfo info;
  int rc = 1;
  try {
    RefineOptions opt;
    opt.max_iter = max_iter;
    opt.reproducible = reproducible != 0;
    opt.groups = groups;
    opt.tg = tg;
    rc = refine_solve_spd(A, b, x, n, &info, opt);
  } catch (const MetalUnavailable &) {
    rc = 3;
  } catch (const std::invalid_argument &) {
    rc = 2;
  } catch (...) {
    rc = 1;
  }
  if (rc != 0) {
    info.converged = false;
    info.iters = 0;
    if (info.bwd_err == 0.0)
      info.bwd_err = std::numeric_limits<double>::infinity();
    if (x && n > 0 && n <= kRefineMaxN)
      for (int64_t i = 0; i < n; ++i)
        x[i] = std::numeric_limits<double>::quiet_NaN();
  }
  if (iters)
    *iters = info.iters;
  if (converged)
    *converged = info.converged ? 1 : 0;
  if (bwd_err)
    *bwd_err = info.bwd_err;
  if (factor_ms)
    *factor_ms = info.factor_ms;
  return rc;
}

} // extern "C"

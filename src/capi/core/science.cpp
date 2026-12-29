#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/ops/fft.h"
#include "metalsci/ops/resident_solve.h"
#include "metalsci/ops/sparse.h"
#include "metalsci/ops/spatial.h"
#include "plan_adapter.h"
#include <stdexcept>
using namespace metalsci;

using SearchHandle = std::shared_ptr<SearchPlan>;

int metal_search_create(int metric, int rows, int count, int width, int k,
                        void *database, void *norms, void **plan) {
  metalsci::capi::clear_last_error();
  if (!plan)
    return 2;
  *plan = nullptr;
  try {
    auto search = prepare_search({metric, rows, count, width, k},
                                 storage(database), storage(norms));
    *plan = new SearchHandle(std::move(search));
    return 0;
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_search_run(void *plan, void *queries, void *values, void *indices,
                     double *seconds, int split) {
  metalsci::capi::clear_last_error();
  try {
    auto q = storage(queries), out = storage(values), ids = storage(indices);
    if (!plan || !q || !out || !ids || (split && !seconds))
      return 2;
    SearchTiming t{};
    run_search(**static_cast<SearchHandle *>(plan), *q, *out, *ids,
               seconds ? &t : nullptr, split);
    if (seconds) {
      const double times[] = {t.gpu, t.norms, t.product, t.selection, t.merge};
      std::copy_n(times, 5, seconds);
    }
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

void metal_search_free(void *plan) { delete static_cast<SearchHandle *>(plan); }

int metal_train_ivf(int n, int width, int lists, int steps, void *data,
                    void *centers, void *offsets, void *order) {
  metalsci::capi::clear_last_error();
  if (!data || !centers || !offsets || !order)
    return 2;
  try {
    train_ivf(n, width, lists, steps, *storage(data), *storage(centers),
              *storage(offsets), *storage(order));
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_ivf(int rows, int count, int width, int lists, int probes, int k,
              void *queries, void *database, void *offsets, void *order,
              void *selected, void *values, void *ids) {
  metalsci::capi::clear_last_error();
  if (!queries || !database || !offsets || !order || !selected || !values ||
      !ids)
    return 2;
  try {
    ivf({1, rows, count, width, k}, lists, probes, *storage(queries),
        *storage(database), *storage(offsets), *storage(order),
        *storage(selected), *storage(values), *storage(ids));
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_spatial(int metric, int rows, int count, int width, int k,
                  void *queries, void *database, void *values, void *indices) {
  metalsci::capi::clear_last_error();
  return metal_l2_search(metric, rows, count, width, k, queries, database,
                         nullptr, values, indices);
}

int metal_l2_search(int metric, int rows, int count, int width, int k,
                    void *queries, void *database, void *norms, void *values,
                    void *indices) {
  metalsci::capi::clear_last_error();
  try {
    auto q = storage(queries), db = storage(database), out = storage(values),
         ids = storage(indices);
    if (!q || !out)
      return 2;
    spatial({metric, rows, count, width, k}, *q, db.get(), *out, ids.get(),
            storage(norms).get());
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_lu(int n, int panel, void *a, void *packed, void *perm,
             void *inverse) {
  metalsci::capi::clear_last_error();
  try {
    pivoted_lu(n, storage(a), storage(packed), storage(perm), storage(inverse),
               panel);
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_csr_ilu0(void *matrix, void *out) {
  metalsci::capi::clear_last_error();
  if (!matrix || !out)
    return 2;
  try {
    static_cast<CSR *>(matrix)->ilu0(*storage(out));
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_factor_dense(int mode, int m, int n, float cutoff, void *a, void *rhs,
                       void *x, void *y, void *z) {
  metalsci::capi::clear_last_error();
  if (!a || !x || mode < 0 || mode > 6)
    return 2;
  try {
    factor_dense(static_cast<FactorKind>(mode), m, n, cutoff, storage(a),
                 rhs ? storage(rhs) : nullptr, storage(x),
                 y ? storage(y) : nullptr, z ? storage(z) : nullptr);
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_small_factors(int mode, int n, void *a, void *first, void *second) {
  metalsci::capi::clear_last_error();
  if (mode < 0 || mode > 1 || !a || !first || !second)
    return 2;
  try {
    small_factors(mode, n, storage(a), storage(first), storage(second));
    return 0;
  } catch (const std::domain_error &e) {
    return metalsci::capi::fail(3, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void *metal_fftn_create(int rank, const int64_t *dims, int count,
                        const int *axes, int inverse) {
  metalsci::capi::clear_last_error();
  if (!dims || !axes || rank < 1 || rank > 16 || count < 1 || count > rank)
    return nullptr;
  try {
    return new FFTPlan({dims, dims + rank}, {axes, axes + count}, inverse);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void metal_fftn_free(void *plan) { delete static_cast<FFTPlan *>(plan); }
int metal_fftn_run(void *plan, void *input, void *output) {
  metalsci::capi::clear_last_error();
  if (!plan || !input || !output)
    return 2;
  try {
    static_cast<FFTPlan *>(plan)->execute(*storage(input), *storage(output));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
void *metal_csr_create(int m, int n, int nz, const int32_t *ptr,
                       const int32_t *idx, const float *data) {
  metalsci::capi::clear_last_error();
  try {
    return new CSR(m, n, nz, ptr, idx, data);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}
void metal_csr_free(void *matrix) { delete static_cast<CSR *>(matrix); }
int metal_csr_matmul(void *matrix, void *x, void *out) {
  metalsci::capi::clear_last_error();
  return metal_csr_scheduled(matrix, x, out, 0);
}
int metal_csr_scheduled(void *matrix, void *x, void *out, int schedule) {
  metalsci::capi::clear_last_error();
  if (!matrix || !x || !out || schedule < 0 || schedule > 2)
    return 2;
  try {
    static_cast<CSR *>(matrix)->multiply(*storage(x), *storage(out),
                                         static_cast<CSR::Schedule>(schedule));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_csr_cg_metrics(void *matrix, void *rhs, void *x, int steps, float tol,
                         int jacobi, double *residual) {
  metalsci::capi::clear_last_error();
  if (!matrix || !rhs || !x || !residual)
    return -2;
  try {
    return static_cast<CSR *>(matrix)->cg_metrics(
        *storage(rhs), *storage(x), steps, tol, jacobi, *residual);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(-2, e.what());
  } catch (...) {
    return metalsci::capi::fail(-2, "unknown error");
  }
}
int metal_csr_cg(void *matrix, void *rhs, void *x, int steps, float tol,
                 int jacobi) {
  metalsci::capi::clear_last_error();
  if (!matrix || !rhs || !x)
    return -2;
  try {
    return static_cast<CSR *>(matrix)->cg(*storage(rhs), *storage(x), steps,
                                          tol, jacobi);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(-2, e.what());
  } catch (...) {
    return metalsci::capi::fail(-2, "unknown error");
  }
}

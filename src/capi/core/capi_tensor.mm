#include "../../graph/encoder.h"
#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/core/contracts.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/buckets.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/ops/nn.h"
#include "metalsci/ops/resident_solve.h"
#include "metalsci/runtime/dispatcher.h"
#include "plan_adapter.h"
#include <algorithm>
#include <stdexcept>

#include "metalsci/ops/refine.h"

using namespace metalsci;

using namespace metalsci::graph;

namespace {

// KernelLibrary protects its cache; each caller owns a dispatcher.
struct Module {
  KernelLibrary library{MetalContext::instance()};
  explicit Module(void (*init)(KernelLibrary &)) { init(library); }
};

KernelLibrary &module(bool nn) {
  if (!nn)
    return arithmetic();
  static Module transposes(register_nn_kernels);
  return transposes.library;
}

template <typename Encode> int submit(bool transpose, Encode encode) {
  try {
    Dispatcher disp(MetalContext::instance());
    auto &m = module(transpose);
    encode(m, disp);
    disp.wait();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

} // namespace

int metal_copy_into(metal_buffer_t a, metal_buffer_t out) {
  metalsci::capi::clear_last_error();
  if (a == out)
    return 2;
  return submit(false, [&](KernelLibrary &lib, Dispatcher &disp) {
    const auto n = buffer(storage(a)).num_elements();
    if (n <= 0 || n > UINT32_MAX || n != buffer(storage(out)).num_elements())
      throw std::invalid_argument("copy capacity");
    disp.dispatch_1d(lib.pipeline("ew_copy"),
                     {&buffer(storage(a)), &buffer(storage(out))}, n);
  });
}

int metal_pointwise_batch(const metal_step_t *steps, int count) {
  metalsci::capi::clear_last_error();
  if (!steps || count < 1 || count > 1024)
    return 2;
  try {
    std::vector<Node> nodes(count);
    for (int i = 0; i < count; ++i) {
      const auto &s = steps[i];
      if (s.op < 0 || s.op > ops::sqrt.code)
        return 2;
      nodes[i].step = {storage(s.a), storage(s.b), storage(s.out), s.op,
                       s.scalar};
    }
    Plan(std::move(nodes)).run();
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_graph(const metal_node_t *nodes, int count) {
  metalsci::capi::clear_last_error();
  if (!nodes || count < 1 || count > 1024)
    return 2;
  if (count == 1 && nodes->step.op == ops::histogram.code &&
      (nodes->flags & 4)) {
    try {
      auto s = decode(*nodes).step;
      grouped_sum(buffer(s.a), s.b ? &buffer(s.b) : nullptr, buffer(s.out));
      return 0;
    } catch (const std::exception &e) {
      return metalsci::capi::fail(1, e.what());
    } catch (...) {
      return metalsci::capi::fail(1, "unknown error");
    }
  }
  auto plan = metal_plan_create(nodes, count);
  if (!plan)
    return 2;
  int status = metal_plan_run(plan, nullptr, nullptr, 1);
  metal_plan_free(plan);
  return status;
}

int metal_graph_repeat(const metal_node_t *nodes, int count,
                       metal_buffer_t initial, metal_buffer_t state,
                       int64_t repetitions) {
  metalsci::capi::clear_last_error();
  auto plan = metal_plan_create(nodes, count);
  if (!plan || !initial || !state) {
    metal_plan_free(plan);
    return 2;
  }
  int status = metal_plan_run(plan, initial, state, repetitions);
  metal_plan_free(plan);
  return status;
}

int metal_spd_corrections(metal_buffer_t a, metal_buffer_t lower,
                          metal_buffer_t b, metal_buffer_t out, int steps,
                          int parallel) {
  metalsci::capi::clear_last_error();
  try {
    spd_corrections(storage(a), storage(lower), storage(b), storage(out), steps,
                    parallel != 0);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

static int residual(bool parallel, metal_buffer_t a, metal_buffer_t x,
                    metal_buffer_t b, metal_buffer_t out) {
  try {
    resident_residual(parallel, storage(a), storage(x), storage(b),
                      storage(out));
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}
int metal_resident_residual(metal_buffer_t a, metal_buffer_t x,
                            metal_buffer_t b, metal_buffer_t out) {
  metalsci::capi::clear_last_error();
  return residual(false, a, x, b, out);
}
int metal_parallel_residual(metal_buffer_t a, metal_buffer_t x,
                            metal_buffer_t b, metal_buffer_t out) {
  metalsci::capi::clear_last_error();
  return residual(true, a, x, b, out);
}

int metal_broadcast_into(int op, metal_buffer_t a, metal_buffer_t b,
                         metal_buffer_t out, int rank, const int64_t *left,
                         const int64_t *right) {
  metalsci::capi::clear_last_error();
  return submit(false, [&](KernelLibrary &lib, Dispatcher &disp) {
    broadcast(lib, disp, op, storage(a), storage(b), storage(out), rank, left,
              right);
  });
}

int metal_axis_into(metal_buffer_t a, metal_buffer_t out, int64_t width,
                    int64_t inner, int mean) {
  metalsci::capi::clear_last_error();
  return submit(false, [&](KernelLibrary &lib, Dispatcher &disp) {
    axis(lib, disp, storage(a), storage(out), width, inner, mean ? 1 : 0,
         false);
  });
}

int metal_elementwise_into(int op, metal_buffer_t a, metal_buffer_t b,
                           metal_buffer_t out, float scalar, int first) {
  metalsci::capi::clear_last_error();
  if (op < 0 || op > 9 || (op >= 6 && b))
    return 2;
  return submit(false, [&](KernelLibrary &lib, Dispatcher &disp) {
    encode_step(lib, disp, op, storage(a), storage(b), storage(out), scalar,
                first);
  });
}

int metal_fill_into(metal_buffer_t out, float value, int64_t cols) {
  metalsci::capi::clear_last_error();
  return submit(false, [&](KernelLibrary &lib, Dispatcher &disp) {
    fill_into(lib, disp, buffer(storage(out)), value, cols);
  });
}

int metal_transpose_into(metal_buffer_t a, metal_buffer_t out, int64_t cols) {
  metalsci::capi::clear_last_error();
  if (cols <= 0 || a == out)
    return 2;
  return submit(true, [&](KernelLibrary &lib, Dispatcher &disp) {
    const auto n = buffer(storage(a)).num_elements();
    if (n <= 0 || n > UINT32_MAX || n % cols ||
        n != buffer(storage(out)).num_elements())
      throw std::invalid_argument("invalid transpose shape");
    transpose2d_into(lib, disp, buffer(storage(a)), buffer(storage(out)),
                     n / cols, cols);
  });
}

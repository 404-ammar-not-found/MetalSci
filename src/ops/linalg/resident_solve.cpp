#include "metalsci/ops/resident_solve.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/ops/refine.h"
#include "metalsci/core/contracts.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/metal_context.h"
#include "../../graph/encoder.h"
#include <stdexcept>

namespace metalsci {
using namespace graph;
static void encode_residual(Dispatcher& disp, bool parallel, Storage a, Storage x,
                            Storage b, Storage out) {
  auto n = buffer(x).num_elements();
  if (n < 1 || n > 65535 || n*n != buffer(a).num_elements() || n != buffer(b).num_elements() ||
      n != buffer(out).num_elements()) throw std::invalid_argument("residual capacity");
  uint32_t width = n;
  if (parallel)
    disp.dispatch_threadgroups(refine_library().pipeline("parallel_residual"),
        {&buffer(a), &buffer(x), &buffer(b), &buffer(out)}, n, 1, 1, 256, 1, 1, &width, sizeof(width));
  else disp.dispatch_1d(refine_library().pipeline("resident_residual"),
      {&buffer(a), &buffer(x), &buffer(b), &buffer(out)}, n, &width, sizeof(width));
}

void resident_residual(bool parallel, Storage a, Storage x, Storage b, Storage out) {
  if (out == a || out == x || out == b) throw std::invalid_argument("residual alias");
  Dispatcher disp(MetalContext::instance());
  encode_residual(disp, parallel, a, x, b, out);
  disp.wait();
}

void spd_corrections(Storage a, Storage lower, Storage b,
                          Storage out, int steps, bool parallel) {
  if (steps < 0 || steps > 32 || out == a || out == lower || out == b) throw std::invalid_argument("SPD arguments");
  Dispatcher disp(MetalContext::instance());
  auto& lib = arithmetic();
  Storage work, delta, alternate;
  const auto n = buffer(b).num_elements();
  if (n < 1 || n > 65535 || buffer(a).num_elements() != n*n ||
      buffer(lower).num_elements() != n*n || buffer(out).num_elements() != n)
    throw std::invalid_argument("SPD capacity");
  auto allocate = [=] { return workspace().acquire(n); };
  work = allocate();
  delta = steps ? allocate() : nullptr;
  alternate = steps ? allocate() : nullptr;
  auto tri = [&](Storage rhs, Storage dest, bool transpose) {
    Node v{};
    v.step = {lower, rhs, dest, ops::linalg_solve_triangular.code, 0.f};
    v.left[0] = n;
    v.left[1] = 1;
    v.flags = (transpose ? 2 : 0) | (parallel ? 4 : 0);
    encode_node(lib, disp, v);
  };
  disp.begin_batch();
  Storage x = steps % 2 ? alternate : out;
  tri(b, work, false);
  tri(work, x, true);
  for (int i = 0; i < steps; ++i) {
    auto next = x == out ? alternate : out;
    encode_residual(disp, parallel, a, x, b, delta);
    tri(delta, work, false);
    tri(work, delta, true);
    encode_step(lib, disp, 0, x, delta, next, 0.f, false);
    x = next;
  }
  disp.wait();
}

}  // namespace metalsci

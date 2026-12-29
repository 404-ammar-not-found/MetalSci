#pragma once
#include "metalsci/graph/plan.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/runtime/dispatcher.h"

namespace metalsci::graph {
MetalBuffer &buffer(const Storage &handle);
void encode_step(KernelLibrary &lib, Dispatcher &disp, int op, const Storage &a,
                 const Storage &b, const Storage &out, float scalar,
                 bool first);
void broadcast(KernelLibrary &lib, Dispatcher &disp, int op, const Storage &a,
               const Storage &b, const Storage &out, int rank,
               const int64_t *left, const int64_t *right);
void axis(KernelLibrary &lib, Dispatcher &disp, const Storage &a,
          const Storage &out, int64_t width, int64_t inner, int flags,
          bool square);
void encode_node(KernelLibrary &lib, Dispatcher &disp, const Node &v);
} // namespace metalsci::graph

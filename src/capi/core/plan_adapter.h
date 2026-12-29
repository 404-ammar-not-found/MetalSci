#pragma once
#include "../buffer_handle.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/graph/plan.h"
#include <algorithm>

namespace metalsci {
inline BufferHandle storage(metal_buffer_t h) {
  return h ? *static_cast<BufferHandle *>(h) : nullptr;
}
inline graph::Node decode(const metal_node_t &v) {
  auto &s = v.step;
  graph::Node node{{storage(s.a), storage(s.b), storage(s.out), s.op, s.scalar},
                   v.rank,
                   v.flags};
  std::copy_n(v.left, 16, node.left);
  std::copy_n(v.right, 16, node.right);
  node.offset = v.offset;
  return node;
}
} // namespace metalsci

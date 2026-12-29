#pragma once
#include "metalsci/graph/plan.h"

namespace metalsci {
// Array descriptors share the storage/layout representation, not graph opcodes.
void layout_pair(const graph::Node &lhs, const graph::Node &rhs);
void array_ops(const std::vector<graph::Node> &nodes);
} // namespace metalsci

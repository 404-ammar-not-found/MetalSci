#include "metalsci/ops/arrays.h"
#include "metalsci/ops/fft.h"
#include "plan_adapter.h"

using namespace metalsci;

int metal_layout_pair(const metal_node_t *lhs, const metal_node_t *rhs) {
  if (!lhs || !rhs || lhs->step.op < 0 || lhs->step.op >= 6)
    return 2;
  try {
    layout_pair(decode(*lhs), decode(*rhs));
    return 0;
  } catch (...) {
    return 1;
  }
}

int metal_fft_into(metal_buffer_t input, metal_buffer_t output, int inverse) {
  try {
    auto a = storage(input), b = storage(output);
    if (!a || !b)
      return 2;
    fft_radix2(*a, *b, inverse != 0);
    return 0;
  } catch (...) {
    return 1;
  }
}

int metal_array_ops(const metal_node_t *nodes, int count) {
  if (!nodes || count < 1 || count > 1024)
    return 2;
  try {
    std::vector<graph::Node> commands;
    commands.reserve(count);
    for (int i = 0; i < count; ++i)
      commands.push_back(decode(nodes[i]));
    array_ops(commands);
    return 0;
  } catch (...) {
    return 1;
  }
}

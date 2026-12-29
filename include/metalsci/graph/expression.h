#pragma once
#include <cstdint>
#include <vector>

namespace metalsci {
class MetalBuffer;
class Dispatcher;
namespace graph {
// Shape-independent postfix program. 0..7 load a positional input, 8 loads
// constant bits, 9..12 are ordered +, -, *, /, and 13/14 save/load a DAG slot.
class Expression {
public:
  Expression(int arity, int count, const uint32_t *codes, const uint32_t *bits);
  void run(std::vector<MetalBuffer *> inputs, MetalBuffer &out, int rank = 0,
           const int64_t *shapes = nullptr, MetalBuffer *sum = nullptr,
           int64_t width = 0, int64_t inner = 0) const;

private:
  friend class Stages;
  void encode(Dispatcher &, std::vector<MetalBuffer *>, MetalBuffer &, int,
              const int64_t *, MetalBuffer *, int64_t, int64_t) const;
  struct Program {
    uint32_t count, code[32], bits[32], rank, dims[16], strides[8][16];
  } program_{};
  int arity_;
  bool divides_ = false;
};

// Negative operands refer to input -1-id, non-negative to an earlier stage.
class Stages {
public:
  struct Step {
    Expression expression;
    std::vector<int> operands;
  };
  Stages(int arity, std::vector<Step> steps);
  void run(const std::vector<MetalBuffer *> &inputs, MetalBuffer &out, int rank,
           const int64_t *layouts) const;

private:
  int arity_;
  std::vector<Step> steps_;
  std::vector<std::size_t> slots_;
  std::size_t scratch_ = 0;
};
} // namespace graph
} // namespace metalsci

#include "metalsci/graph/expression.h"
#include "kernels_expression.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_buffer.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/ops/elementwise.h"
#include "metalsci/runtime/dispatcher.h"
#include <stdexcept>

namespace metalsci::graph {
Expression::Expression(int arity, int count, const uint32_t *codes,
                       const uint32_t *bits)
    : arity_(arity) {
  if (arity < 1 || arity > 8 || count < 1 || count > 32 || !codes || !bits)
    throw std::invalid_argument("expression bounds");
  int depth = 0;
  bool saved[16] = {};
  program_.count = count;
  for (int i = 0; i < count; ++i) {
    const auto op = codes[i];
    if (op > 14 || (op < 8 && op >= uint32_t(arity)) ||
        (op >= 9 && op <= 12 && depth < 2) || (op >= 13 && bits[i] >= 16) ||
        (op == 13 && depth < 1) || (op == 14 && !saved[bits[i]]))
      throw std::invalid_argument("invalid expression instruction");
    if (op == 13)
      saved[bits[i]] = true;
    else
      depth += op <= 8 || op == 14 ? 1 : -1;
    if (depth > 16)
      throw std::invalid_argument("expression depth");
    divides_ |= op == 12;
    program_.code[i] = op;
    program_.bits[i] = bits[i];
  }
  if (depth != 1)
    throw std::invalid_argument("invalid expression result");
}

void Expression::run(std::vector<MetalBuffer *> inputs, MetalBuffer &out,
                     int rank, const int64_t *shapes, MetalBuffer *sum,
                     int64_t width, int64_t inner) const {
  Dispatcher d(MetalContext::instance());
  d.batch([&] {
    encode(d, std::move(inputs), out, rank, shapes, sum, width, inner);
  });
}

void Expression::encode(Dispatcher &d, std::vector<MetalBuffer *> inputs,
                        MetalBuffer &out, int rank, const int64_t *shapes,
                        MetalBuffer *sum, int64_t width, int64_t inner) const {
  auto n = out.num_elements();
  auto type = out.dtype();
  if (inputs.size() != size_t(arity_) || n < 1 || n > UINT32_MAX ||
      (type != DType::F32 && type != DType::F16 && type != DType::BF16 &&
       !((type == DType::I32 || type == DType::I64) && !divides_)))
    throw std::invalid_argument("expression type or extent");
  if (rank < 0 || rank > 16 || (rank && !shapes))
    throw std::invalid_argument("broadcast rank");
  Program p = program_;
  p.rank = rank;
  int64_t total = 1;
  for (int k = 0; k < rank; ++k) {
    int64_t extent = shapes[k];
    if (extent < 1 || extent > UINT32_MAX / total)
      throw std::invalid_argument("broadcast extent");
    p.dims[k] = extent;
    total *= extent;
  }
  if (rank && total != n)
    throw std::invalid_argument("broadcast output");
  if (sum && (type != DType::I32 || sum == &out || sum->dtype() != type ||
              width < 1 || inner < 1 || n % width || (n / width) % inner ||
              sum->num_elements() != n / width))
    throw std::invalid_argument("integer expression reduction");
  for (int j = 0; j < arity_; ++j) {
    auto x = inputs[j];
    int64_t size = rank ? 1 : n;
    for (int k = rank - 1; k >= 0; --k) {
      int64_t extent = shapes[(j + 1) * rank + k];
      if (extent != 1 && extent != p.dims[k])
        throw std::invalid_argument("incompatible extent");
      p.strides[j][k] = extent == 1 ? 0 : size;
      size *= extent;
    }
    if (!x || x == &out || x == sum || x->dtype() != type ||
        x->num_elements() != size)
      throw std::invalid_argument("expression operand");
  }
  static KernelLibrary lib(MetalContext::instance(), "expression",
                           kernels::expression_msl);
  KernelLibrary *selected = &lib;
  if (type == DType::BF16) {
    // Compile separately: devices lacking bfloat support can still run all
    // other types.
    static KernelLibrary bfloat_lib(
        MetalContext::instance(), "bfloat_expression",
        std::string("#define ENABLE_BFLOAT 1\n") + kernels::expression_msl);
    selected = &bfloat_lib;
  }
  inputs.resize(8, inputs.front());
  inputs.push_back(&out);
  const char *name = type == DType::F32    ? "expr_float"
                     : type == DType::F16  ? "expr_half"
                     : type == DType::BF16 ? "expr_bfloat"
                     : type == DType::I64  ? "expr_long"
                                           : "expr_integer";
  d.dispatch_1d(selected->pipeline(name), inputs, n, &p, sizeof(p));
  if (sum) {
    uint32_t dims[] = {uint32_t(width), uint32_t(inner)};
    d.dispatch_1d(arithmetic().pipeline("ew_intsum"), {&out, sum}, n / width,
                  dims, sizeof(dims));
  }
}

Stages::Stages(int arity, std::vector<Step> steps)
    : arity_(arity), steps_(std::move(steps)) {
  if (arity < 1 || steps_.empty() || steps_.size() > INT32_MAX)
    throw std::invalid_argument("stage count");
  std::vector<int> uses(steps_.size());
  for (size_t j = 0; j < steps_.size(); ++j) {
    const auto &step = steps_[j];
    if (step.operands.size() != size_t(step.expression.arity_))
      throw std::invalid_argument("stage arity");
    for (int id : step.operands) {
      if (id < -arity || id >= int(j))
        throw std::invalid_argument("stage dependency");
      if (id >= 0)
        ++uses[id];
    }
  }
  std::vector<size_t> free;
  for (size_t j = 0; j + 1 < steps_.size(); ++j) {
    if (!uses[j])
      throw std::invalid_argument("unused stage");
    if (free.empty())
      free.push_back(scratch_++);
    slots_.push_back(free.back());
    free.pop_back();
    for (int id : steps_[j].operands)
      if (id >= 0 && !--uses[id])
        free.push_back(slots_[id]);
  }
}

void Stages::run(const std::vector<MetalBuffer *> &inputs, MetalBuffer &out,
                 int rank, const int64_t *layouts) const {
  if (inputs.size() != size_t(arity_) || rank < 0 || rank > 16 ||
      (rank && !layouts))
    throw std::invalid_argument("stage inputs");
  for (auto *x : inputs)
    if (!x || x == &out || x->dtype() != out.dtype())
      throw std::invalid_argument("stage storage");
  std::vector<std::shared_ptr<MetalBuffer>> pool;
  pool.reserve(scratch_);
  for (size_t i = 0; i < scratch_; ++i)
    pool.push_back(workspace().acquire(out.num_elements(), out.dtype()));
  Dispatcher d(MetalContext::instance());
  d.batch([&] {
    for (size_t j = 0; j < steps_.size(); ++j) {
      std::vector<MetalBuffer *> args;
      std::vector<int64_t> dims;
      if (rank)
        dims.assign(layouts, layouts + rank);
      for (int id : steps_[j].operands) {
        args.push_back(id < 0 ? inputs[-1 - id] : pool[slots_[id]].get());
        if (rank) {
          auto shape = layouts + (id < 0 ? size_t(-id) * rank : 0);
          dims.insert(dims.end(), shape, shape + rank);
        }
      }
      auto &dst = j == slots_.size() ? out : *pool[slots_[j]];
      steps_[j].expression.encode(d, std::move(args), dst, rank, dims.data(),
                                  nullptr, 0, 0);
    }
  });
}
} // namespace metalsci::graph

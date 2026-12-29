#pragma once
#include "metalsci/core/tensor.h"

namespace metalsci {
// Blocking operations on full contiguous tensors. No implicit gathers or
// transfers.
Tensor add(const Tensor &a, const Tensor &b);
Tensor matmul(const Tensor &a, const Tensor &b);
Tensor bmm(const Tensor &a, const Tensor &b);
Tensor sum(const Tensor &a, int64_t axis);
Tensor stddev(const Tensor &a, int64_t axis, int64_t ddof = 0,
              bool parallel = false);
namespace linalg {
Tensor cholesky(const Tensor &a);
Tensor solve_spd(const Tensor &a, const Tensor &b, int steps = 2,
                 bool parallel = false);
} // namespace linalg
} // namespace metalsci

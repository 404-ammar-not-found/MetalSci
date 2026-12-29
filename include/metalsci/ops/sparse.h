#pragma once
#include "metalsci/metal/metal_buffer.h"
namespace metalsci {
// Immutable CSR structure. Duplicate entries contribute in stored order.
class CSR {
public:
  CSR(int rows, int cols, int nnz, const int32_t *ptr, const int32_t *index,
      const float *data);
  void ilu0(MetalBuffer &out) const;
  enum class Schedule { Stored, Length, Auto };
  void multiply(MetalBuffer &rhs, MetalBuffer &out, Schedule schedule) const;
  void multiply(MetalBuffer &rhs, MetalBuffer &out) const;
  int cg_metrics(MetalBuffer &rhs, MetalBuffer &out, int steps, float rtol,
                 bool jacobi, double &residual_norm) const;
  int cg(MetalBuffer &rhs, MetalBuffer &out, int steps, float rtol,
         bool jacobi) const;

private:
  int rows_, cols_;
  bool canonical_ = true;
  bool positive_ = true;
  bool skewed_ = false;
  std::shared_ptr<MetalBuffer> order_;
  std::shared_ptr<MetalBuffer> ptr_, index_, data_, diagonal_;
  void encode(class Dispatcher &, MetalBuffer &, MetalBuffer &, int width,
              Schedule schedule = Schedule::Stored) const;
};
} // namespace metalsci

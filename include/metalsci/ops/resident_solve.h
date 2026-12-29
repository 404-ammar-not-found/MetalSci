#pragma once
#include "metalsci/graph/plan.h"
namespace metalsci {
// Dense float32 square QR or symmetric (lower triangle) eigenpairs, 2..8.
void small_factors(bool symmetric, int n, const graph::Storage &a,
                   const graph::Storage &first, const graph::Storage &second);
void pivoted_lu(int n, const graph::Storage &input,
                const graph::Storage &packed, const graph::Storage &permutation,
                const graph::Storage &inverse = nullptr, int panel = 16);
enum class FactorKind {
  QR,
  SVD,
  LeastSquares,
  EigenPair,
  WideSVD,
  WideLeastSquares,
  Schur
};
void factor_dense(FactorKind kind, int m, int n, float cutoff,
                  const graph::Storage &a, const graph::Storage &rhs,
                  const graph::Storage &first, const graph::Storage &second,
                  const graph::Storage &third);
void resident_residual(bool parallel, const graph::Storage &a,
                       const graph::Storage &x, const graph::Storage &b,
                       const graph::Storage &out);
void spd_corrections(const graph::Storage &a, const graph::Storage &lower,
                     const graph::Storage &b, const graph::Storage &out,
                     int steps, bool parallel);
} // namespace metalsci

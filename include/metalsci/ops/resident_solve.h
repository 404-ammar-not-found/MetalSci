#pragma once
#include "metalsci/graph/plan.h"
namespace metalsci {
// Dense float32 square QR or symmetric (lower triangle) eigenpairs, 2..8.
void small_factors(bool symmetric, int n, graph::Storage a,
                   graph::Storage first, graph::Storage second);
void pivoted_lu(int n, graph::Storage input, graph::Storage packed,
                graph::Storage permutation, graph::Storage inverse = nullptr,
                int panel = 16);
enum class FactorKind {
  QR,
  SVD,
  LeastSquares,
  EigenPair,
  WideSVD,
  WideLeastSquares,
  Schur
};
void factor_dense(FactorKind kind, int m, int n, float cutoff, graph::Storage a,
                  graph::Storage rhs, graph::Storage first,
                  graph::Storage second, graph::Storage third);
void resident_residual(bool parallel, graph::Storage a, graph::Storage x,
                       graph::Storage b, graph::Storage out);
void spd_corrections(graph::Storage a, graph::Storage lower, graph::Storage b,
                     graph::Storage out, int steps, bool parallel);
} // namespace metalsci

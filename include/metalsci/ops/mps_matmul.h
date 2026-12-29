#pragma once
#include <cstdint>

namespace metalsci {

class MetalContext;
class MetalBuffer;
class Dispatcher;
void encode_product(Dispatcher &, MetalBuffer &, MetalBuffer &, MetalBuffer &,
                    int64_t m, int64_t k, int64_t n, bool ta, bool tb,
                    int64_t batch = 1);

// C[M,N] = A[M,K] @ B[K,N] via Apple's MetalPerformanceShaders
// (MPSMatrixMultiplication) — the same professionally-tuned GPU matmul
// PyTorch's MPS backend uses. Much faster than our hand-written matmul_blocked
// (which we keep as the from-scratch learning kernel). Operands are
// GPU-resident MetalBuffers; this encodes, commits, and waits for completion.
void mps_matmul_into(MetalContext &ctx, MetalBuffer &a, MetalBuffer &b,
                     MetalBuffer &out, int64_t M, int64_t K, int64_t N);

// Dense, equally batched [B,M,K] @ [B,K,N]. One command buffer and wait.
void mps_bmm_into(MetalContext &, MetalBuffer &, MetalBuffer &, MetalBuffer &,
                  int64_t batch, int64_t m, int64_t k, int64_t n);

} // namespace metalsci

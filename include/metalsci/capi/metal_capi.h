#pragma once
// Flat C ABI for callers such as Python (ctypes).

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// C = A[M,K] @ B[K,N], all row-major float32. Caller owns all buffers; C must
// hold M*N floats. Returns 0 on success, non-zero on failure.
int metal_matmul_f32(const float *A, const float *B, float *C, int64_t M,
                     int64_t K, int64_t N);

// Name of the Metal device (e.g. "Apple M4 Pro"). Valid until the next call.
const char *metal_device_name(void);
// Why the calling thread's most recent failed call failed, or "" if no
// message was recorded. Valid until that thread's next failing call.
const char *metal_last_error(void);
// Five uint64 counters: live storage bytes, peak, buffer count, workspace idle
// bytes, hits.
int metal_memory_stats(uint64_t *counters, int reset_peak);
int metal_workspace_clear(void);

// --- GPU-resident buffers
// ----------------------------------------------------- Keep operands on the
// GPU across calls to avoid per-call host<->device copies (Apple Silicon is
// unified memory, so copies are memcpy, but they and buffer allocation still
// dominate small/medium matmuls). Handles are opaque.
typedef void *metal_buffer_t;
typedef void *metal_pool_t;
metal_pool_t metal_pool_create(uint64_t limit);
metal_buffer_t metal_pool_allocate(metal_pool_t pool, int64_t elements);
uint64_t metal_pool_stats(metal_pool_t pool, int hits);
void metal_pool_close(metal_pool_t pool);
// Synchronous callback may update sums and counts; nonzero aborts the epoch.
typedef int (*metal_shuffle_fn)(uint32_t *order);
int metal_ema_train(const float *data, float *centers, uint32_t *labels,
                    uint32_t *revivals, uint32_t n, uint32_t d, uint32_t k,
                    uint32_t batch, uint32_t epochs, double peak,
                    double threshold, uint32_t seed, metal_shuffle_fn shuffle);
int metal_ema_train_ex(const float *data, float *centers, uint32_t *labels,
                       uint32_t *revivals, uint32_t n, uint32_t d, uint32_t k,
                       uint32_t batch, uint32_t epochs, double peak,
                       double threshold, uint32_t seed,
                       metal_shuffle_fn shuffle, int parallel);
typedef int (*metal_revival_fn)(void);
int metal_emeans_epoch(const double *data, const int64_t *order, int64_t n,
                       int64_t d, int64_t k, int64_t batch, int64_t epoch,
                       int64_t epochs, double peak, double *centers,
                       double *sums, double *counts, int64_t *labels, int gpu,
                       double threshold, metal_revival_fn callback,
                       double scale, double *inertia);
int metal_fft_into(metal_buffer_t input, metal_buffer_t out, int inverse);

// Row-major float32. Metrics: squared L2, L2, cosine distance, inner product
// (0..3). k=0 returns all pairs. Null database selects directly from scores
// (4=min, 5=max).
int metal_l2_search(int metric, int rows, int count, int width, int k,
                    metal_buffer_t queries, metal_buffer_t database,
                    metal_buffer_t norms, metal_buffer_t values,
                    metal_buffer_t indices);
int metal_spatial(int metric, int rows, int count, int width, int k,
                  metal_buffer_t queries, metal_buffer_t database,
                  metal_buffer_t values, metal_buffer_t indices);

// Serialized replay. Retains the database and optional squared norms until
// free.
typedef void *metal_search_t;
int metal_search_create(int metric, int rows, int count, int width, int k,
                        metal_buffer_t database, metal_buffer_t norms,
                        metal_search_t *plan);
// Optional five doubles in seconds: total GPU, norms, product, selection,
// merge. Split profiling submits stages separately and changes scheduling.
int metal_search_run(metal_search_t plan, metal_buffer_t queries,
                     metal_buffer_t values, metal_buffer_t indices,
                     double *seconds, int split);
void metal_search_free(metal_search_t plan);

int metal_train_ivf(int n, int width, int lists, int steps, metal_buffer_t data,
                    metal_buffer_t centers, metal_buffer_t offsets,
                    metal_buffer_t order);
int metal_ivf(int rows, int count, int width, int lists, int probes, int k,
              metal_buffer_t queries, metal_buffer_t database,
              metal_buffer_t offsets, metal_buffer_t order,
              metal_buffer_t selected, metal_buffer_t values,
              metal_buffer_t ids);
int metal_density(int n, int width, float eps, int minimum, metal_buffer_t data,
                  metal_buffer_t roots, metal_buffer_t labels);
int metal_mst(int n, int width, int k, metal_buffer_t data,
              metal_buffer_t nearest, metal_buffer_t edges,
              metal_buffer_t weights);
int metal_layout_umap(int n, int edges, int epochs, int negatives, float a,
                      float b, float rate, uint32_t seed, const int *offsets,
                      const int *ids, const float *weights, float *xy);
int metal_draw(metal_buffer_t out, uint32_t seed, uint32_t stream, int normal);
int metal_ridge_fit(int batch, int rows, int features, int outputs, int bias,
                    float alpha, metal_buffer_t x, metal_buffer_t y,
                    metal_buffer_t weights);
int metal_ridge_cg(int width, int outputs, int steps, metal_buffer_t gram,
                   metal_buffer_t rhs, metal_buffer_t penalty,
                   metal_buffer_t result);
int metal_resample(int count, int width, metal_buffer_t log_weights,
                   metal_buffer_t proposed, metal_buffer_t particles,
                   metal_buffer_t means, metal_buffer_t covariance,
                   uint32_t seed, uint32_t stream);

// A[T,S,n,n], K[T,S,n,m], observations[T,B,m], x0[B,n], states[T,B,n]. S=1 or
// B.
int metal_kalman(int steps, int batch, int n, int m, int schedules,
                 const float *a, const float *gain, const float *observations,
                 const float *x0, float *states);

int metal_spd_corrections(metal_buffer_t a, metal_buffer_t lower,
                          metal_buffer_t b, metal_buffer_t out, int steps,
                          int parallel);

metal_buffer_t metal_buffer_alloc(int64_t nelem_f32);
void metal_buffer_upload(metal_buffer_t h, const float *src, int64_t nelem_f32);
void metal_buffer_download(metal_buffer_t h, float *dst, int64_t nelem_f32);
void metal_buffer_free(metal_buffer_t h);

// One serial command buffer, explicit destinations; op IDs as below.
typedef struct {
  metal_buffer_t a, b, out;
  int op;
  float scalar;
} metal_step_t;
int metal_pointwise_batch(const metal_step_t *steps, int count);
// Graph: 0..9 arithmetic (rank>0 broadcasts), 10 MPS, 11 axis,
// 12 square-axis, 13 strided gather, 14 triangular, 15 norm, 16 interpolation.
// 17 variance, 18 trapezoid, 19/20 argmin/argmax (left: width, inner, ddof),
// 21 grid packing, 22 packed interpolation, 23 grouped sum (null b: counts).
// 10: flags & 4 selects left[3] batches. 17: flags & 1 sqrt, & 2 SIMD.
// 25 pack/unpack or i32 to f32, 26 modular i32 axis sum, 27 causal FIR,
// 28 binary map with scalar tail and optional reduction, 29 i32 gather.
// 30 biquad (left[0] row width), 31 Simpson (left[0:2] width/inner, scalar dx).
// 24 scalar chain: flags = count (2..16), left = opcodes 0..3, right = f32
// bits.
typedef struct {
  metal_step_t step;
  int rank, flags;
  int64_t left[16], right[16], offset;
} metal_node_t;

// Immutable views retain the underlying allocation. Negative dimension -1
// infers size.
void *metal_tensor_create(metal_buffer_t storage, int rank, int64_t *sizes,
                          int64_t *strides, int64_t *offset, int strided);
void metal_tensor_free(void *view);
int metal_broadcast_shape(int na, const int64_t *a, int nb, const int64_t *b,
                          int64_t *out);
int metal_tensor_binary(int op, void *lhs, void *rhs, metal_buffer_t out);
// Each scratch row is [elements, left producer, right producer]; -1 denotes
// external.
int metal_assign_slots(int n, const int64_t *rows, int *slots);
void *metal_plan_create(const metal_node_t *nodes, int count);
int metal_plan_run(void *plan, metal_buffer_t initial, metal_buffer_t state,
                   int64_t steps);
void metal_plan_free(void *plan);
// Two positional input IDs per node; -1 denotes internal or absent operands.
void *metal_plan_parameters(const metal_node_t *nodes, int n, int expression,
                            const int *slots);
void *metal_plan_apply(void *plan, metal_buffer_t *inputs, int n);
void *metal_plan_build(const metal_node_t *nodes, int n, int expression);
int metal_plan_size(void *plan);
void *metal_plan_bind(void *plan, void **from, void **to, int n);
void *metal_plan_submit(void *plan, void *after);
int metal_event_wait(void *event);
void metal_event_free(void *event);
void *metal_fftn_create(int rank, const int64_t *shape, int count,
                        const int *axes, int inverse);
int metal_fftn_run(void *plan, metal_buffer_t input, metal_buffer_t output);
void metal_fftn_free(void *plan);
void *metal_csr_create(int rows, int cols, int nnz, const int32_t *ptr,
                       const int32_t *idx, const float *data);
void metal_csr_free(void *matrix);
int metal_csr_scheduled(void *matrix, metal_buffer_t x, metal_buffer_t out,
                        int schedule);
int metal_bmm_f32(metal_buffer_t a, metal_buffer_t b, metal_buffer_t out,
                  int64_t batch, int64_t m, int64_t k, int64_t n);
// Dense postfix expression, independent of shape and storage identity.
void *metal_dynamic_plan(int rank, int product, int axis, int mean);
int metal_dynamic_run(void *plan, metal_buffer_t a, metal_buffer_t b,
                      metal_buffer_t out, const int64_t *dims, int64_t k);
void metal_dynamic_free(void *plan);
void *metal_expression_new(int arity, int count, const uint32_t *codes,
                           const uint32_t *bits);
int metal_expression_run(void *plan, int n, const metal_buffer_t *inputs,
                         metal_buffer_t out);
// shapes = output followed by n padded input shapes, all of rank dimensions.
int metal_expression_broadcast(void *plan, int n, const metal_buffer_t *inputs,
                               metal_buffer_t out, int rank,
                               const int64_t *shapes);
int metal_expression_sum(void *plan, int n, const metal_buffer_t *inputs,
                         metal_buffer_t out, int rank, const int64_t *shapes,
                         metal_buffer_t sum, int64_t width, int64_t inner);
void metal_expression_free(void *plan);
// count x 8 signed operand IDs, padded with INT32_MIN. Negative IDs are
// -1-input.
void *metal_stages_new(int arity, int count, void *const *programs,
                       const int *operands);
int metal_stages_run(void *plan, int n, const metal_buffer_t *inputs,
                     metal_buffer_t out, int rank, const int64_t *layouts);
void metal_stages_free(void *plan);
// Owned result. count = -1 for empty/out-of-range selection, 0 for execution
// error.
int metal_index_range(metal_buffer_t out);
int metal_assign_indices(metal_buffer_t x, metal_buffer_t ids,
                         metal_buffer_t values);
int metal_normalise_indices(metal_buffer_t ids, metal_buffer_t out,
                            int64_t width);
metal_buffer_t metal_select_rows(metal_buffer_t x, metal_buffer_t indices,
                                 int64_t width, int64_t inner, int64_t *count);
// Packed 16-bit storage: kind 0 = IEEE half, 1 = bfloat16.
metal_buffer_t metal_packed_alloc(int64_t n, int kind);
metal_buffer_t metal_mask_alloc(int64_t n);
int metal_mask_download(metal_buffer_t mask, uint8_t *out, int64_t n);
// compare: 0 <, 1 <=, 2 >, 3 >=, 4 ==, 5 !=. Null b selects scalar.
int metal_compare_f32(int op, metal_buffer_t a, metal_buffer_t b, float scalar,
                      metal_buffer_t out);
int metal_where_f32(metal_buffer_t mask, metal_buffer_t a, metal_buffer_t b,
                    float yes, float no, metal_buffer_t out);
int metal_i32_broadcast(int op, metal_buffer_t a, int na, const int64_t *da,
                        metal_buffer_t b, int nb, const int64_t *db,
                        metal_buffer_t out);
metal_buffer_t metal_i64_alloc(int64_t n);
int metal_i64_transfer(metal_buffer_t h, int64_t *data, int64_t n, int upload);
metal_buffer_t metal_i32_alloc(int64_t n);
int metal_i32_transfer(metal_buffer_t buffer, int32_t *data, int64_t n,
                       int upload);
int metal_i32_apply(int op, metal_buffer_t a, metal_buffer_t b,
                    metal_buffer_t out, int32_t scalar, int first);
int metal_csr_matmul(void *matrix, metal_buffer_t x, metal_buffer_t out);
int metal_csr_cg_metrics(void *matrix, metal_buffer_t rhs, metal_buffer_t x,
                         int steps, float rtol, int jacobi, double *residual);
int metal_csr_cg(void *matrix, metal_buffer_t rhs, metal_buffer_t x, int steps,
                 float rtol, int jacobi);
uint64_t metal_workspace_stat(int hits);
// mode 0 QR, 1 symmetric lower-triangle eigenpairs. Status 3 = numerical
// failure. Dense mode 0 reduced QR, 1 thin SVD, 2 least squares, 3 general real
// 2x2 eigenpairs.
int metal_lu(int n, int panel, metal_buffer_t input, metal_buffer_t packed,
             metal_buffer_t perm, metal_buffer_t inverse);
int metal_csr_ilu0(void *matrix, metal_buffer_t out);
int metal_factor_dense(int mode, int m, int n, float cutoff, metal_buffer_t a,
                       metal_buffer_t rhs, metal_buffer_t first,
                       metal_buffer_t second, metal_buffer_t third);
int metal_small_factors(int mode, int n, metal_buffer_t a, metal_buffer_t first,
                        metal_buffer_t second);
int metal_resident_residual(metal_buffer_t a, metal_buffer_t x,
                            metal_buffer_t b, metal_buffer_t out);
// Array descriptors use node.left for dimensions and node.right for
// strides/parameters. Layout pair: left/right carry output dimensions and
// signed element strides. The second descriptor supplies only the RHS offset
// and strides.
int metal_layout_pair(const metal_node_t *lhs, const metal_node_t *rhs);
// Array opcode 17: nearest-centroid assignment. left[0] = feature width;
// a = samples, b = centers, out = one exact float32 label per sample (k <=
// 2^24).
int metal_array_ops(const metal_node_t *nodes, int count);
int metal_parallel_residual(metal_buffer_t a, metal_buffer_t x,
                            metal_buffer_t b, metal_buffer_t out);
// Repeat a fixed-shape recurrence. State is private writable scratch.
int metal_graph_repeat(const metal_node_t *nodes, int count,
                       metal_buffer_t initial, metal_buffer_t state,
                       int64_t repetitions);
int metal_graph(const metal_node_t *nodes, int count);
int metal_copy_into(metal_buffer_t a, metal_buffer_t out);
// Shapes are left-padded with ones, rank 1..16.
int metal_broadcast_into(int op, metal_buffer_t a, metal_buffer_t b,
                         metal_buffer_t out, int rank, const int64_t *left,
                         const int64_t *right);
int metal_axis_into(metal_buffer_t a, metal_buffer_t out, int64_t width,
                    int64_t inner, int mean);

// Blocking f32 tensor operations over whole buffers. No output aliasing.
// Binary op 0..5: add/sub/mul/div/max/min. Null b selects scalar mode.
// Unary op 6..9: neg/abs/exp/sqrt (b must be null).
int metal_elementwise_into(int op, metal_buffer_t a, metal_buffer_t b,
                           metal_buffer_t out, float scalar, int scalar_first);
// cols=0 for full; positive cols for a rectangular diagonal with zero
// elsewhere.
int metal_fill_into(metal_buffer_t out, float value, int64_t cols);
int metal_transpose_into(metal_buffer_t a, metal_buffer_t out, int64_t cols);

// C = A @ B on resident buffers (A:[M,K], B:[K,N], C:[M,N]); waits for
// completion. No host copies. Returns 0 on success.
int metal_matmul_resident(metal_buffer_t A, metal_buffer_t B, metal_buffer_t C,
                          int64_t M, int64_t K, int64_t N);

// C = A @ B via MetalPerformanceShaders (Apple's tuned GPU matmul, what PyTorch
// MPS uses). Host operands (alloc + copy in/out). Returns 0 on success.
int metal_mps_matmul_f32(const float *A, const float *B, float *C, int64_t M,
                         int64_t K, int64_t N);

// MPS matmul on GPU-resident buffers (no host copies). Returns 0 on success.
int metal_mps_matmul_resident(metal_buffer_t A, metal_buffer_t B,
                              metal_buffer_t C, int64_t M, int64_t K,
                              int64_t N);

// --- CPU path + auto router
// --------------------------------------------------- C = A @ B on the CPU
// (Accelerate/BLAS). Host buffers, row-major f32.
void metal_cpu_matmul_f32(const float *A, const float *B, float *C, int64_t M,
                          int64_t K, int64_t N);

// C = A @ B, routed to whichever backend is faster for this shape (host
// operands: CPU vs end-to-end GPU incl. copies). If used_gpu != NULL, it is set
// to 1 when the GPU path ran, else 0. Returns 0 on success.
int metal_matmul_auto_f32(const float *A, const float *B, float *C, int64_t M,
                          int64_t K, int64_t N, int *used_gpu);

// --- Compensated reductions
// ---------------------------------------------------- Sum x[0..n) in f32.
// `compensated`: 1 = Neumaier compensated summation (accurate to ~1 ulp of the
// exact sum almost regardless of n), 0 = plain tree sum with identical memory
// traffic and launch shape (the benchmark baseline). Apple GPUs have no f64, so
// compensation is the only route to a trustworthy large f32 sum here. Writes
// the result to *out. Returns 0 on success.
int metal_reduce_sum_f32(const float *x, int64_t n, int compensated,
                         float *out);

// Same, on an already-resident buffer: no host copy, so timings measure the
// reduction rather than the transfer.
int metal_reduce_sum_resident(metal_buffer_t x, int64_t n, int compensated,
                              float *out);

// --- Blocked Cholesky
// ---------------------------------------------------------- A = L*L^T in place
// on a resident [N,N] row-major f32 buffer. Lower triangle receives L; the
// strict upper triangle is zeroed. Returns LAPACK `info`: 0 on success, else
// the 1-based column at which the matrix stopped being positive definite (this
// also catches NaN input). The whole factorisation is one command buffer.
// Apple's own MPSMatrixDecompositionCholesky is NOT used - measured 14x slower
// than LAPACK on an M4 Pro.
int metal_cholesky_resident(metal_buffer_t A, int64_t n);

// Host-operand convenience wrapper: copies A in, factors, copies L back out.
int metal_cholesky_f32(float *A, int64_t n);

// --- Batched tiny-system solve
// ------------------------------------------------- Solve `batch` independent
// A[b] x[b] = rhs[b] with LU + partial pivoting, one GPU thread per system.
// A[batch,n,n], rhs[batch,n], x[batch,n], pivmin[batch], all f32 row-major. n
// must be in [2,8]: above that Apple's batched MPSMatrixDecompositionLU is
// faster (2.4x at n=12, 54x at n=32) so hand-writing it would be a
// pessimisation. pivmin[b] is min|U_kk|/max|U_kk|, or exactly 0 if system b is
// singular or its input held NaN/Inf -- a singularity flag, NOT a condition
// estimate. Returns 0 on success. spd=1 selects Cholesky instead of LU:
// symmetric positive definite A only, reads only the lower triangle, strictly
// less work (n^3/6 vs n^3/3, no pivoting).
int metal_batched_solve_f32(const float *A, const float *rhs, float *x,
                            float *pivmin, int64_t batch, int64_t n, int spd);

// Same, on already-resident buffers. These kernels do well under one FLOP per
// byte moved, so the host copies cost about as much as the solve: use this
// whenever the data is already on the GPU or is reused across calls. pivmin may
// be NULL.
int metal_batched_solve_resident(metal_buffer_t A, metal_buffer_t rhs,
                                 metal_buffer_t x, metal_buffer_t pivmin,
                                 int64_t batch, int64_t n, int spd);

// Single-threaded CPU reference, same algorithm. The honest benchmark baseline:
// a plain scalar loop is 3-26x faster than looping numpy.linalg.solve at these
// sizes.
int metal_batched_solve_cpu_ex(const float *A, const float *rhs, float *x,
                               float *pivmin, int64_t batch, int64_t n,
                               int spd);
void metal_batched_solve_cpu_f32(const float *A, const float *rhs, float *x,
                                 int64_t batch, int64_t n);

// --- Double-single (df64) extended precision
// ----------------------------------- ~48 bits of significand on a GPU with no
// f64 at all. A PRECISION feature, not a performance one: slower than the same
// work in f64 on the CPU at every size, because unified memory gives the GPU no
// bandwidth advantage to pay for the emulation. Buffers hold interleaved (hi,
// lo) f32 pairs, i.e. 2*n floats. op: 0=add 1=mul 2=div.
int metal_df64_binop(const float *a, const float *b, float *out, int64_t n,
                     int op);

// Same, on already-resident buffers holding interleaved (hi, lo) pairs. df64
// moves 2x the bytes of f32 for the same element count, so the host copies
// dominate the host-operand path; use this whenever the data is already on the
// GPU.
int metal_df64_binop_resident(metal_buffer_t a, metal_buffer_t b,
                              metal_buffer_t out, int64_t n, int op);

// out[i] = c[0]*x[i-1] + c[1]*x[i] + c[2]*x[i+1], zero boundaries. `coef` holds
// 3 df64 values (6 floats). use_df64=0 runs the plain-f32 kernel, in which case
// x/out hold n floats rather than 2*n.
int metal_df64_stencil3(const float *x, float *out, const float *coef,
                        int64_t n, int use_df64);

// --- Resident MLP (in_dim -> hidden -> out_dim, ReLU, softmax cross-entropy)
// ---- All weights, gradients, activations, and the current minibatch stay
// GPU-resident across calls; the whole SGD step runs on-device in one command
// buffer. This is where the GPU beats the CPU (no per-op host copies). Handle
// is opaque.
typedef void *metal_mlp_t;

// max_batch sizes the resident activation/scratch buffers once, up front.
// chunk_steps sizes the input/label buffers to hold that many consecutive
// minibatches, so metal_mlp_train_steps can encode that many SGD steps into one
// command buffer (pass 1 for the plain per-step behaviour).
// Parameters are UNINITIALIZED — call metal_mlp_set_params. Returns NULL on
// failure.
metal_mlp_t metal_mlp_create(int64_t in_dim, int64_t hidden, int64_t out_dim,
                             int64_t max_batch, int64_t chunk_steps);
void metal_mlp_destroy(metal_mlp_t mlp);

// Host <-> resident params. Row-major f32. W1[in_dim*hidden] b1[hidden]
// W2[hidden*out_dim] b2[out_dim].
void metal_mlp_set_params(metal_mlp_t mlp, const float *W1, const float *b1,
                          const float *W2, const float *b2);
void metal_mlp_get_params(metal_mlp_t mlp, float *W1, float *b1, float *W2,
                          float *b2);

// Copy a minibatch into the reused resident buffers. X[batch*in_dim] f32,
// labels[batch] int32 (labels may be NULL for eval). batch <= max_batch.
int metal_mlp_upload_batch_checked(metal_mlp_t, const float *, const int32_t *,
                                   int64_t);
int metal_mlp_upload_chunk_checked(metal_mlp_t, const float *, const int32_t *,
                                   int64_t, int64_t);
void metal_mlp_upload_batch(metal_mlp_t mlp, const float *X,
                            const int32_t *labels, int64_t batch);

// Forward on the uploaded batch; writes logits[batch*out_dim] to host (argmax
// done caller-side). Returns 0 on success.
int metal_mlp_forward(metal_mlp_t mlp, int64_t batch, float *logits_out);

// One SGD step on the uploaded (X, labels): forward, softmax-xent, backward,
// and theta -= lr*grad, all resident. Writes the mean cross-entropy loss
// (pre-update) to *out_loss. Returns 0 on success.
int metal_mlp_train_step(metal_mlp_t mlp, int64_t batch, float lr,
                         float *out_loss);

// Copy n_steps consecutive minibatches (laid end to end) into the resident
// input buffers. X[n_steps*batch*in_dim] f32, labels[n_steps*batch] i32.
void metal_mlp_upload_chunk(metal_mlp_t mlp, const float *X,
                            const int32_t *labels, int64_t n_steps,
                            int64_t batch);

// n_steps SGD steps over the uploaded chunk, encoded into ONE command buffer
// with a single host sync. This is what makes the GPU beat the CPU at moderate
// batch sizes: the ~140us driver round trip is paid once per chunk, not once
// per step. Read the mean loss with metal_mlp_last_loss. Returns 0 on success.
int metal_mlp_train_steps(metal_mlp_t mlp, int64_t n_steps, int64_t batch,
                          float lr);

// Mean cross-entropy over the most recent train_step/train_steps call (no
// sync).
float metal_mlp_last_loss(metal_mlp_t mlp);

#ifdef __cplusplus
} // extern "C"
#endif

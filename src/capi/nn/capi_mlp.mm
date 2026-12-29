#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/ops/mlp.h"

using namespace metalsci;

// --- Resident MLP
// -------------------------------------------------------------

metal_mlp_t metal_mlp_create(int64_t in_dim, int64_t hidden, int64_t out_dim,
                             int64_t max_batch, int64_t chunk_steps) {
  metalsci::capi::clear_last_error();
  try {
    return new metalsci::MLP(in_dim, hidden, out_dim, max_batch, chunk_steps);
  } catch (const std::exception &e) {
    return metalsci::capi::fail(nullptr, e.what());
  } catch (...) {
    return metalsci::capi::fail(nullptr, "unknown error");
  }
}

void metal_mlp_destroy(metal_mlp_t m) {
  delete static_cast<metalsci::MLP *>(m);
}

void metal_mlp_set_params(metal_mlp_t m, const float *W1, const float *b1,
                          const float *W2, const float *b2) {
  metalsci::capi::clear_last_error();
  if (!m)
    return;
  try {
    static_cast<MLP *>(m)->set_params(W1, b1, W2, b2);
  } catch (
      const std::exception &e) { // legacy void ABI; no exception may cross it
    metalsci::capi::record(e.what());
  } catch (...) {
    metalsci::capi::record("unknown error");
  }
}

void metal_mlp_get_params(metal_mlp_t m, float *W1, float *b1, float *W2,
                          float *b2) {
  metalsci::capi::clear_last_error();
  if (!m)
    return;
  try {
    static_cast<MLP *>(m)->get_params(W1, b1, W2, b2);
  } catch (
      const std::exception &e) { // legacy void ABI; no exception may cross it
    metalsci::capi::record(e.what());
  } catch (...) {
    metalsci::capi::record("unknown error");
  }
}

void metal_mlp_upload_batch(metal_mlp_t m, const float *X,
                            const int32_t *labels, int64_t batch) {
  metalsci::capi::clear_last_error();
  if (!m)
    return;
  (void)metal_mlp_upload_batch_checked(m, X, labels, batch);
}

int metal_mlp_upload_batch_checked(metal_mlp_t m, const float *X,
                                   const int32_t *labels, int64_t batch) {
  metalsci::capi::clear_last_error();
  if (!m || !X)
    return 2;
  try {
    static_cast<MLP *>(m)->upload_batch(X, labels, batch);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

void metal_mlp_upload_chunk(metal_mlp_t m, const float *X,
                            const int32_t *labels, int64_t n_steps,
                            int64_t batch) {
  metalsci::capi::clear_last_error();
  if (!m)
    return;
  (void)metal_mlp_upload_chunk_checked(m, X, labels, n_steps, batch);
}

int metal_mlp_upload_chunk_checked(metal_mlp_t m, const float *X,
                                   const int32_t *labels, int64_t n_steps,
                                   int64_t batch) {
  metalsci::capi::clear_last_error();
  if (!m || !X)
    return 2;
  try {
    static_cast<MLP *>(m)->upload_chunk(X, labels, n_steps, batch);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_mlp_train_steps(metal_mlp_t m, int64_t n_steps, int64_t batch,
                          float lr) {
  metalsci::capi::clear_last_error();
  if (!m)
    return 2;
  try {
    static_cast<metalsci::MLP *>(m)->train_steps(n_steps, batch, lr);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

float metal_mlp_last_loss(metal_mlp_t m) {
  metalsci::capi::clear_last_error();
  return m ? static_cast<metalsci::MLP *>(m)->last_loss() : 0.0f;
}

int metal_mlp_forward(metal_mlp_t m, int64_t batch, float *logits_out) {
  metalsci::capi::clear_last_error();
  if (!m)
    return 2;
  try {
    static_cast<metalsci::MLP *>(m)->forward(batch, logits_out);
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

int metal_mlp_train_step(metal_mlp_t m, int64_t batch, float lr,
                         float *out_loss) {
  metalsci::capi::clear_last_error();
  if (!m)
    return 2;
  try {
    float l = static_cast<metalsci::MLP *>(m)->train_step(batch, lr);
    if (out_loss)
      *out_loss = l;
    return 0;
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

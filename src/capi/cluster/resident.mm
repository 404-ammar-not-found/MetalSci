#include "../last_error.h"
#include "metalsci/capi/metal_capi.h"
#include "metalsci/ops/emeans.h"
#include <stdexcept>

int metal_ema_train(const float *data, float *centers, uint32_t *labels,
                    uint32_t *revivals, uint32_t n, uint32_t d, uint32_t k,
                    uint32_t batch, uint32_t epochs, double peak,
                    double threshold, uint32_t seed, metal_shuffle_fn shuffle) {
  metalsci::capi::clear_last_error();
  return metal_ema_train_ex(data, centers, labels, revivals, n, d, k, batch,
                            epochs, peak, threshold, seed, shuffle, 0);
}
int metal_ema_train_ex(const float *data, float *centers, uint32_t *labels,
                       uint32_t *revivals, uint32_t n, uint32_t d, uint32_t k,
                       uint32_t batch, uint32_t epochs, double peak,
                       double threshold, uint32_t seed,
                       metal_shuffle_fn shuffle, int parallel) {
  metalsci::capi::clear_last_error();
  if (parallel != 0 && parallel != 1)
    return 2;
  try {
    metalsci::resident_emeans(data, centers, labels, revivals, n, d, k, batch,
                              epochs, peak, threshold, seed, shuffle, parallel);
    return 0;
  } catch (const std::invalid_argument &e) {
    return metalsci::capi::fail(2, e.what());
  } catch (const std::exception &e) {
    return metalsci::capi::fail(1, e.what());
  } catch (...) {
    return metalsci::capi::fail(1, "unknown error");
  }
}

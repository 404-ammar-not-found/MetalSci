#include "metalsci/ops/emeans.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace metalsci {
namespace {
void nearest(const double *x, const double *centers, int64_t rows, int64_t k,
             int64_t d, int64_t *group) {
  for (int64_t i = 0; i < rows; ++i) {
    double best = std::numeric_limits<double>::infinity();
    group[i] = 0;
    for (int64_t j = 0; j < k; ++j) {
      double distance = 0;
      for (int64_t f = 0; f < d; ++f) {
        const double diff = x[i * d + f] - centers[j * d + f];
        distance += diff * diff;
      }
      if (distance < best) {
        best = distance;
        group[i] = j;
      }
    }
  }
}
} // namespace

void emeans_epoch(const double *data, const int64_t *order, int64_t n,
                  int64_t d, int64_t k, int64_t batch, int64_t epoch,
                  int64_t epochs, double peak, double *centers, double *sums,
                  double *counts, int64_t *labels, const Assignment &assign,
                  const Revival &revive) {
  if (!data || !order || !centers || !sums || !counts || !labels || n < 1 ||
      d < 1 || k < 1 || k > n || batch < 1 || batch > n || epoch < 0 ||
      epoch >= epochs || !(peak > 0 && peak <= 1) || n > INT64_MAX / 8 / d)
    throw std::invalid_argument("invalid e-means dimensions or schedule");
  const int64_t batches = 1 + (n - 1) / batch;
  if (epochs > INT64_MAX / batches)
    throw std::overflow_error("too many batches");
  const int64_t steps = epochs * batches;
  int64_t t = epoch * batches;
  std::vector<double> points(batch * d);
  std::vector<int64_t> group(batch), histogram(k);
  for (int64_t start = 0; start < n; start += batch) {
    const auto size = std::min(n - start, batch);
    for (int64_t i = 0; i < size; ++i) {
      const auto row = order[start + i];
      if (row < 0 || row >= n)
        throw std::invalid_argument("invalid shuffle index");
      std::copy_n(data + row * d, d, points.data() + i * d);
    }
    if (assign)
      assign(points.data(), centers, size, group.data());
    else
      nearest(points.data(), centers, size, k, d, group.data());
    const double alpha =
        peak * (.1 + .45 * (1 + std::cos(std::acos(-1.) * t / steps)));
    std::fill(histogram.begin(), histogram.end(), 0);
    for (int64_t f = 0; f < k * d; ++f)
      sums[f] *= 1 - alpha;
    for (int64_t i = 0; i < size; ++i) {
      const auto j = group[i];
      if (j < 0 || j >= k)
        throw std::invalid_argument("invalid assignment");
      labels[order[start + i]] = j;
      ++histogram[j];
      for (int64_t f = 0; f < d; ++f)
        sums[j * d + f] += alpha * points[i * d + f];
    }
    for (int64_t j = 0; j < k; ++j)
      counts[j] = (1 - alpha) * counts[j] + alpha * histogram[j];
    if (++t % 5 == 0 && revive)
      revive(sums, counts);
    for (int64_t j = 0; j < k; ++j)
      if (counts[j] > 0)
        for (int64_t f = 0; f < d; ++f)
          centers[j * d + f] = sums[j * d + f] / counts[j];
  }
}
double emeans_finalize(const double *data, int64_t n, int64_t d, int64_t k,
                       int64_t batch, double scale, double *centers,
                       double *sums, double *counts, int64_t *labels,
                       const Assignment &assign) {
  if (!data || !centers || !sums || !counts || !labels || k < 1 || k > n ||
      d < 1 || n > INT64_MAX / 8 / d || batch < 1 || batch > n || !(scale > 0))
    throw std::invalid_argument("invalid finalization");
  std::fill_n(sums, k * d, 0.);
  std::fill_n(counts, k, 0.);
  for (int64_t i = 0; i < n; ++i) {
    const auto j = labels[i];
    if (j < 0 || j >= k)
      throw std::invalid_argument("invalid label");
    ++counts[j];
    for (int64_t f = 0; f < d; ++f)
      sums[j * d + f] += data[i * d + f];
  }
  for (int64_t j = 0; j < k; ++j)
    if (counts[j])
      for (int64_t f = 0; f < d; ++f)
        centers[j * d + f] = sums[j * d + f] / counts[j];
  double inertia = 0;
  for (int64_t start = 0; start < n; start += batch) {
    const auto size = std::min(batch, n - start);
    if (assign)
      assign(data + start * d, centers, size, labels + start);
    else
      nearest(data + start * d, centers, size, k, d, labels + start);
    double subtotal = 0;
    for (int64_t i = start; i < start + size; ++i) {
      const auto j = labels[i];
      if (j < 0 || j >= k)
        throw std::invalid_argument("invalid final label");
      for (int64_t f = 0; f < d; ++f) {
        const double diff = (data[i * d + f] - centers[j * d + f]) * scale;
        subtotal += diff * diff;
      }
    }
    inertia += subtotal;
  }
  return inertia;
}
} // namespace metalsci

#include "test_framework.h"
#include "metalsci/ops/curve_fit.h"
#include <cmath>
#include <stdexcept>

TEST(CurveFitGaussianIsolation) {
  constexpr int m = 65;
  float x[m], y[2*m], start[] = {1, 0, 1, 0, 1, 0, -1, 0};
  for (int i = 0; i < m; ++i) {
    x[i] = (i-32)/8.f;
    double z = (x[i] - 0.4)/0.7;
    y[i] = y[m+i] = 1.2*std::exp(-0.5*z*z) + 0.15;
  }
  float params[8], rss[2];
  int32_t status[2], iterations[2];
  metalsci::curve_fit_f32(x, y, start, params, rss, status, iterations, 2, m, 4, 40);
  CHECK(status[0] == 0 && status[1] == 2);
  CHECK(iterations[0] > 0 && iterations[1] == 0);
  CHECK(rss[0] < 1e-7f);
  CHECK(std::abs(params[1] - 0.4f) < 1e-4f);
  CHECK(std::abs(params[2] - 0.7f) < 1e-4f);
}

TEST(CurveFitRejectsInvalidShape) {
  float f = 0;
  int32_t i = 0;
  bool rejected = false;
  try {
    metalsci::curve_fit_f32(&f, &f, &f, &f, &f, &i, &i, 1, 2, 3, 40);
  } catch (const std::invalid_argument&) { rejected = true; }
  CHECK(rejected);
}

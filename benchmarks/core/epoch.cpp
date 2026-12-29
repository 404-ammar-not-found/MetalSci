#include "metalsci/ops/emeans.h"
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char **argv) {
  const int n = std::stoi(argv[1]), k = 32, d = 32;
  std::mt19937 rng(42);
  std::vector<double> data(n * d), sums(k * d), counts(k, 1.e-10);
  std::vector<int64_t> order(n), labels(n);
  std::iota(order.begin(), order.end(), 0);
  for (auto &x : data)
    x = double(rng()) / rng.max();
  std::vector<double> centers(data.begin(), data.begin() + k * d);
  for (int j = 0; j < k * d; ++j)
    sums[j] = centers[j] * 1.e-10;
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 24; ++i)
    metalsci::emeans_epoch(data.data(), order.data(), n, d, k, 512, i, 24, .2,
                           centers.data(), sums.data(), counts.data(),
                           labels.data());
  std::cout << std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - start)
                       .count() /
                   24
            << ' ';
  for (auto x : centers)
    std::cout << std::hexfloat << x << ';';
  for (auto x : labels)
    std::cout << x << ';';
}

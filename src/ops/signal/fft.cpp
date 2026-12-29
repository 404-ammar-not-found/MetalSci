#include "metalsci/ops/fft.h"
#include "kernels_spectral.h"
#include "metalsci/core/workspace.h"
#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"
#include "metalsci/runtime/dispatcher.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace metalsci {
static KernelLibrary &spectral() {
  static KernelLibrary lib(MetalContext::instance(), "spectral",
                           kernels::spectral_msl);
  return lib;
}

void fft_radix2(MetalBuffer &input, MetalBuffer &output, bool inverse) {
  const auto n = output.num_elements() / 2;
  if (&input == &output || n < 2 || n > INT32_MAX || (n & (n - 1)) ||
      output.num_elements() != 2 * n || input.dtype() != DType::F32 ||
      output.dtype() != DType::F32 ||
      (input.num_elements() != n && input.num_elements() != 2 * n))
    throw std::invalid_argument("radix-2 capacity");
  auto scratch = n > 2 ? workspace().acquire(2 * n) : nullptr;
  Dispatcher d(MetalContext::instance());
  d.batch([&] {
    auto pipeline = spectral().pipeline("fft_stage");
    auto *source = &input;
    for (int64_t width = 2; width <= n; width *= 2) {
      auto *dest = (__builtin_ctzll(n / width) & 1) ? scratch.get() : &output;
      uint32_t p[] = {uint32_t(n), uint32_t(width), uint32_t(inverse),
                      uint32_t(source->num_elements() == n)};
      d.dispatch_1d(pipeline, {source, dest}, n / 2, p, sizeof(p));
      source = dest;
    }
  });
}

static uint32_t binary_radix(uint32_t rest) {
  return 1u << std::min(4, __builtin_ctz(rest));
}

static void *block_pipeline(uint32_t radix) {
  switch (radix) {
  case 16:
    return spectral().pipeline("fft_block_16");
  case 8:
    return spectral().pipeline("fft_block_8");
  case 4:
    return spectral().pipeline("fft_block_4");
  default:
    return spectral().pipeline("fft_block_2");
  }
}

// Encode a batch of contiguous padded lines. The returned buffer depends on
// stage parity. Both leases belong to the caller through command completion.
static void padded_fft(Dispatcher &d, MetalBuffer *&x, MetalBuffer *&tmp,
                       uint32_t n, uint32_t total, bool inverse) {
  for (uint32_t width = 1; width < n;) {
    auto r = binary_radix(n / width);
    width *= r;
    uint32_t args[] = {n, 1, r, width, uint32_t(inverse), 0};
    d.dispatch_1d(block_pipeline(r), {x, tmp}, total / r, args, sizeof(args));
    std::swap(x, tmp);
  }
}

FFTPlan::FFTPlan(std::vector<int64_t> dims, const std::vector<int> &axes,
                 bool inverse) {
  if (dims.empty() || axes.empty())
    throw std::invalid_argument("missing FFT dimensions");
  for (auto n : dims) {
    if (n < 1 || n > INT32_MAX / size_)
      throw std::invalid_argument("FFT dimension");
    size_ *= n;
  }
  std::vector<bool> used(dims.size());
  for (int axis : axes) {
    if (axis < 0 || size_t(axis) >= dims.size() || used[axis])
      throw std::invalid_argument("FFT axis");
    used[axis] = true;
    uint32_t n = dims[axis], inner = 1, width = 1, rest = n;
    for (size_t j = axis + 1; j < dims.size(); ++j)
      inner *= dims[j];
    // A large prime factor makes the direct stage quadratic. Transform the
    // whole axis by Bluestein, with one cached convolution spectrum per axis.
    auto odd = n;
    for (uint32_t f = 2; f <= 31; ++f)
      while (odd % f == 0)
        odd /= f;
    if (odd > 31) {
      uint64_t m = 1;
      while (m < 2ull * n - 1)
        m *= 2;
      if (m > uint64_t(INT32_MAX / (size_ / n)))
        throw std::invalid_argument("padded FFT too large");
      std::vector<float> chirp(2 * size_t(n)), kernel(2 * m);
      for (uint64_t j = 0; j < n; ++j) {
        double phase = (inverse ? 1. : -1.) * std::acos(-1.) *
                       double(j * j % (2ull * n)) / n;
        chirp[2 * j] = std::cos(phase);
        chirp[2 * j + 1] = std::sin(phase);
        kernel[2 * j] = chirp[2 * j];
        kernel[2 * j + 1] = -chirp[2 * j + 1];
        if (j) {
          kernel[2 * (m - j)] = kernel[2 * j];
          kernel[2 * (m - j) + 1] = kernel[2 * j + 1];
        }
      }
      auto &ctx = MetalContext::instance();
      auto factors = ctx.from_host(chirp.data(), {2ll * n}, DType::F32);
      auto a = ctx.from_host(kernel.data(), {int64_t(2 * m)}, DType::F32);
      auto b = ctx.alloc({int64_t(2 * m)}, DType::F32);
      auto *x = a.get();
      auto *tmp = b.get();
      Dispatcher d(ctx);
      d.batch([&] { padded_fft(d, x, tmp, m, m, false); });
      stages_.push_back(
          {n, inner, 0, uint32_t(chirps_.size()), uint32_t(inverse), 0});
      chirps_.push_back({uint32_t(m), factors, x == a.get() ? a : b});
      continue;
    }
    do {
      uint32_t r = 2;
      while (r <= rest / r && rest % r)
        ++r;
      if (r > rest / r)
        r = rest;
      if (r == 2)
        r = binary_radix(rest);
      width *= r;
      stages_.push_back({n, inner, r, width, uint32_t(inverse), 0});
      rest /= r;
    } while (rest > 1);
  }
}
void FFTPlan::execute(MetalBuffer &input, MetalBuffer &output) const {
  if (&input == &output || input.dtype() != DType::F32 ||
      output.dtype() != DType::F32 ||
      (input.num_elements() != size_ && input.num_elements() != 2 * size_) ||
      output.num_elements() != 2 * size_)
    throw std::invalid_argument("FFT capacity");
  auto &lib = spectral();
  auto scratch = stages_.size() > 1 ? workspace().acquire(2 * size_) : nullptr;
  Dispatcher d(MetalContext::instance());
  int64_t max_padded = 0;
  for (auto s : stages_)
    if (!s.radix)
      max_padded = std::max(max_padded, size_ / s.n * chirps_[s.width].padded);
  auto pad = max_padded ? workspace().acquire(2 * max_padded) : nullptr;
  auto temp = max_padded ? workspace().acquire(2 * max_padded) : nullptr;
  d.batch([&] {
    MetalBuffer *source = &input;
    size_t left = stages_.size();
    for (auto stage : stages_) {
      stage.real = source == &input && input.num_elements() == size_;
      auto dest = left-- % 2 ? &output : scratch.get();
      if (!stage.radix) {
        const auto &chirp = chirps_[stage.width];
        const uint32_t m = chirp.padded, total = size_ / stage.n * m;
        uint32_t args[] = {stage.n, stage.inner, m, stage.inverse, stage.real};
        auto *x = pad.get();
        auto *tmp = temp.get();
        d.dispatch_1d(lib.pipeline("chirp_pack"),
                      {source, x, chirp.factors.get()}, total, args,
                      sizeof(args));
        padded_fft(d, x, tmp, m, total, false);
        d.dispatch_1d(lib.pipeline("chirp_product"), {x, chirp.spectrum.get()},
                      total, args, sizeof(args));
        padded_fft(d, x, tmp, m, total, true);
        d.dispatch_1d(lib.pipeline("chirp_unpack"),
                      {x, dest, chirp.factors.get()}, size_, args,
                      sizeof(args));
      } else if (stage.radix % 2 == 0) {
        d.dispatch_1d(block_pipeline(stage.radix), {source, dest},
                      size_ / stage.radix, &stage, sizeof(stage));
      } else {
        d.dispatch_1d(lib.pipeline("fft_mixed"), {source, dest}, size_, &stage,
                      sizeof(stage));
      }
      source = dest;
    }
  });
}
} // namespace metalsci

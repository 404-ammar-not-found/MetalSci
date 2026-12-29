#pragma once
#include "metalsci/metal/metal_buffer.h"
namespace metalsci {
void fft_radix2(MetalBuffer &input, MetalBuffer &output, bool inverse);
// Axes describe logical complex elements, not the trailing pair component.
class FFTPlan {
public:
  FFTPlan(std::vector<int64_t> shape, const std::vector<int> &axes,
          bool inverse);
  void execute(MetalBuffer &input, MetalBuffer &output) const;

private:
  struct Stage {
    uint32_t n, inner, radix, width, inverse, real;
  };
  struct Chirp {
    uint32_t padded;
    std::shared_ptr<MetalBuffer> factors, spectrum;
  };
  std::vector<Chirp> chirps_;
  std::vector<Stage> stages_;
  int64_t size_ = 1;
};
} // namespace metalsci

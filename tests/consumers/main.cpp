#include <metalsci/metal/metal_context.h>
#include <metalsci/ops/tensor_ops.h>

int main() {
  using namespace metalsci;
  float values[] = {1, 2, 3, 4};
  auto buf = MetalContext::instance().from_host(values, {2, 2}, DType::F32);
  Tensor a(buf, Shape({2, 2}));
  auto result = sum(matmul(a, a), 1);
  auto data = static_cast<float *>(result.buffer().contents());
  return data[0] == 17 && data[1] == 37 ? 0 : 1;
}

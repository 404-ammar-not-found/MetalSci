#import <Metal/Metal.h>

#include "metalsci/metal/kernel_library.h"
#include "metalsci/metal/metal_context.h"

#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace metalsci {

namespace {
std::string describe(NSError *err) {
  const char *text = err ? err.localizedDescription.UTF8String : nullptr;
  return text ? text : "unknown error";
}
} // namespace

struct KernelLibrary::Impl {
  MetalContext *ctx = nullptr;
  std::mutex mutex;
  NSMutableArray<id<MTLLibrary>> *libs;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
};

KernelLibrary::KernelLibrary(MetalContext &ctx)
    : impl_(std::make_unique<Impl>()) {
  impl_->ctx = &ctx;
  impl_->libs = [NSMutableArray array];
}

KernelLibrary::KernelLibrary(MetalContext &ctx, const std::string &name,
                             const std::string &msl)
    : KernelLibrary(ctx) {
  add_source(name, msl);
}

KernelLibrary::KernelLibrary(MetalContext &ctx,
                             void (&register_kernels)(KernelLibrary &))
    : KernelLibrary(ctx) {
  register_kernels(*this);
}

KernelLibrary::~KernelLibrary() = default;

void KernelLibrary::add_source(const std::string &name,
                               const std::string &msl) {
  id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->device_handle();
  NSError *err = nil;
  NSString *src = [NSString stringWithUTF8String:msl.c_str()];
  if (!src)
    throw std::invalid_argument("MSL module '" + name + "' is not UTF-8");
  MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
  // Disable fast-math so arithmetic (notably division) is IEEE-correct and
  // matches the JAX CPU reference. `mathMode`/`MTLMathModeSafe` only exist in
  // the macOS 15+ SDK; older SDKs (e.g. Xcode 15.4 CI) fall back to the
  // deprecated-but-equivalent `fastMathEnabled = NO`.
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) &&                                 \
    __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored                                               \
    "-Wdeprecated-declarations" // Only on pre-15 macOS.
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
  }
#else
  opts.fastMathEnabled = NO;
#endif
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
  if (!lib) {
    std::string msg =
        "Failed to compile MSL module '" + name + "': " + describe(err);
    throw std::runtime_error(msg);
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  [impl_->libs addObject:lib];
}

void *KernelLibrary::pipeline(const std::string &fn_name) {
  // Python releases the GIL during ctypes calls; concurrent first use can
  // rehash.
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto it = impl_->pipelines.find(fn_name);
  if (it != impl_->pipelines.end())
    return (__bridge void *)it->second;

  id<MTLDevice> dev = (__bridge id<MTLDevice>)impl_->ctx->device_handle();
  NSString *name = [NSString stringWithUTF8String:fn_name.c_str()];
  if (!name)
    throw std::invalid_argument("kernel name is not UTF-8");
  for (id<MTLLibrary> lib in impl_->libs) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn)
      continue;
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::string msg =
          "Failed to create pipeline for '" + fn_name + "': " + describe(err);
      throw std::runtime_error(msg);
    }
    impl_->pipelines.emplace(fn_name, pso);
    return (__bridge void *)pso;
  }
  throw std::runtime_error("Kernel function not found: " + fn_name);
}

} // namespace metalsci

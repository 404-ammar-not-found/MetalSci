#pragma once
// Shared GPU fixtures for tests: a process-wide MetalContext and a KernelLibrary
// with the elementwise kernels compiled once (MSL compilation is not free, so we
// avoid recompiling per test).

namespace metalsci {
class MetalContext;
class KernelLibrary;
}  // namespace metalsci

namespace testutil {

metalsci::MetalContext& ctx();
metalsci::KernelLibrary& lib();  // elementwise kernels pre-registered

}  // namespace testutil

// Optional CPython accelerator. Link the same dylib as ctypes, never a second
// runtime.
#include "metalsci/core/allocator.h"
#include "metalsci/core/tensor.h"
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace metalsci;

NB_MODULE(_metalsci_core, m) {
  nb::class_<Tensor>(m, "Tensor")
      .def_prop_ro("shape", [](const Tensor &t) { return t.shape().sizes(); })
      .def_prop_ro("strides", [](const Tensor &t) { return t.strides(); })
      .def_prop_ro("offset", &Tensor::offset)
      .def_prop_ro("handle",
                   [](Tensor &t) { return reinterpret_cast<uintptr_t>(&t); });
  m.def("_layout", [](uintptr_t handle, std::vector<int64_t> dims,
                      std::vector<int64_t> steps, int64_t offset) {
    if (!handle)
      throw std::invalid_argument("closed tensor");
    auto storage = *reinterpret_cast<std::shared_ptr<MetalBuffer> *>(handle);
    if (steps.empty())
      return Tensor(storage,
                    Shape::infer(std::move(dims), storage->num_elements()));
    return Tensor(storage, Shape(std::move(dims)), std::move(steps), offset);
  });
  nb::class_<StoragePool>(m, "StoragePool")
      .def("close", &StoragePool::close)
      .def_prop_ro("cached_bytes", &StoragePool::cached_bytes)
      .def_prop_ro("hits", &StoragePool::hits)
      .def("allocate", [](StoragePool &pool, int64_t size) {
        // Transfer one owning ABI handle to DeviceBuffer.free().
        auto owner = pool.acquire(size);
        return reinterpret_cast<uintptr_t>(
            new std::shared_ptr<MetalBuffer>(std::move(owner)));
      });
  m.def("pool",
        [](size_t limit) { return std::make_shared<StoragePool>(limit); });
  m.def("reshape", [](std::vector<int64_t> sizes, int64_t count) {
    return Shape::infer(std::move(sizes), count).sizes();
  });
  m.def("strides", [](std::vector<int64_t> sizes) {
    return Shape(std::move(sizes)).strides();
  });
}

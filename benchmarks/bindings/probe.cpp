#include "metalsci/core/tensor.h"
using metalsci::Shape;

struct View {
  Shape shape;
  std::shared_ptr<int> backing;
  View(int m, int n) : shape({m, n}), backing(std::make_shared<int>(3)) {}
  View(Shape dims, std::shared_ptr<int> data)
      : shape(std::move(dims)), backing(std::move(data)) {}
  View transpose() const {
    return View(Shape({shape.sizes()[1], shape.sizes()[0]}), backing);
  }
  int64_t size() const { return shape.numel(); }
};

#ifdef USE_C
extern "C" __attribute__((visibility("default"))) int64_t size2(int m, int n) {
  return int64_t(m) * n;
}
#else
#ifdef USE_NB
#include <nanobind/nanobind.h>
namespace api = nanobind;
NB_MODULE(probe_nb, m) {
#else
#include <pybind11/pybind11.h>
namespace api = pybind11;
PYBIND11_MODULE(probe_py, m) {
#endif
  api::class_<View>(m, "View")
      .def(api::init<int, int>())
      .def("size", &View::size)
      .def("transpose", &View::transpose);
  auto size2 = [](int m, int n) { return int64_t(m) * n; };
  m.def("size2", size2);
  m.def("released", size2, api::call_guard<api::gil_scoped_release>());
}
#endif

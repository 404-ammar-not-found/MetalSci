cmake_minimum_required(VERSION 3.20)
project(MetalSci LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(METALSCI_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
if(METALSCI_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Objective-C++ translation units use ARC; C++ ones are unaffected.
add_compile_options($<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

# --- Embed hand-written .metal kernels as C++ string headers -----------------
# (runtime-compilation path: no `metal` CLI / .metallib required)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedMetal.cmake)
set(GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GEN_DIR})
set(EMBED_OUTPUTS)
include(kernels/Sources.cmake)
foreach(source IN LISTS METAL_SOURCES)
  get_filename_component(op "${source}" NAME_WE)
  embed_metal("${CMAKE_CURRENT_SOURCE_DIR}/kernels/${source}"
              "${GEN_DIR}/kernels_${op}.h" "${op}_msl")
endforeach()
add_custom_target(embed_kernels DEPENDS ${EMBED_OUTPUTS})

# --- Apple frameworks --------------------------------------------------------
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
find_library(MPS_FRAMEWORK MetalPerformanceShaders REQUIRED)

# --- Metal runtime library ---------------------------------------------------
add_library(metal_rt STATIC
  src/core/allocator.cpp
  src/graph/encoder.mm
  src/ops/core/buckets.cpp
  src/ops/core/spatial.cpp
  src/ops/signal/fft.cpp
  src/ops/linalg/sparse.cpp
  src/ops/linalg/resident_solve.cpp
  src/ops/core/tensor_ops.cpp
  src/ops/core/arrays.cpp
  src/graph/plan.cpp
  src/graph/expression.cpp
  src/metal/metal_context.mm
  src/metal/metal_buffer.mm
  src/metal/kernel_library.mm
  src/runtime/dispatcher.mm
  src/cpu/cpu_matmul.cpp
  src/cpu/fit_cpu.cpp
  src/ops/cluster/emeans.cpp
  src/ops/cluster/resident.cpp
  src/cpu/repro_cpu.cpp
  src/ops/core/elementwise.mm
  src/ops/core/selection.cpp
  src/ops/core/reduce.mm
  src/ops/linalg/batched_solve.mm
  src/ops/linalg/cholesky.mm
  src/ops/linalg/matmul.mm
  src/ops/linalg/mps_matmul.mm
  src/ops/linalg/refine.mm
  src/ops/linalg/refine_batch.mm
  src/ops/nn/mlp.mm
  src/ops/nn/nn.mm
  src/ops/numerics/df64.mm
  src/ops/numerics/repro.mm
  src/ops/optimize/curve_fit.mm
)
set_source_files_properties(src/cpu/repro_cpu.cpp src/ops/cluster/emeans.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
add_library(MetalSci::Runtime ALIAS metal_rt)
set_target_properties(metal_rt PROPERTIES EXPORT_NAME Runtime)
target_compile_features(metal_rt PUBLIC cxx_std_17)
target_compile_options(metal_rt PRIVATE -Wall -Wextra -Wshadow
  -Werror=return-type -Werror=delete-non-virtual-dtor)
target_include_directories(metal_rt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${GEN_DIR}>
  $<INSTALL_INTERFACE:include>)
install(TARGETS metal_rt EXPORT MetalSciTargets ARCHIVE DESTINATION lib)
install(DIRECTORY include/metalsci DESTINATION include PATTERN "capi" EXCLUDE)
install(EXPORT MetalSciTargets FILE MetalSciConfig.cmake NAMESPACE MetalSci:: DESTINATION lib/cmake/MetalSci)
# Use Accelerate's current CBLAS headers (silences the cblas_sgemm deprecation).
target_compile_definitions(metal_rt PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(metal_rt PUBLIC
  ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK} ${ACCELERATE_FRAMEWORK} ${MPS_FRAMEWORK})
add_dependencies(metal_rt embed_kernels)  # ensure kernels are embedded first

# --- C ABI shared library (ctypes / Python frontend) -------------------------
# Optionally includes the XLA FFI custom-call handler (native jax.jit integration)
# when the jaxlib include dir is provided:
#   -DJAX_FFI_INCLUDE_DIR=$(python -c "import jax.ffi; print(jax.ffi.include_dir())")
set(JAX_FFI_INCLUDE_DIR "" CACHE PATH "jaxlib include dir providing xla/ffi/api headers")

set_source_files_properties(src/cpu/fit_cpu.cpp PROPERTIES COMPILE_OPTIONS "-fblocks")
set(CAPI_SOURCES
    src/capi/optimize/capi_cpu_fit.cpp
    src/capi/core/capi_buffers.mm
    src/capi/core/planning.cpp
    src/capi/core/science.cpp
    src/capi/core/kalman.cpp
    src/capi/core/learning.cpp
    src/capi/cluster/capi_emeans.mm
    src/capi/cluster/resident.mm
    src/capi/core/capi_reduce.mm
    src/capi/core/capi_tensor.mm
    src/capi/core/capi_arrays.mm
    src/capi/linalg/capi_async.mm
    src/capi/linalg/capi_batched_solve.mm
    src/capi/linalg/capi_cholesky.mm
    src/capi/linalg/capi_matmul.mm
    src/capi/linalg/capi_refine.mm
    src/capi/linalg/capi_refine_batch.mm
    src/capi/nn/capi_mlp.mm
    src/capi/numerics/capi_df64.mm
    src/capi/numerics/capi_repro.mm
    src/capi/optimize/capi_curve_fit.mm
    src/capi/optimize/capi_multi_peak.mm)
if(JAX_FFI_INCLUDE_DIR)
  list(APPEND CAPI_SOURCES src/ffi/metal_ffi.cpp src/ffi/batched_solve_ffi.cpp)
endif()

add_library(metalsci SHARED ${CAPI_SOURCES})
target_link_libraries(metalsci PRIVATE metal_rt)

option(METALSCI_NANOBIND "Build optional CPython accelerator beside libmetalsci" OFF)
if(METALSCI_NANOBIND)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(nanobind CONFIG REQUIRED)
  option(METALSCI_ABI3 "Experiment with Python 3.12 stable ABI" OFF)
  if(METALSCI_ABI3)
    find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
    set(ms_abi_option STABLE_ABI)
  endif()
  nanobind_add_module(_metalsci_core ${ms_abi_option} NOMINSIZE src/bindings/python/core.cpp)
  target_include_directories(_metalsci_core PRIVATE include)
  target_link_libraries(_metalsci_core PRIVATE metalsci)
  set_target_properties(_metalsci_core PROPERTIES BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "@loader_path")
endif()
if(JAX_FFI_INCLUDE_DIR)
  target_include_directories(metalsci PRIVATE ${JAX_FFI_INCLUDE_DIR})
  message(STATUS "XLA FFI handler enabled (jax.jit integration): ${JAX_FFI_INCLUDE_DIR}")
endif()

# --- Demo / smoke test -------------------------------------------------------
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  return()
endif()
option(METALSCI_BUILD_DEMO "Build the arithmetic demo" ON)
if(METALSCI_BUILD_DEMO)
add_executable(arith_demo tools/quality/arith_demo.mm)
target_link_libraries(arith_demo PRIVATE metal_rt)
endif()

# --- Unit tests --------------------------------------------------------------
include(CTest)
if(NOT BUILD_TESTING)
  return()
endif()

set(TEST_SRCS
  tests/cpp/core/elementwise_test.cpp
  tests/cpp/core/native_test.cpp
  tests/cpp/core/reduce_test.cpp
  tests/cpp/linalg/batched_solve_test.cpp
  tests/cpp/linalg/cholesky_test.cpp
  tests/cpp/linalg/cpu_matmul_test.cpp
  tests/cpp/linalg/matmul_test.cpp
  tests/cpp/linalg/mps_matmul_test.cpp
  tests/cpp/linalg/refine_batch_test.cpp
  tests/cpp/linalg/refine_test.cpp
  tests/cpp/nn/mlp_test.cpp
  tests/cpp/nn/nn_test.cpp
  tests/cpp/numerics/df64_test.cpp
  tests/cpp/numerics/repro_test.cpp
  tests/cpp/optimize/curve_fit_test.cpp
  tests/cpp/runtime/runtime_test.cpp
)

add_executable(kernel_tests
  tests/cpp/test_framework.cpp
  tests/cpp/gpu_test_util.cpp
  ${TEST_SRCS}
)
target_include_directories(kernel_tests PRIVATE tests/cpp)
target_link_libraries(kernel_tests PRIVATE metal_rt)

# Register each TEST(Name) as its own CTest case (source of truth = the macros).
foreach(_f ${TEST_SRCS})
  get_filename_component(_dir "${_f}" DIRECTORY)
  get_filename_component(_domain "${_dir}" NAME)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_f})
  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/${_f} _hits REGEX "^TEST\\(")
  foreach(_line ${_hits})
    string(REGEX REPLACE "^TEST\\(([A-Za-z0-9_]+)\\).*" "\\1" _name "${_line}")
    add_test(NAME ${_name} COMMAND kernel_tests ${_name})
    # kernel_tests returns 125 when a case skips because no Metal GPU is present
    # (e.g. headless CI runners) — mark it Skipped, not Failed.
    set_tests_properties(${_name} PROPERTIES SKIP_RETURN_CODE 125 LABELS "${_domain}")
  endforeach()
endforeach()

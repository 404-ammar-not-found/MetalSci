cmake_minimum_required(VERSION 3.20)
project(MetalSci LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Objective-C++ translation units use ARC; C++ ones are unaffected.
add_compile_options($<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)

# --- Embed hand-written .metal kernels as C++ string headers -----------------
# (runtime-compilation path: no `metal` CLI / .metallib required)
include(${CMAKE_SOURCE_DIR}/cmake/EmbedMetal.cmake)
set(GEN_DIR ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GEN_DIR})
set(EMBED_OUTPUTS)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/elementwise.metal
            ${GEN_DIR}/kernels_elementwise.h
            elementwise_msl)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/matmul.metal
            ${GEN_DIR}/kernels_matmul.h
            matmul_msl)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/reduce.metal
            ${GEN_DIR}/kernels_reduce.h
            reduce_msl)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/cholesky.metal
            ${GEN_DIR}/kernels_cholesky.h
            cholesky_msl)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/batched_solve.metal
            ${GEN_DIR}/kernels_batched_solve.h
            batched_solve_msl)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/df64.metal
            ${GEN_DIR}/kernels_df64.h
            df64_msl)
embed_metal(${CMAKE_SOURCE_DIR}/kernels/nn.metal
            ${GEN_DIR}/kernels_nn.h
            nn_msl)
foreach(op repro refine refine_batch curve_fit fit_peaks voigt multi_peak)
  embed_metal(${CMAKE_SOURCE_DIR}/kernels/${op}.metal ${GEN_DIR}/kernels_${op}.h ${op}_msl)
endforeach()
add_custom_target(embed_kernels DEPENDS ${EMBED_OUTPUTS})

# --- Apple frameworks --------------------------------------------------------
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
find_library(MPS_FRAMEWORK MetalPerformanceShaders REQUIRED)

# --- Metal runtime library ---------------------------------------------------
add_library(metal_rt STATIC
  src/metal/metal_context.mm
  src/metal/metal_buffer.mm
  src/metal/kernel_library.mm
  src/runtime/dispatcher.mm
  src/ops/elementwise.mm
  src/ops/matmul.mm
  src/ops/mps_matmul.mm
  src/ops/reduce.mm
  src/ops/cholesky.mm
  src/ops/batched_solve.mm
  src/ops/df64.mm
  src/ops/nn.mm
  src/ops/mlp.mm
  src/cpu/cpu_matmul.cpp
  src/cpu/repro_cpu.cpp
  src/ops/repro.mm
  src/ops/refine.mm
  src/ops/refine_batch.mm
  src/ops/curve_fit.mm
)
set_source_files_properties(src/cpu/repro_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(metal_rt PUBLIC include ${GEN_DIR})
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
    src/cpu/fit_cpu.cpp
    src/capi/capi_buffers.mm
    src/capi/capi_curve_fit.mm
    src/capi/capi_multi_peak.mm
    src/capi/capi_matmul.mm
    src/capi/capi_async.mm
    src/capi/capi_reduce.mm
    src/capi/capi_cholesky.mm
    src/capi/capi_batched_solve.mm
    src/capi/capi_df64.mm
    src/capi/capi_mlp.mm
    src/capi/capi_repro.mm
    src/capi/capi_refine.mm
    src/capi/capi_refine_batch.mm)
if(JAX_FFI_INCLUDE_DIR)
  list(APPEND CAPI_SOURCES src/ffi/metal_ffi.cpp src/ffi/batched_solve_ffi.cpp)
endif()

add_library(metalsci SHARED ${CAPI_SOURCES})
target_link_libraries(metalsci PRIVATE metal_rt)
if(JAX_FFI_INCLUDE_DIR)
  target_include_directories(metalsci PRIVATE ${JAX_FFI_INCLUDE_DIR})
  message(STATUS "XLA FFI handler enabled (jax.jit integration): ${JAX_FFI_INCLUDE_DIR}")
endif()

# --- Demo / smoke test -------------------------------------------------------
add_executable(arith_demo tools/arith_demo.mm)
target_link_libraries(arith_demo PRIVATE metal_rt)

# --- Unit tests --------------------------------------------------------------
enable_testing()

set(TEST_SRCS
  tests/cpp/repro_test.cpp
  tests/cpp/refine_test.cpp
  tests/cpp/refine_batch_test.cpp
  tests/cpp/curve_fit_test.cpp
  tests/cpp/runtime_test.cpp
  tests/cpp/elementwise_test.cpp
  tests/cpp/matmul_test.cpp
  tests/cpp/cpu_matmul_test.cpp
  tests/cpp/mps_matmul_test.cpp
  tests/cpp/reduce_test.cpp
  tests/cpp/cholesky_test.cpp
  tests/cpp/batched_solve_test.cpp
  tests/cpp/df64_test.cpp
  tests/cpp/nn_test.cpp
  tests/cpp/mlp_test.cpp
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
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_f})
  file(STRINGS ${CMAKE_SOURCE_DIR}/${_f} _hits REGEX "^TEST\\(")
  foreach(_line ${_hits})
    string(REGEX REPLACE "^TEST\\(([A-Za-z0-9_]+)\\).*" "\\1" _name "${_line}")
    add_test(NAME ${_name} COMMAND kernel_tests ${_name})
    # kernel_tests returns 125 when a case skips because no Metal GPU is present
    # (e.g. headless CI runners) — mark it Skipped, not Failed.
    set_tests_properties(${_name} PROPERTIES SKIP_RETURN_CODE 125)
  endforeach()
endforeach()

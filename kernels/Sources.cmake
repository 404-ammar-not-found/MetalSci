# Basenames must be unique: each generates kernels_<name>.h and <name>_msl.
set(METAL_SOURCES
  core/elementwise.metal
  core/selection.metal
  core/spatial.metal
  core/kalman.metal
  core/learning.metal
  core/expression.metal
  core/buckets.metal
  linalg/sparse.metal
  linalg/small_factors.metal
  linalg/rectangular.metal
  linalg/schur.metal
  linalg/pivoted.metal
  core/reduce.metal
  core/arrays.metal
  cluster/ema.metal
  signal/spectral.metal
  linalg/batched_solve.metal
  linalg/cholesky.metal
  linalg/matmul.metal
  linalg/refine.metal
  linalg/refine_batch.metal
  nn/nn.metal
  numerics/df64.metal
  numerics/repro.metal
  optimize/curve_fit.metal
  optimize/fit_peaks.metal
  optimize/multi_peak.metal
  optimize/voigt.metal
)

# Audit the explicit list, never silently compile an unregistered shader.
file(GLOB_RECURSE _found CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
     "${CMAKE_CURRENT_LIST_DIR}/*.metal")
list(SORT METAL_SOURCES)
if(NOT "${_found}" STREQUAL "${METAL_SOURCES}")
  set(_missing ${METAL_SOURCES})
  list(REMOVE_ITEM _missing ${_found})
  list(REMOVE_ITEM _found ${METAL_SOURCES})
  message(FATAL_ERROR "Check kernels/Sources.cmake for duplicate entries or path changes.\n"
                      "Missing files: ${_missing}\nUnregistered files: ${_found}")
endif()

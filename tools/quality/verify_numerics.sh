#!/usr/bin/env bash
# Full local release gate. Keep the user's incremental build intact.
set -euo pipefail
cd "$(dirname "$0")/../.."
python=${PYTHON:-.venv/bin/python}
build=$(mktemp -d "${TMPDIR:-/tmp}/metalsci-gate.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
cmake -S . -B "$build" -G Ninja \
  -DJAX_FFI_INCLUDE_DIR="$("$python" -c 'import jax.ffi; print(jax.ffi.include_dir())')"
cmake --build "$build"
export METALSCI_DYLIB="$build/libmetalsci.dylib"
unset METALSCI_PERF METALSCI_DEVICE METALSCI_MLP_DEVICE METALSCI_NANOBIND
cmake --install "$build" --prefix "$build/install"
cmake -S tests/consumers -B "$build/consumer" -G Ninja -DCMAKE_PREFIX_PATH="$build/install"
cmake --build "$build/consumer"
"$build/consumer/consumer"
"$python" tools/quality/check_repo.py
"$python" tools/quality/test_check_repo.py
"$python" tools/quality/generate_ops.py --check
"$python" tools/quality/api_reference.py --check
"$python" -c 'import metalsci as j; print(j.__version__, j.device_name(), j.library_path()); assert j.solve and j.refine.batched_solve and j.repro.sum and j.bsolve.solve'
for run in 1 2 3; do
  echo "Correctness run $run/3"
  ctest --test-dir "$build" --output-on-failure --no-tests=error | tee "$build/ctest.log"
  if grep -q 'Skipped' "$build/ctest.log"; then
    echo 'Skipped native tests: run the release gate on a Metal GPU.' >&2
    exit 1
  fi
  "$python" -m pytest tests/python -ra
done
METALSCI_PERF=1 "$python" -m pytest tests/python -m perf -ra
"$python" benchmarks/optimize/bench_curve_fit.py
"$python" benchmarks/optimize/bench_fit_cpu.py
"$python" benchmarks/optimize/bench_fit_peaks.py
"$python" benchmarks/numerics/bench_repro.py
"$python" benchmarks/linalg/bench_refine.py --plot --out "${METALSCI_GATE_IMAGES:-$build/images}"
"$python" benchmarks/linalg/bench_bsolve.py
history=(--path "${METALSCI_GATE_HISTORY:-$build/history.jsonl}" --fail)
if [[ -n "${METALSCI_GATE_SUMMARY:-}" ]]; then
  history+=(--summary "$METALSCI_GATE_SUMMARY")
fi
"$python" benchmarks/core/history.py "${history[@]}"

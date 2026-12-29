"""Check the actual shared ctypes functions, not a parallel binding registry."""

import ctypes as ct
import gc
import subprocess
import sys

import numpy as np
import pytest

from metalsci import _capi, repro
from metalsci._capi._runtime import _bind
from metalsci.optimize import _bindings, _peaks


def test_redeclaration_cannot_change_a_shared_handle_signature():
    alloc = _capi.lib.metal_buffer_alloc
    assert alloc.restype is ct.c_void_p
    assert alloc.argtypes == [ct.c_int64]
    assert _bind("metal_buffer_alloc", ct.c_void_p, ct.c_int64) is alloc
    with pytest.raises(TypeError, match="metal_buffer_alloc"):
        _bind("metal_buffer_alloc", ct.c_int, ct.c_int64)
    with pytest.raises(TypeError, match="metal_buffer_alloc"):
        _bind("metal_buffer_alloc", ct.c_void_p, ct.c_int)
    assert alloc.restype is ct.c_void_p
    assert alloc.argtypes == [ct.c_int64]


def test_matmul_variants():
    lib = _capi.lib
    host = [ct.POINTER(ct.c_float)] * 3 + [ct.c_int64] * 3
    for fn in (lib.metal_matmul_f32, lib.metal_mps_matmul_f32):
        assert fn.argtypes == host and fn.restype is ct.c_int
    assert lib.metal_cpu_matmul_f32.argtypes == host
    assert lib.metal_cpu_matmul_f32.restype is None
    assert lib.metal_matmul_auto_f32.argtypes == host + [ct.POINTER(ct.c_int)]
    for fn in (lib.metal_matmul_resident, lib.metal_mps_matmul_resident):
        assert fn.argtypes == [ct.c_void_p] * 3 + [ct.c_int64] * 3
        assert fn.restype is ct.c_int


def test_fit_variants_share_only_the_common_prefix():
    lib = _capi.lib
    f = ct.POINTER(ct.c_float)
    prefix = [f] * 5 + [ct.POINTER(ct.c_int32)] * 2 + [ct.c_int64] * 2
    curve = prefix + [ct.c_int] * 2
    loss = curve + [ct.c_int, f, f, f, ct.c_int, ct.c_int, ct.c_float, f]
    for fn, symbol, args in (
        (_bindings.loss(), lib.metal_fit_loss_f32, loss),
        (_bindings.curve(False), lib.metal_curve_fit_f32, curve),
        (_bindings.curve(True), lib.metal_fit_peaks_f32, curve),
        (_peaks._native(), lib.metal_multi_peak_f32, prefix + [ct.c_int] * 4),
    ):
        assert fn is symbol
        assert fn.restype is ct.c_int
        assert fn.argtypes == args


def test_loss_binding_is_lazy_and_independent_of_plain_curve():
    # Use a fresh CDLL cache regardless of the order of the other tests.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for module in ('jax', 'mlx', 'scipy'):
    sys.modules[module] = None
from metalsci import _capi
from metalsci.optimize import _bindings
symbols = vars(_capi.lib)
assert 'metal_fit_loss_f32' not in symbols
fn = _bindings.loss()
assert fn is symbols['metal_fit_loss_f32']
assert 'metal_curve_fit_f32' not in symbols
assert _bindings.loss() is fn
""",
        ],
        check=True,
    )


def test_resident_roundtrip_and_exact_reductions():
    x = np.array([2**25, 1, -(2**25), 2], dtype=np.float32)
    buf = _capi.DeviceBuffer.from_numpy(x)
    ones = _capi.DeviceBuffer.from_numpy(np.ones_like(x))
    try:
        np.testing.assert_array_equal(buf.download(), x)
        assert repro.sum_resident(buf, x.size) == 3
        assert repro.dot_resident(buf, ones, x.size) == 3
        assert _capi.reduce_sum_resident(ones, x.size) == 4
    finally:
        buf.free()
        ones.free()


def test_failed_fit_records_a_thread_local_message():
    import threading

    from metalsci._capi._runtime import last_error

    null = [None] * 7 + [1, 8]
    assert _peaks._native()(*null, 1, 0, 1, 10) == 2
    assert last_error() == "invalid arguments"
    seen = []
    worker = threading.Thread(target=lambda: seen.append(last_error()))
    worker.start()
    worker.join()
    assert seen == [""]


def test_native_exception_messages_reach_python():
    import metalsci as ms
    from metalsci._capi import science
    from metalsci._capi._runtime import last_error
    from metalsci.errors import ExecutionError

    spare = ms.DeviceBuffer(4)
    a, f, g = ms.ones((3, 3)), ms.empty((3, 3)), ms.empty((3, 3))
    with pytest.raises(ExecutionError, match="small factor dimensions"):
        science.small_factors(False, 9, a._buffer(), f._buffer(), g._buffer())
    # Releasing native objects (as the garbage collector may do while the
    # error is being formatted) must not clear the pending message.
    spare.free()
    assert last_error() == "small factor dimensions"
    ms.ones(2).numpy()
    assert last_error() == ""


def test_native_owners_release_on_collection_and_on_request():
    from metalsci._capi import buffers, pool

    kept = buffers.DeviceBuffer(4), pool._Pool(1 << 20)
    collected = buffers.DeviceBuffer(4), pool._Pool(1 << 20)
    released = [owner._release for owner in (*kept, *collected)]

    kept[0].free()
    kept[0].free()  # idempotent
    kept[1].close()
    with pytest.raises(RuntimeError, match="freed"):
        kept[0].download()
    del collected
    gc.collect()
    assert not any(f.alive for f in released)

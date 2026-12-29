"""Real Metal jobs: no CPU fallback or wall-clock thresholds for correctness."""

import ctypes as ct

import numpy as np
import pytest

from metalsci import DeviceBuffer
from metalsci import matmul_resident_mps_async as submit
from metalsci._capi import lib, matmul_resident_mps


def test_rectangular_same_bits_as_blocking_after_input_free():
    m, k, n = 100, 77, 33
    rng = np.random.default_rng(6)
    a = DeviceBuffer.from_numpy(rng.standard_normal((m, k), dtype=np.float32))
    b = DeviceBuffer.from_numpy(rng.standard_normal((k, n), dtype=np.float32))
    ref, out = DeviceBuffer(m * n), DeviceBuffer(m * n)
    matmul_resident_mps(a, b, ref, m, k, n)
    job = submit(a, b, out, m, k, n)
    a.free()
    b.free()
    assert isinstance(
        job.done(), bool
    )  # small products may already be complete
    job.wait()
    assert job.done()
    job.wait()
    np.testing.assert_array_equal(
        out.download().view("u4"), ref.download().view("u4")
    )
    job.close()
    job.close()
    with pytest.raises(RuntimeError, match="closed"):
        job.wait()


def test_dropping_producer_and_freeing_intermediate_does_not_cancel():
    n = 512
    x = np.arange(n * n, dtype=np.float32).reshape(n, n)
    a = DeviceBuffer.from_numpy(x)
    b = DeviceBuffer.from_numpy(np.eye(n, dtype=np.float32) * 2)
    tmp, out = DeviceBuffer(n * n), DeviceBuffer(n * n)
    submit(a, b, tmp, n, n, n).close()
    a.free()
    consumer = submit(tmp, b, out, n, n, n)
    tmp.free()
    b.free()
    consumer.wait()
    np.testing.assert_array_equal(out.download(x.shape), 4 * x)


def test_many_outstanding_jobs_reverse_wait_and_discard_outputs():
    n = 64
    x = np.arange(n * n, dtype=np.float32)
    a = DeviceBuffer.from_numpy(x)
    jobs = []
    for i in range(1, 129):
        b = DeviceBuffer.from_numpy(i * np.eye(n, dtype=np.float32))
        out = DeviceBuffer(n * n)
        job = submit(a, b, out, n, n, n)
        b.free()
        if i % 4 == 0:
            out.free()  # discard the result but still check completion
        jobs.append((job, out, i))
    a.free()
    for job, out, i in reversed(jobs):
        job.wait()
        assert job.done()
        if out.handle:
            np.testing.assert_array_equal(out.download(), i * x)


def test_invalid_submission_never_dispatches():
    a, out = DeviceBuffer(4), DeviceBuffer(4)
    for d in (0, -1, 2**64 + 2):
        with pytest.raises(ValueError, match="dimensions"):
            submit(a, a, out, 2, d, 2)
    with pytest.raises(TypeError, match="DeviceBuffer"):
        submit(a, a, None, 2, 2, 2)
    with pytest.raises(RuntimeError, match="capacity"):
        submit(a, a, out, 2, 2**62, 2)
    with pytest.raises(RuntimeError, match="aliased"):
        submit(a, a, a, 2, 2, 2)
    out.free()
    with pytest.raises(RuntimeError, match="null buffer"):
        submit(a, a, out, 2, 2, 2)


def test_native_error_status_and_bounded_message(monkeypatch):
    # Exercise the real error path without forcing an actual GPU fault. Pass a
    # null command to the native status query rather than the valid job handle.
    a, out = DeviceBuffer.from_numpy([2.0]), DeviceBuffer(1)
    job = submit(a, a, out, 1, 1, 1)
    job.wait()
    for name, method in (
        ("metal_job_poll", job.done),
        ("metal_job_wait", job.wait),
    ):
        check = getattr(lib, name)
        error = ct.create_string_buffer(5)
        assert check(None, error, len(error)) == -1
        assert error.raw == b"null\x00"
        monkeypatch.setattr(
            lib, name, lambda job, err, size: check(None, err, size)
        )
        with pytest.raises(RuntimeError, match="null Metal job"):
            method()


@pytest.mark.perf
def test_observe_pending_command():
    # Scheduling-dependent: if submit accidentally waits, this can never pass.
    n = 2048
    a = DeviceBuffer.from_numpy(np.eye(n, dtype=np.float32))
    out = DeviceBuffer(n * n)
    jobs = [submit(a, a, out, n, n, n) for _ in range(4)]
    pending = not jobs[-1].done()
    for job in jobs:
        job.wait()
    assert pending

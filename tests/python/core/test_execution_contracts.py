import ctypes as ct

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import metalsci as ms
from metalsci._capi import lib


@pytest.mark.parametrize("optimize", [True, False])
def test_parameter_positions_survive_layout_and_cse(optimize):
    x = ms.ones((3, 3))
    y = ms.tensor(np.arange(9).reshape(3, 3))
    with ms.compile_graph(
        lambda a, b: a.T @ b - b.T @ a, x, x.reshape(3, 3), optimize=optimize
    ) as g:
        ref = x.numpy().T @ y.numpy() - y.numpy().T @ x.numpy()
        np.testing.assert_array_equal(g.execute(x, y).numpy(), ref)
        np.testing.assert_array_equal(g.submit(y, x).wait().numpy(), -ref)
        np.testing.assert_array_equal(g.execute().numpy(), np.zeros((3, 3)))
        x.close()
        np.testing.assert_array_equal(
            g.execute(ms.ones((3, 3)), y).numpy(), ref
        )
        with pytest.raises(ms.errors.ClosedTensorError):
            g.execute()


@settings(max_examples=16, deadline=None, derandomize=True)
@given(st.lists(st.integers(-(2**31), 2**31 - 1), min_size=1, max_size=200))
def test_integer_arithmetic(values):
    a = np.array(values, np.int32)
    b = a[::-1].copy()
    x, y = [ms.tensor(z, dtype=ms.int32) for z in (a, b)]
    dst = ms.empty(x.shape, dtype="int32")
    assert ms.result_type(x, y, 2) == np.int32
    for op, ref in [
        (ms.add, np.add),
        (ms.sub, np.subtract),
        (ms.mul, np.multiply),
        (ms.fmax, np.maximum),
        (ms.fmin, np.minimum),
    ]:
        assert op(x, y, out=dst) is dst
        np.testing.assert_array_equal(dst.numpy(), ref(a, b))
    np.testing.assert_array_equal((3 - x).numpy(), 3 - a)
    np.testing.assert_array_equal(abs(-x).numpy(), np.abs(-a))
    np.testing.assert_array_equal(
        ms.full(x.shape, 2**30 + 1, dtype=ms.int32).numpy(), 2**30 + 1
    )


def test_invalid_integer_conversions_and_aliases():
    for bad in ([1.1], [2**31], [-(2**31) - 1]):
        with pytest.raises(TypeError):
            ms.tensor(bad, dtype=ms.int32)
    with ms.ones(4, dtype="int32") as x:
        for op in (
            lambda: x + 1.5,
            lambda: ms.add(x, ms.ones(4)),
            lambda: ms.sqrt(x),
            lambda: ms.result_type(x, ms.float32),
            lambda: np.asarray(x),
        ):
            with pytest.raises(TypeError):
                op()
        with pytest.raises(ValueError):
            ms.add(x, x, out=x)
    with pytest.raises(ms.errors.ClosedTensorError):
        x.numpy()


def test_native_limits_before_host_access():
    from metalsci._capi import buffers

    with ms.DeviceBuffer(1) as buf:
        data = np.array([7], np.int32)
        assert buffers._transfer(buf.handle, data.ctypes.data, 1, 1) != 0
    # Independent ctypes prototypes avoid changing the shared library signatures.
    fn = ct.CFUNCTYPE(
        ct.c_int,
        *([ct.c_void_p] * 3),
        ct.c_int64,
        ct.c_int64,
        ct.c_int,
        ct.c_int,
    )(("metal_repro_gemv_f32", lib))
    p = data.ctypes.data
    assert fn(p, p, p, 2**32 - 1, 2**32 - 1, 1, 32) != 0
    refine = ct.CFUNCTYPE(
        ct.c_int,
        *([ct.c_void_p] * 5),
        ct.c_int64,
        ct.c_int64,
        ct.c_int,
        ct.c_int,
    )(("metal_refine_batch_f64", lib))
    assert refine(p, p, p, None, None, 2**30, 8, 2, 2) != 0


@pytest.mark.parametrize("width", [1, 3, 4, 8, 32])
def test_skewed_csr_exact(width):
    rng = np.random.default_rng(872)
    lengths = rng.integers(0, 4, size=2048)
    lengths[::67] = 513
    nnz = int(lengths.sum())
    a = ms.sparse.CSR(
        rng.normal(size=nnz),
        rng.integers(0, 256, nnz),
        np.r_[0, lengths.cumsum()],
        (2048, 256),
    )
    x = ms.tensor(rng.normal(size=(256, width)))
    ref = (a @ x).numpy().view("u4")
    for schedule in ("length", "auto"):
        np.testing.assert_array_equal(
            a.matmul(x, schedule=schedule).numpy().view("u4"), ref
        )
    with pytest.raises(ValueError):
        a.matmul(x, schedule="invalid")

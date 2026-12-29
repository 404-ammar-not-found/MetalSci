"""Registered implementations must agree with their public contract and NumPy."""

from dataclasses import FrozenInstanceError
from inspect import signature

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import metalsci as ms
from metalsci import operators


def test_internal_graph_instruction_codes():
    from metalsci._core._contracts import GraphOp

    # Existing metal_node_t callers send these numbers, not generated names.
    assert (
        GraphOp.GATHER,
        GraphOp.GRID_PACK,
        GraphOp.GRID_INTERP,
        GraphOp.SCALAR_CHAIN,
        GraphOp.CONVERT,
        GraphOp.INTEGER_SUM,
        GraphOp.BINARY_MAP,
        GraphOp.INTEGER_GATHER,
        GraphOp.BIQUAD,
        GraphOp.SIMPSON,
        GraphOp.COMPLEX_BINARY,
    ) == (13, 21, 22, 24, 25, 26, 28, 29, 30, 31, 32)


REFERENCE = {
    "std": np.std,
    "linalg.bmm": np.matmul,
    "fir": np.convolve,
    "variance": np.var,
    "trapezoid": lambda a, axis: ((a[:, :-1] + a[:, 1:]) * 0.5).sum(axis),
    "argmin": np.argmin,
    "argmax": np.argmax,
    "histogram": np.bincount,
    "segment_sum": np.add.at,
    "scatter_add": np.add.at,
    "squared_sum": lambda a, axis: np.sum(a * a, axis=axis),
    "interp": np.interp,
    "linalg.norm": np.linalg.norm,
    "linalg.solve_triangular": np.linalg.solve,
    "sum_axis": np.sum,
    "mean": np.mean,
    "linalg.cholesky": np.linalg.cholesky,
    "linalg.batched_solve": np.linalg.solve,
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "fmax": np.fmax,
    "fmin": np.fmin,
    "neg": np.negative,
    "abs": np.abs,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "transpose": np.transpose,
    "linalg.matmul": np.matmul,
}


def test_registry_integrity():
    assert set(operators.registered()) == set(REFERENCE)
    assert operators.registered() == (
        "add",
        "sub",
        "mul",
        "div",
        "fmax",
        "fmin",
        "neg",
        "abs",
        "exp",
        "sqrt",
        "transpose",
        "sum_axis",
        "mean",
        "squared_sum",
        "interp",
        "variance",
        "std",
        "trapezoid",
        "fir",
        "argmin",
        "argmax",
        "histogram",
        "segment_sum",
        "scatter_add",
        "linalg.norm",
        "linalg.solve_triangular",
        "linalg.cholesky",
        "linalg.batched_solve",
        "linalg.bmm",
        "linalg.matmul",
    )
    for name in ("linalg.cholesky", "linalg.batched_solve"):
        assert operators.lookup(name).host == ("gpu", "cpu")
    product = operators.lookup("linalg.matmul")
    assert product.resident == ms.devices(resident=True)
    assert product.host == tuple(d for d in ms.devices() if d != "auto")
    with pytest.raises(KeyError):
        operators.lookup("missing")
    with pytest.raises(FrozenInstanceError):
        product.host = ()
    with pytest.raises(ValueError, match="duplicate"):
        operators._register([product, product])
    with pytest.raises(ValueError, match="concrete"):
        operators._register([operators.Operator("bad", ms.add, ("auto",))])


@pytest.mark.parametrize(
    "name,backend",
    [
        (name, backend)
        for name in operators.registered()
        for backend in operators.lookup(name).resident
    ],
)
@settings(max_examples=10, deadline=None, derandomize=True)
@given(m=st.integers(2, 8), n=st.integers(2, 8), offset=st.integers(1, 16))
def test_registered_resident_operator(name, backend, m, n, offset):
    entry = operators.lookup(name)
    public = ms.linalg if name.startswith("linalg.") else ms
    assert name.split(".")[-1] in public.__all__
    assert entry.function is getattr(public, name.split(".")[-1])
    if hasattr(ms, name.split(".")[-1]):
        assert entry.function is getattr(ms, name.split(".")[-1])
    assert entry.supports_out and "out" in signature(entry.function).parameters
    a = np.arange(offset, offset + m * n, dtype=np.float32).reshape(m, n) / 32
    b = a.T if name == "linalg.matmul" else a + 1
    binary = "b" in signature(entry.function).parameters
    kwargs = (
        {"device": backend}
        if "device" in signature(entry.function).parameters
        else {}
    )
    if name == "linalg.norm":
        expected = np.array([np.linalg.norm(a)])
    elif name == "linalg.bmm":
        a = np.stack((a, a + 1, -a))
        b = a.transpose(0, 2, 1).copy()
        expected = a @ b
    elif name == "linalg.solve_triangular":
        a = np.eye(m, dtype="f") * 2 + np.tril(np.ones((m, m), "f"), -1) / 8
        expected = np.linalg.solve(a, b)
    elif name == "fir":
        binary = True
        b = np.array([0.5, -0.25, 0.125], dtype=np.float32)
        expected = np.stack([np.convolve(row, b)[:n] for row in a])
    elif name == "interp":
        b = b.ravel()
        binary = True
        expected = np.interp(a, np.arange(b.size), b)
    elif name == "histogram":
        a = (np.arange(m * n) + offset) % 3
        kwargs["bins"] = 4
        expected = np.bincount(a, minlength=4)
    elif name in ("scatter_add", "segment_sum"):
        ids = (np.arange(m) + offset) % 3
        expected = np.zeros((3, n))
        np.add.at(expected, ids, a)
        binary = True
        if name == "segment_sum":
            b = ids
            kwargs["segments"] = 3
        else:
            a, b = ids, a
            kwargs["size"] = 3
    elif name in (
        "sum_axis",
        "mean",
        "squared_sum",
        "variance",
        "std",
        "trapezoid",
        "argmin",
        "argmax",
    ):
        kwargs["axis"] = 1
        expected = REFERENCE[name](a, axis=1)
    elif name == "linalg.cholesky":
        a = np.eye(m, dtype="f") * 2 + np.tril(np.ones((m, m), "f"), -1) / 16
        a = a @ a.T
        expected = np.linalg.cholesky(a)
    elif name == "linalg.batched_solve":
        a = np.stack([np.eye(n, dtype="f") * 2] * m)
        binary = True
        expected = np.linalg.solve(a, b[..., None])[..., 0]
    else:
        expected = REFERENCE[name](a, b) if binary else REFERENCE[name](a)
    with ms.tensor(a) as x, ms.tensor(b) as y, ms.empty(expected.shape) as out:
        args = (x, y) if binary else (x,)
        assert entry.function(*args, out=out, **kwargs) is out
        assert out.dtype.name == entry.dtype
        with pytest.raises((ValueError, TypeError)):
            entry.function(*args, out=x, **kwargs)
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6, atol=0)


def test_scientific_dtype_rules_are_not_upload_rules():
    with ms.tensor([True, False]) as x:
        np.testing.assert_array_equal(x.numpy(), [1, 0])
    with pytest.raises(TypeError, match="real numeric"):
        ms.signal.find_peaks([True, False, True], height=0)
    with pytest.raises(TypeError, match="real numeric"):
        ms.tensor([1j])

"""Structural and numerical checks independent of the generated operator table."""

import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import metalsci as ms
from metalsci.errors import ClosedTensorError


@pytest.mark.parametrize(
    "name",
    ["add", "sub", "mul", "div", "fmax", "fmin", "abs", "neg", "exp", "sqrt"],
)
def test_pointwise_contract(name):
    op = ms.operators.lookup(name)
    binary = name in ("add", "sub", "mul", "div", "fmax", "fmin")
    assert op.spec.shape_rule == ("broadcast" if binary else "same")
    assert op.spec.alias == "disjoint"
    x = ms.ones((3, 4))
    args = [x, ms.ones(4)] if binary else [x]
    for invalid in (x.reshape(3, 4), ms.empty(12)):
        with pytest.raises(ValueError):
            op.function(*args, out=invalid)
    x.close()
    with pytest.raises(ClosedTensorError):
        op.function(*args)


@given(
    st.integers(1, 31),
    st.integers(1, 23),
    st.sampled_from([-4, -2, -1, 1, 2, 3]),
)
@settings(max_examples=32, deadline=None, derandomize=True)
def test_strided_broadcast_and_rebinding(m, n, stride):
    a = np.arange(m * n, dtype="f").reshape(m, n)
    x = ms.tensor(a)
    b = ms.ones(n)
    y = x[::stride, ::-1] + b
    expected = a[::stride, ::-1] + 1
    np.testing.assert_array_equal(y.numpy(), expected)
    with ms.compile_graph(lambda u, v: ((u + v) * (u + v)).sum(1), y, b) as g:
        assert g.explain()["parameters"] == 2
        np.testing.assert_array_equal(
            g.execute(y, ms.zeros(n)).numpy(), (expected**2).sum(1)
        )


def test_workspace_ownership():
    ms.memory.empty_cache()
    ms.memory.reset_peak_stats()
    before = ms.memory.stats()["allocated_bytes"]
    x = ms.ones(4096)
    y = ms.fft.fft(x)
    stats = ms.memory.stats()
    assert stats["peak_allocated_bytes"] >= before + 4096 * 4 * 5
    assert stats["workspace_cached_bytes"] >= 4096 * 8
    ms.memory.empty_cache()
    assert ms.memory.stats()["workspace_cached_bytes"] == 0
    assert y.numpy()[0, 0] == 4096


@pytest.mark.parametrize("n", [2, 3, 9, 256, 517])
def test_mean_extremes(n):
    x = ms.full((2, n), 2e38)
    for y in (x.mean(1), x.mean(1, parallel=True), x[:, ::-1].mean(1)):
        np.testing.assert_array_equal(y.numpy(), np.full(2, 2e38, "f"))
    np.testing.assert_array_equal(ms.variance(x, axis=1).numpy(), np.zeros(2))


def test_optimized_python_validation():
    subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            """
import metalsci as ms
import numpy as np
for device in ('cpu', 'gpu'):
    model = ms.Mlp(2, 3, 2, 4, device=device)
    for call in (lambda: model.set_params(np.ones(6), np.zeros(3), np.ones((3,2)), np.zeros(2)),
                 lambda: model.upload_batch(np.ones((5, 2)), [0]*5)):
        try:
            call()
        except ValueError:
            continue
        raise RuntimeError('invalid input accepted')
""",
        ],
        check=True,
    )

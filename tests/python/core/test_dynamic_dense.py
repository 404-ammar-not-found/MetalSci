"""Independent references for typed layouts and dimension-independent programmes."""

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("dtype", [ms.float32, ms.int32])
def test_coordinates(dtype):
    host = np.arange(120).reshape(2, 3, 4, 5)
    x = ms.tensor(host, dtype=dtype)
    for key in (
        ([1, 0], slice(None), [-2, 3]),
        (None, 1, slice(None), [1, 3], slice(None, None, -2)),
        (slice(None), [0, 1], [[2], [3]], None),
        (1, Ellipsis, [2, 3]),
        (slice(None), [2, 0], Ellipsis, [0, 1], [1, 2]),
    ):
        np.testing.assert_array_equal(x[key].numpy(), host[key])
    ids = ms.tensor([[0], [-1]], dtype=ms.int32)
    y = x[ids, [1, 2]]
    # An invalid coordinate cannot be cancelled by another axis offset.
    with pytest.raises(IndexError):
        x[[0], [3], [0], [0]]
    x.close()
    np.testing.assert_array_equal(y.numpy(), host[[[0], [-1]], [1, 2]])


@pytest.mark.parametrize(
    "dtype", [ms.float32, ms.int32, ms.float16, ms.bfloat16]
)
def test_zero_layout(dtype):
    with ms.empty((2, 0, 4), dtype=dtype, allow_zero=True) as x:
        assert x.size == 0 and x.dtype == dtype
        assert ms.interop.to_numpy(x[:, :, ::2]).shape == (2, 0, 2)
        np.testing.assert_array_equal(x.sum(1).numpy(), np.zeros((2, 4)))
        assert x.sum(-1).shape == (2, 0)
        with pytest.raises(IndexError):
            x[:, 0]
    with pytest.raises(ms.errors.ClosedTensorError):
        x.numpy()
    with ms.empty((3,), dtype=dtype) as y:
        assert y.dtype == dtype


@pytest.mark.parametrize(
    "dtype", [ms.float32, ms.int32, ms.float16, ms.bfloat16]
)
def test_dag(dtype):
    @ms.compile_pointwise(dag=True, broadcast=True)
    def f(a, b):
        c = a * b + 1
        d = c + b
        return (d * c + d).sum(-1, keepdims=True)

    for n in (3, 7, 17):
        a = np.arange(n)[:, None]
        b = np.array([-1, 1, 2])
        c = a * b + 1
        d = c + b
        result = f(ms.tensor(a, dtype=dtype), ms.tensor(b, dtype=dtype))
        ref = (d * c + d).sum(-1, keepdims=True)
        if dtype == ms.bfloat16:
            # Round after multiplication as well as addition, independently of Metal.
            def bf(values):
                bits = values.astype("f").view("u4")
                return ((bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000).view(
                    "f"
                )

            ref = bf(bf(d * c) + d).sum(-1, keepdims=True)
        np.testing.assert_array_equal(result.numpy(), ref)
    assert f.cache_info().misses == 1


def test_rounding_and_modular_sum():
    x = ms.tensor([256, 512], dtype=ms.bfloat16)
    f = ms.compile_pointwise(lambda a: (a + 1) - a)
    np.testing.assert_array_equal(f(x).numpy(), [0, 0])
    np.testing.assert_array_equal((x.float() + 1 - x.float()).numpy(), [1, 1])
    x = ms.tensor([[2147483647, 1], [0, -1]], dtype=ms.int32)
    np.testing.assert_array_equal(
        ms.compile_pointwise(lambda a: (a * 3).sum(0))(x).numpy(),
        [2147483645, 0],
    )
    with pytest.raises(TypeError):
        ms.compile_pointwise(lambda a: a.sum(0) + 1)(x)


@pytest.mark.parametrize("rank", [2, 3])
@pytest.mark.parametrize("operation", ["sum", "mean", None])
def test_matrix_plan(rank, operation):
    p = ms.MatrixReductionPlan(rank, operation=operation, axis=-2)
    for n in [2, 7, 9]:
        prefix = () if rank == 2 else (n,)
        a, b = (
            ms.randn(*prefix, n, 5, seed=n),
            ms.randn(*prefix, 5, n + 1, seed=n + 1),
        )
        y = p(a, b)
        ref = a @ b
        if operation:
            ref = getattr(ref, operation)(-2)
        ms.testing.assert_same_bits(y, ref)
    with pytest.raises(ValueError):
        p(a)


def test_reduction_only_and_policy(tmp_path):
    p = ms.MatrixReductionPlan(
        3, product=False, operation="mean", axis=1, keepdims=True
    )
    a = ms.randn(5, 4, 3)
    ms.testing.assert_same_bits(p(a), a.mean(1, keepdims=True))
    profile, report = ms.scheduling.calibrate(
        8, 4, 3, dense=True, triangular=True
    )
    assert (
        "norm" in report
        and "triangular" in report
        and not profile.parallel_ops
    )
    profile.save(tmp_path / "cal.json")
    policy = ms.scheduling.ScheduleSet(tmp_path)
    b = ms.ones((8, 4))
    ms.testing.assert_same_bits(policy.triangular(ms.eye(8), b), b)
    ms.testing.assert_same_bits(policy.apply("norm", b), ms.linalg.norm(b))

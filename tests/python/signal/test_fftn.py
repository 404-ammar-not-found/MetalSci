import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize(
    "shape,axes",
    [
        ((1,), None),
        ((3, 5, 2), (0, 2)),
        ((2, 6, 35), (-1,)),
        ((4, 7, 12), None),
        ((3, 17), (1, 0)),
        ((13, 8), (1,)),
        ((16, 48, 64), (-2, -1)),
        ((3, 37, 5), (1,)),
        ((2, 127), None),
        ((74, 3), (0,)),
        ((257,), None),
    ],
)
def test_mixed_radix(shape, axes):
    rng = np.random.default_rng(19)
    a = rng.normal(size=shape).astype("f")
    b = (a + 1j * rng.normal(size=shape)).astype("complex64")
    plan = ms.fft.FFTPlan(shape, axes)
    out = plan.execute(ms.tensor(a))
    assert out.dtype == np.complex64
    np.testing.assert_allclose(
        out.numpy(), np.fft.fftn(a, axes=axes), rtol=2e-5, atol=2e-5
    )
    assert plan.execute(ms.fft.ComplexTensor.from_numpy(b), out=out) is out
    np.testing.assert_allclose(
        out.numpy(), np.fft.fftn(b, axes=axes), rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        ms.fft.ifftn(out, axes).numpy(), b, rtol=1e-5, atol=4e-6
    )
    with pytest.raises(ms.errors.ShapeError):
        plan.execute(out, out=out)


@pytest.mark.parametrize("axes", [(), (1, -1), (2,), (-3,)])
def test_bad_axes(axes):
    with pytest.raises(ms.errors.ShapeError):
        ms.fft.FFTPlan((2, 3), axes)

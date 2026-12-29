"""Algorithm 1 checks independent of the production state updates."""

import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_shuffled_ema_reference(device):
    x = np.random.default_rng(12).normal(size=(89, 5))
    rng = np.random.default_rng(43)
    c = x[rng.choice(len(x), 4, replace=False)]
    count = np.full(4, 1e-10)
    total = c * count[:, None]
    labels = np.empty(len(x), int)
    for epoch in range(3):
        order = rng.permutation(len(x))
        for step, start in enumerate(range(0, len(x), 10)):
            rows = order[start : start + 10]
            labels[rows] = np.linalg.norm(x[rows, None] - c, axis=2).argmin(1)
            alpha = 0.4 * (
                0.55 + 0.45 * np.cos(np.pi * (epoch * 9 + step) / 27)
            )
            for j in range(4):
                members = x[rows[labels[rows] == j]]
                count[j] = (1 - alpha) * count[j] + alpha * len(members)
                total[j] = (1 - alpha) * total[j] + alpha * members.sum(0)
            c = total / count[:, None]
    ref = np.stack([x[labels == j].mean(0) for j in range(4)])
    result = ms.emeans(
        x,
        4,
        seed=43,
        batch_size=10,
        epochs=3,
        peak_step=0.4,
        threshold=0,
        device=device,
    )
    np.testing.assert_allclose(result.centers, ref, atol=1e-14, rtol=1e-14)
    dist = ((x[:, None] - ref) ** 2).sum(2)
    np.testing.assert_array_equal(result.labels, dist.argmin(1))
    assert result.inertia == pytest.approx(dist.min(1).sum())


@pytest.mark.parametrize("device", ["cpu", "metal", "resident"])
def test_dead_slots_and_unit_step(device):
    x = np.zeros((17, 3))
    result = ms.cluster.emeans(
        x, 5, epochs=1, batch_size=3, peak_step=1, device=device
    )
    assert result.revivals == 1
    assert result.inertia == 0
    assert not result.labels.any()
    assert not result.centers.any()
    assert ms.cluster.emeans is ms.emeans


def test_resident_partial_batch_ema():
    x = np.random.default_rng(12).normal(size=(89, 5))
    kwargs = dict(
        k=4, seed=43, batch_size=10, epochs=3, peak_step=0.4, threshold=0
    )
    cpu = ms.emeans(x, **kwargs)
    fit = ms.emeans(x, **kwargs, device="resident")
    np.testing.assert_allclose(fit.centers, cpu.centers, atol=3e-7, rtol=3e-7)
    np.testing.assert_array_equal(fit.labels, cpu.labels)
    assert fit.inertia == pytest.approx(
        np.sum((x - fit.centers[fit.labels]) ** 2)
    )


def test_resident_chunk_boundaries_and_revival():
    data = np.random.default_rng(13).normal(size=(519, 3))
    a, b = (
        ms.emeans(data, 7, epochs=2, batch_size=2, device="resident")
        for _ in range(2)
    )
    np.testing.assert_array_equal(a.centers, b.centers)
    np.testing.assert_array_equal(a.labels, b.labels)
    dist = ((data[:, None] - a.centers) ** 2).sum(2)
    assert a.inertia == pytest.approx(dist.min(1).sum())


def test_schedule_and_repeatability():
    data = np.random.default_rng(14).normal(size=(1000, 4))
    a = ms.emeans(data, 4, epochs=3)
    b = ms.emeans(data, 4, epochs=3)
    assert a.batch_size == 32
    assert a.peak_step == pytest.approx(
        0.824 * 4**-0.46 * 32**0.9 * 1000**-0.45 * 3**-0.11
    )
    np.testing.assert_array_equal(a.centers, b.centers)
    np.testing.assert_array_equal(a.labels, b.labels)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(k=0),
        dict(k=4),
        dict(k=1, batch_size=0),
        dict(k=1, epochs=0),
        dict(k=1, threshold=-1),
        dict(k=1, peak_step=1.1),
        dict(k=1, device="auto"),
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        ms.emeans([[0], [1], [2]], **kwargs)
    with pytest.raises(ValueError):
        ms.emeans([[np.inf]], 1)

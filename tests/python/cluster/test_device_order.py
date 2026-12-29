import numpy as np
import pytest

import metalsci as ms


@pytest.mark.parametrize("mode", [True, "parallel"])
def test_shuffle_permutation_and_tiled_assignment(mode):
    data = np.random.default_rng(5).normal(size=(4101, 7))
    kwargs = dict(
        epochs=2, seed=13, device="resident", gpu_shuffle=mode, batch_size=4097
    )
    first, second = [ms.emeans(data, 11, **kwargs) for _ in range(2)]
    np.testing.assert_array_equal(first.centers, second.centers)
    distances = ((data[:, None] - first.centers) ** 2).sum(2)
    np.testing.assert_array_equal(first.labels, distances.argmin(1))
    assert first.inertia == pytest.approx(distances.min(1).sum(), rel=1e-6)
    # Independent host reconstruction of the first epoch's device order.
    sample = data[:47]
    rng = np.random.default_rng(13)
    initial = sample[rng.choice(len(sample), 3, replace=False)]
    state = int(rng.bit_generator.random_raw()) & 0xFFFFFFFF
    state0 = state
    order = np.zeros(len(sample), dtype=int)
    for i in range(len(sample)):
        while True:
            state = (state + 0x9E3779B9) & 0xFFFFFFFF
            draw = ((state ^ (state >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
            draw = ((draw ^ (draw >> 15)) * 0x846CA68B) & 0xFFFFFFFF
            draw ^= draw >> 16
            if draw >= 2**32 % (i + 1):
                break
        j = draw % (i + 1)
        order[i], order[j] = order[j], i
    if mode == "parallel":
        bits = (len(sample) - 1).bit_length()
        mask = (1 << bits) - 1
        shift = max(1, bits // 2)
        for i in range(len(sample)):
            x = i
            while True:
                x = (x + state0) & mask
                x = ((x ^ (x >> shift)) * 0x7FEB352D + (state0 >> 16)) & mask
                x = (
                    (x ^ (x >> max(1, bits // 3))) * 0x846CA68B + (state0 >> 8)
                ) & mask
                x = ((x ^ (x >> shift)) * 0x9E3779B9 + (state0 >> 4)) & mask
                x ^= x >> shift
                if x < len(sample):
                    break
            order[i] = x
    np.testing.assert_array_equal(np.sort(order), np.arange(len(sample)))
    count = np.full(3, 1e-10)
    sums = initial * count[:, None]
    labels = np.empty(len(sample), dtype=int)
    for t, sub in enumerate(order[i : i + 7] for i in range(0, 47, 7)):
        alpha = 0.5 * (0.55 + 0.45 * np.cos(np.pi * t / 7))
        labels[sub] = np.square(sample[sub, None] - initial).sum(2).argmin(1)
        count *= 1 - alpha
        sums *= 1 - alpha
        np.add.at(count, labels[sub], alpha)
        np.add.at(sums, labels[sub], alpha * sample[sub])
        initial = sums / count[:, None]
    result = ms.emeans(
        sample,
        3,
        seed=13,
        epochs=1,
        batch_size=7,
        peak_step=0.5,
        threshold=0,
        device="resident",
        gpu_shuffle=mode,
    )
    for j in np.unique(labels):
        np.testing.assert_allclose(
            result.centers[j], sample[labels == j].mean(0), atol=1e-6
        )
    with pytest.raises(ValueError):
        ms.emeans(data, 3, gpu_shuffle=True)

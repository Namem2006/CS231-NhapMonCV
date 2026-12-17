import numpy as np
import pytest

from src.data.preprocessing import shared_zscore_channels


def test_channels_use_one_shared_mean_and_std():
    rng = np.random.default_rng(0)
    pre, post1, post2 = (rng.normal(m, 20, (6, 7, 8)) for m in (100, 160, 140))
    image, stats = shared_zscore_channels([pre, post1, post2])
    pooled = np.concatenate([pre.ravel(), post1.ravel(), post2.ravel()])
    assert stats["mean"] == pytest.approx(pooled.mean()) and stats["std"] == pytest.approx(pooled.std())
    assert np.allclose(image[0], (post1 - pooled.mean()) / pooled.std(), atol=1e-5)
    # channel 2 is (Post1 - Pre) / std: it does not depend on the mean
    assert np.allclose(image[1], (post1 - pre) / pooled.std(), atol=1e-5)


def test_rejects_misaligned_or_non_finite_phases():
    good = np.ones((4, 4, 4))
    with pytest.raises(ValueError):
        shared_zscore_channels([good, np.ones((4, 4, 5))])
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        shared_zscore_channels([good, bad])
    with pytest.raises(ValueError):
        shared_zscore_channels([good])

import numpy as np
import pytest

from src.evaluation.metrics import case_diagnostics, segmentation_metrics, score_case


def ball(shape, center, radius):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2 <= radius ** 2


def test_dice_values():
    a = ball((30, 30, 30), (15, 15, 15), 6)
    assert segmentation_metrics(a, a)["dice"] == pytest.approx(1.0)
    assert segmentation_metrics(a, ball((30, 30, 30), (15, 15, 15), 6) & False)["dice"] == 0.0
    half = a.copy()
    half[:15] = False
    expected = 2 * half.sum() / (half.sum() + a.sum())
    assert segmentation_metrics(half, a)["dice"] == pytest.approx(expected)


def test_hd95_is_zero_for_identical_masks_and_scales_with_spacing():
    a = ball((40, 40, 40), (20, 20, 20), 6)
    b = ball((40, 40, 40), (20, 20, 25), 6)                       # shifted by 5 voxels
    assert segmentation_metrics(a, a)["hd95_mm"] == 0
    one = segmentation_metrics(b, a, (1, 1, 1))["hd95_mm"]
    assert 4 <= one <= 6
    assert segmentation_metrics(b, a, (2, 2, 2))["hd95_mm"] == pytest.approx(2 * one)


def test_empty_masks():
    a = ball((20, 20, 20), (10, 10, 10), 4)
    empty = np.zeros_like(a)
    assert segmentation_metrics(empty, empty) == {"dice": 1.0, "hd95_mm": 0.0}
    assert np.isinf(segmentation_metrics(empty, a)["hd95_mm"])
    assert np.isinf(segmentation_metrics(a, empty)["hd95_mm"])


def test_component_counts_false_positives_and_recall():
    truth = ball((40, 40, 40), (10, 10, 10), 4) | ball((40, 40, 40), (30, 30, 30), 4)   # 2 lesions
    pred = ball((40, 40, 40), (10, 10, 10), 3) | ball((40, 40, 40), (10, 30, 10), 3)    # hit 1, miss 1, 1 false alarm
    info = case_diagnostics(pred, truth, (1, 1, 1), size_threshold_mm3=100)
    assert (info["gt_components"], info["detected_components"], info["fp_components"]) == (2, 1, 1)
    assert info["size_group"] == "other" and not info["pred_empty"]


def test_score_case_uses_zyx_spacing_for_hd95():
    truth = ball((30, 30, 30), (15, 15, 15), 5)
    pred = ball((30, 30, 30), (15, 15, 19), 5)
    unit = score_case(pred, truth, (1, 1, 1), 10)["hd95_mm"]
    assert score_case(pred, truth, (3, 3, 3), 10)["hd95_mm"] == pytest.approx(3 * unit)

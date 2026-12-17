import numpy as np
import pandas as pd
import pytest

from src.evaluation import statistics


def frame(dice, hd95, fp=None, dataset=None):
    n = len(dice)
    return pd.DataFrame({
        "patient_id": [f"P{i:03d}" for i in range(n)], "dataset": dataset or ["A"] * n,
        "dice": dice, "hd95_mm": hd95, "size_group": ["other"] * n, "gt_empty": [False] * n,
        "pred_empty": [False] * n, "fp_components": fp if fp is not None else [0] * n,
        "gt_components": [1] * n, "detected_components": [1] * n})


def test_summarize_counts_inf_hd95_and_zero_dice_cases():
    f = frame([0.0, 0.5, 1.0, 0.9], [np.inf, 10.0, 2.0, 4.0], fp=[2, 0, 1, 1])
    s = statistics.summarize(f)
    assert s["hd95_inf_cases"] == 1 and s["dice_zero_cases"] == 1
    assert s["hd95_finite_mean"] == pytest.approx(16 / 3)
    assert s["fp_components_per_case"] == 1.0 and s["dice_mean"] == pytest.approx(0.6)


def test_paired_test_detects_a_consistent_improvement():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.3, 0.8, 60)
    control = frame(base, rng.uniform(40, 90, 60), fp=[5] * 60)
    candidate = frame(np.clip(base + 0.05 + rng.normal(0, 0.01, 60), 0, 1), rng.uniform(5, 20, 60), fp=[0] * 60)
    result = statistics.paired_test(control, candidate)
    assert result["n"] == 60 and result["mean_delta_dice"] == pytest.approx(0.05, abs=0.01)
    assert result["ci_low"] > 0 and result["wilcoxon_p_dice"] < 1e-6
    assert result["mean_delta_hd95_mm"] < 0 and result["wilcoxon_p_hd95"] < 1e-6
    assert result["fp_delta_per_case"] == -5


def test_wilcoxon_ignores_infinite_pairs_and_handles_identical_runs():
    p, n = statistics.wilcoxon_p([1, 2, np.inf, 4], [2, 3, 5, np.inf])
    assert n == 2
    assert statistics.wilcoxon_p([1, 2, 3], [1, 2, 3]) == (1.0, 3)


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean():
    rng = np.random.default_rng(3)
    control = frame(rng.uniform(0.3, 0.8, 50), [1.0] * 50, dataset=["A"] * 25 + ["B"] * 25)
    candidate = control.assign(dice=control.dice + rng.normal(0.02, 0.05, 50))
    pairs = statistics.pair_cases(control, candidate)
    low, high = statistics.bootstrap_ci(pairs)
    assert (low, high) == tuple(statistics.bootstrap_ci(pairs))
    assert low < (pairs.dice_candidate - pairs.dice_control).mean() < high


def test_pairing_requires_the_same_patients():
    a, b = frame([0.5, 0.6], [1, 2]), frame([0.5, 0.6], [1, 2])
    b["patient_id"] = ["X1", "X2"]
    with pytest.raises(ValueError):
        statistics.pair_cases(a, b)


def test_paired_table_covers_raw_vs_pp_and_every_network_pair():
    base = frame([0.4, 0.5, 0.6, 0.7], [30.0, 20.0, 10.0, 5.0])
    runs = {(m, v): base.assign(dice=base.dice + d) for m, d in (("M1", 0), ("M2", 0.01), ("M3", -0.05))
            for v in ("Raw", "PP")}
    table = statistics.paired_table(runs)
    assert len(table) == 3 + 3 * 2      # raw->PP for 3 networks + 3 network pairs x {Raw, PP}

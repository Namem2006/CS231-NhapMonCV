import numpy as np

from src.postprocessing import LOCKED, postprocess


def blob(prob, zs, ys, xs, value):
    prob[zs, ys, xs] = value


def test_main_block_has_the_largest_probability_mass_and_noise_is_removed():
    prob = np.zeros((30, 30, 30), np.float32)
    blob(prob, slice(2, 8), slice(2, 8), slice(2, 8), 0.9)        # 216 mm3, mass 194
    blob(prob, slice(20, 26), slice(20, 26), slice(20, 26), 0.6)  # same volume, lower mass, far away
    mask = postprocess(prob)
    assert mask[4, 4, 4] and not mask[22, 22, 22]


def test_components_below_v_min_do_not_become_the_main_block():
    prob = np.zeros((30, 30, 30), np.float32)
    blob(prob, slice(2, 5), slice(2, 5), slice(2, 5), 0.99)       # 27 mm3: too small to be main
    blob(prob, slice(15, 21), slice(15, 21), slice(15, 21), 0.55)  # 216 mm3
    mask = postprocess(prob, {"r_max": 1})
    assert mask[17, 17, 17] and not mask[3, 3, 3]


def test_secondary_cluster_rules_distance_peak_and_size():
    prob = np.zeros((20, 20, 60), np.float32)
    blob(prob, slice(3, 9), slice(3, 9), slice(3, 9), 0.9)                 # main block
    blob(prob, slice(3, 9), slice(3, 9), slice(20, 26), 0.85)              # near, strong: kept
    blob(prob, slice(3, 9), slice(3, 9), slice(45, 51), 0.9)               # too far
    blob(prob, slice(12, 18), slice(12, 18), slice(12, 18), 0.6)           # peak < 0.7
    mask = postprocess(prob, {"r_max": 15})
    assert mask[5, 5, 22] and not mask[5, 5, 47] and not mask[14, 14, 14]
    assert not postprocess(prob, {"r_max": 5})[5, 5, 22]


def test_bilateral_scan_rejects_clusters_on_the_other_side():
    prob = np.zeros((20, 20, 60), np.float32)
    blob(prob, slice(3, 9), slice(3, 9), slice(20, 26), 0.9)               # main, left of the midline (29.5)
    blob(prob, slice(3, 9), slice(3, 9), slice(34, 40), 0.9)               # right of the midline, 8 mm away
    cfg = {"r_max": 20}
    assert postprocess(prob, cfg, bilateral=False)[5, 5, 36]
    assert not postprocess(prob, cfg, bilateral=True)[5, 5, 36]


def test_holes_are_filled_and_empty_input_gives_empty_mask():
    prob = np.zeros((20, 20, 20), np.float32)
    blob(prob, slice(3, 12), slice(3, 12), slice(3, 12), 0.9)
    prob[7, 7, 7] = 0.0
    assert postprocess(prob)[7, 7, 7]
    assert not postprocess(np.zeros((8, 8, 8), np.float32)).any()


def test_spacing_converts_voxels_to_mm3():
    prob = np.zeros((20, 20, 20), np.float32)
    blob(prob, slice(2, 7), slice(2, 7), slice(2, 7), 0.9)                 # 125 voxels
    assert postprocess(prob, spacing_zyx=(1, 1, 1))[3, 3, 3]               # 125 < 150 -> fallback keeps it anyway
    prob2 = prob.copy()
    blob(prob2, slice(12, 17), slice(12, 17), slice(12, 17), 0.95)
    kept = postprocess(prob2, spacing_zyx=(2, 2, 2))                       # 1000 mm3 each: main = higher mass
    assert kept[14, 14, 14]


def test_locked_configuration_matches_the_project_setting():
    assert LOCKED == {"threshold": 0.5, "v_min": 150, "v_sec": 150, "alpha": 0.05, "peak": 0.7, "r_max": 40}

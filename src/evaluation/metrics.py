"""Evaluation measures.

Dice        2|P ∩ G| / (|P| + |G|)                      overlap with the expert mask
HD95 (mm)   symmetric 95th-percentile surface distance   boundary error (larger of the two directions)
FP / case   predicted components touching no tumour       false alarms
Lesion recall   fraction of true tumour components touched by the prediction
Dice = 0 cases  cases where the whole tumour is missed
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)   # 26 neighbours


def _surface_points(mask, spacing_zyx):
    """6-connected surface voxels scaled to millimetres."""
    structure = ndimage.generate_binary_structure(3, 1)
    surface = mask ^ ndimage.binary_erosion(mask, structure)
    return np.argwhere(surface).astype(np.float64) * np.asarray(spacing_zyx, dtype=np.float64)


def segmentation_metrics(prediction, truth, spacing_zyx=(1.0, 1.0, 1.0)):
    """Dice and HD95 (mm). HD95 is inf if exactly one of the two masks is empty."""
    prediction, truth = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
    if prediction.shape != truth.shape or prediction.ndim != 3:
        raise ValueError("Prediction and truth must have the same 3D shape")
    denominator = int(prediction.sum()) + int(truth.sum())
    dice = 1.0 if denominator == 0 else 2 * np.count_nonzero(prediction & truth) / denominator
    if not prediction.any() and not truth.any():
        return {"dice": dice, "hd95_mm": 0.0}
    if not prediction.any() or not truth.any():
        return {"dice": dice, "hd95_mm": float("inf")}
    pred_pts, true_pts = _surface_points(prediction, spacing_zyx), _surface_points(truth, spacing_zyx)
    to_truth, _ = cKDTree(true_pts).query(pred_pts, k=1)
    to_pred, _ = cKDTree(pred_pts).query(true_pts, k=1)
    return {"dice": float(dice),
            "hd95_mm": max(float(np.percentile(to_truth, 95)), float(np.percentile(to_pred, 95)))}


def case_diagnostics(prediction, truth, spacing_xyz, size_threshold_mm3):
    """Component-level counts for one case (spacing_xyz is the NIfTI/SimpleITK order)."""
    p, t = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
    pred_labels, n_pred = ndimage.label(p, CONNECTIVITY)
    true_labels, n_true = ndimage.label(t, CONNECTIVITY)
    overlap = p & t
    detected = len(np.unique(true_labels[overlap]))
    volume = float(t.sum() * np.prod(spacing_xyz))
    return {"gt_volume_mm3": volume, "size_group": "small" if volume <= size_threshold_mm3 else "other",
            "gt_empty": not t.any(), "pred_empty": not p.any(),
            "fp_components": n_pred - len(np.unique(pred_labels[overlap])),
            "gt_components": n_true, "detected_components": detected}


def score_case(prediction, truth, spacing_xyz, size_threshold_mm3):
    """All per-case numbers used in the tables (spacing_xyz as stored in the npz)."""
    spacing_xyz = np.asarray(spacing_xyz, dtype=float)
    return {**segmentation_metrics(prediction, truth, spacing_xyz[::-1]),
            **case_diagnostics(prediction, truth, spacing_xyz, size_threshold_mm3)}


def train_size_threshold(metadata_csv, npz_dir):
    """Tumours at or below the 25th percentile of the training volumes count as 'small'."""
    import pandas as pd
    from pathlib import Path

    frame = pd.read_csv(metadata_csv)
    volumes = []
    for patient in frame.loc[frame.split == "train", "patient_id"]:
        with np.load(Path(npz_dir) / f"{patient}.npz", allow_pickle=False) as case:
            volumes.append(float(np.count_nonzero(case["mask"]) * np.prod(case["spacing"])))
    if not volumes:
        raise ValueError("A training split is required for the size threshold")
    return float(np.quantile(volumes, 0.25))

"""Tables and paired statistics.

Every comparison is paired on the same patient: the delta is computed per case, then aggregated.
  * 95% confidence interval of the mean Dice difference: bootstrap, resampled within each dataset.
  * p-values: two-sided Wilcoxon signed-rank test.
Deltas are candidate minus control; a negative HD95 delta is an improvement.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

AXES = ("dataset", "size_group", "focality", "mri_view", "field_strength")
METRIC_COLUMNS = ("patient_id", "dataset", "dice", "hd95_mm", "size_group", "gt_empty",
                  "pred_empty", "fp_components", "gt_components", "detected_components")


def load_metrics(folder):
    """Read one metrics.csv and reject rows that would corrupt the statistics."""
    path = Path(folder) / "metrics.csv"
    frame = pd.read_csv(path, dtype={"patient_id": str})
    missing = set(METRIC_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty or frame.patient_id.isna().any() or frame.patient_id.duplicated().any():
        raise ValueError(f"{path}: patient_id must be present and unique")
    if not frame.dice.between(0, 1).all() or frame.hd95_mm.isna().any() or (frame.hd95_mm < 0).any():
        raise ValueError(f"{path}: Dice must be in [0, 1] and HD95 non-negative or inf")
    return frame.sort_values("patient_id").reset_index(drop=True)


def load_metadata(clinical_excel, splits_csv):
    """Subgroup labels per patient: single/bilateral scan, single/multi focal, field strength."""
    clinical = pd.read_excel(clinical_excel, sheet_name="dataset_info")
    splits = pd.read_csv(splits_csv, dtype={"patient_id": str})
    key = lambda s: s.astype(str).str.strip().str.casefold()
    clinical["_key"], splits["_key"] = key(clinical.patient_id), key(splits.patient_id)
    merged = splits[["_key", "patient_id"]].merge(
        clinical[["_key", "multifocal_cancer", "bilateral_mri", "field_strength"]],
        on="_key", how="left", validate="one_to_one")
    merged["focality"] = merged.pop("multifocal_cancer").map({0: "unifocal", 1: "multifocal"}).fillna("unknown")
    merged["mri_view"] = merged.pop("bilateral_mri").map({0: "unilateral", 1: "bilateral"}).fillna("unknown")
    merged["field_strength"] = merged.field_strength.map(lambda v: f"{v:g}T" if pd.notna(v) else "unknown")
    return merged.drop(columns="_key")


def attach_metadata(metrics, metadata):
    """Add the subgroup columns, keeping exactly the evaluated patients in the same order."""
    merged = metrics.merge(metadata, on="patient_id", how="left", validate="one_to_one", indicator=True)
    if (merged.pop("_merge") != "both").any():
        raise ValueError("Some evaluated patients have no metadata")
    return merged


def summarize(frame):
    """One row of the results table. HD95 is averaged over finite values only, inf cases are counted."""
    dice = frame.dice.to_numpy(dtype=float)
    hd = frame.hd95_mm.to_numpy(dtype=float)
    finite = hd[np.isfinite(hd)]
    total = frame.gt_components.sum()
    return {
        "cases": len(frame),
        "dice_mean": dice.mean(), "dice_sd": dice.std(ddof=1) if len(dice) > 1 else np.nan,
        "dice_median": np.median(dice),
        "hd95_finite_mean": finite.mean() if len(finite) else np.nan,
        "hd95_finite_median": np.median(finite) if len(finite) else np.nan,
        "hd95_inf_cases": int(np.isinf(hd).sum()),
        "fp_components_per_case": frame.fp_components.mean(),
        "lesion_recall": frame.detected_components.sum() / total if total else np.nan,
        "dice_zero_cases": int((dice == 0).sum()),
    }


def pair_cases(control, candidate):
    merged = control.merge(candidate, on=["patient_id", "dataset"], how="outer", sort=True,
                           validate="one_to_one", indicator=True, suffixes=("_control", "_candidate"))
    if (merged.pop("_merge") != "both").any():
        raise ValueError("Paired runs must cover the same patients")
    return merged


def bootstrap_ci(pairs, draws=2000, seed=42):
    """95% CI of the mean paired Dice difference; resampling is done separately inside each dataset."""
    totals = np.zeros(draws)
    rng = np.random.default_rng(seed)
    delta = pairs.dice_candidate - pairs.dice_control
    for _, group in delta.groupby(pairs.dataset):
        values = group.to_numpy()
        totals += rng.choice(values, size=(draws, len(values)), replace=True).sum(1)
    return np.quantile(totals / len(pairs), [0.025, 0.975])


def wilcoxon_p(control, candidate):
    """Two-sided signed-rank p-value over the pairs where both values are finite."""
    control, candidate = np.asarray(control, float), np.asarray(candidate, float)
    finite = np.isfinite(control) & np.isfinite(candidate)
    difference = candidate[finite] - control[finite]
    if not len(difference):
        return np.nan, 0
    if not difference.any():
        return 1.0, len(difference)
    return float(wilcoxon(difference).pvalue), len(difference)


def paired_test(control, candidate):
    pairs = pair_cases(control, candidate)
    low, high = bootstrap_ci(pairs)
    hd_control = pairs.hd95_mm_control.to_numpy(dtype=float)
    hd_candidate = pairs.hd95_mm_candidate.to_numpy(dtype=float)
    finite = np.isfinite(hd_control) & np.isfinite(hd_candidate)
    hd_delta = hd_candidate[finite] - hd_control[finite]
    p_hd, n_hd = wilcoxon_p(hd_control, hd_candidate)
    return {
        "n": len(pairs),
        "mean_delta_dice": float((pairs.dice_candidate - pairs.dice_control).mean()),
        "ci_low": float(low), "ci_high": float(high),
        "wilcoxon_p_dice": wilcoxon_p(pairs.dice_control, pairs.dice_candidate)[0],
        "hd95_finite_pairs": n_hd,
        "mean_delta_hd95_mm": hd_delta.mean() if n_hd else np.nan,
        "wilcoxon_p_hd95": p_hd,
        "fp_delta_per_case": float((pairs.fp_components_candidate - pairs.fp_components_control).mean()),
    }


def main_table(runs):
    """runs maps (model, "Raw" | "PP") to a metrics frame."""
    return pd.DataFrame([{"model": m, "postprocessing": v, **summarize(f)} for (m, v), f in runs.items()])


def subgroup_table(runs):
    """Mean Dice per patient subgroup."""
    rows = []
    for (model, variant), frame in runs.items():
        for axis in AXES:
            for group, part in frame.groupby(axis, sort=True):
                rows.append({"model": model, "postprocessing": variant, "axis": axis,
                             "group": group, **summarize(part)})
    return pd.DataFrame(rows)


def paired_table(runs):
    """Raw vs post-processed for each model, then every pair of networks."""
    models = list(dict.fromkeys(model for model, _ in runs))
    comparisons = [((m, "Raw"), (m, "PP")) for m in models]
    comparisons += [((a, v), (b, v)) for i, a in enumerate(models) for b in models[i + 1:]
                    for v in ("Raw", "PP")]
    rows = [{"control": f"{a[0]} {a[1]}", "candidate": f"{b[0]} {b[1]}", **paired_test(runs[a], runs[b])}
            for a, b in comparisons if a in runs and b in runs]
    return pd.DataFrame(rows)

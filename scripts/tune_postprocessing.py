"""Evaluate a small grid of post-processing settings on the validation split.

Needs the probability maps written by `scripts/evaluate.py --split val`. Searched values:
probability threshold in {0.4, 0.5, 0.6} and maximum surface distance r_max in {40, 50, 60} mm;
the remaining parameters keep the values in configs/config.yaml. The table is for inspection:
the chosen setting is the one written under `postprocessing:` in the config.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.evaluate import bilateral_flags
from src.engine.inference import raw_mask
from src.evaluation.metrics import score_case, train_size_threshold
from src.evaluation.statistics import summarize
from src.postprocessing import postprocess
from src.utils import load_config

THRESHOLDS = (0.4, 0.5, 0.6)
R_MAX = (40, 50, 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--models", nargs="+", default=["M1", "M2", "M3"], choices=["M1", "M2", "M3"])
    parser.add_argument("--ip", default="IP3")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    split = pd.read_csv(paths["splits_metadata_csv"], dtype={"patient_id": str})
    val = split[split.split == "val"]
    bilateral = bilateral_flags(paths["clinical_excel"])
    size_threshold = train_size_threshold(paths["splits_metadata_csv"], paths["processed_npz_dir"])
    settings = [("raw", {})] + [(f"threshold={t}, r_max={r}", {"threshold": t, "r_max": r})
                                for t in THRESHOLDS for r in R_MAX]
    rows = []
    for model in args.models:
        folder = Path(paths["outputs_dir"]) / f"{model}_{args.ip}" / "val"
        per_setting = {name: [] for name, _ in settings}
        for row in val.itertuples():
            probability = np.load(folder / f"{row.patient_id}_prob.npz")["prob"].astype(np.float32)
            with np.load(Path(paths["processed_npz_dir"]) / f"{row.patient_id}.npz") as case:
                truth, spacing = case["mask"][0].astype(bool), case["spacing"]
            for name, override in settings:
                mask = (raw_mask(probability, cfg["inference"]["threshold"]) if name == "raw" else
                        postprocess(probability, {**cfg["postprocessing"], **override}, spacing[::-1],
                                    bilateral[row.patient_id.casefold()]))
                per_setting[name].append({"patient_id": row.patient_id, "dataset": row.dataset,
                                          **score_case(mask, truth, spacing, size_threshold)})
            print(model, row.patient_id, flush=True)
        for name, scores in per_setting.items():
            rows.append({"model": model, "setting": name, **summarize(pd.DataFrame(scores))})
    table = pd.DataFrame(rows)
    output = args.output or Path(paths["outputs_dir"]).parent / "postprocessing" / "val_grid.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(table[["model", "setting", "dice_mean", "hd95_finite_mean", "fp_components_per_case"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Build the result tables from the saved per-case metrics (CPU only, no model is loaded).

  results_<split>.csv     mean Dice / HD95 / FP per case / lesion recall, raw vs post-processed
  paired_<split>.csv      paired comparisons: Wilcoxon p-values and bootstrap 95% CI of the Dice change
  subgroups_<split>.csv   the same measures per patient subgroup
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.evaluation import statistics
from src.utils import load_config


def load_runs(outputs_dir, models, ip, split, metadata, expected):
    runs = {}
    for model in models:
        for variant, name in (("Raw", split), ("PP", f"{split}_postprocessed")):
            folder = Path(outputs_dir) / f"{model}_{ip}" / name
            if not (folder / "metrics.csv").is_file():
                print(f"[skip] missing {folder / 'metrics.csv'}")
                continue
            frame = statistics.load_metrics(folder)
            if set(frame.patient_id) != expected:
                raise ValueError(f"{folder}: metrics do not cover exactly the {len(expected)} {split} cases")
            runs[model, variant] = statistics.attach_metadata(frame, metadata)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--models", nargs="+", default=["M1", "M2", "M3"], choices=["M1", "M2", "M3"])
    parser.add_argument("--ip", default="IP3")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    paths = load_config(args.config)["paths"]
    splits = pd.read_csv(paths["splits_metadata_csv"], dtype={"patient_id": str})
    expected = set(splits.loc[splits.split == args.split, "patient_id"])
    metadata = statistics.load_metadata(paths["clinical_excel"], paths["splits_metadata_csv"])
    runs = load_runs(paths["outputs_dir"], args.models, args.ip, args.split, metadata, expected)
    if not runs:
        raise SystemExit("No metrics found: run scripts/evaluate.py first.")

    out = args.output_dir or Path(paths["outputs_dir"]).parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    tables = {"results": statistics.main_table(runs), "paired": statistics.paired_table(runs),
              "subgroups": statistics.subgroup_table(runs)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}_{args.split}.csv", index=False)
    print(tables["results"].round(3).to_string(index=False))
    print()
    print(tables["paired"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

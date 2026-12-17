"""Build the split table and preprocess every case into one compressed .npz file."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.preprocessing import preprocess_case, save_case
from src.data.splits import build_split_table
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--rebuild-splits", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="re-process cases that already exist")
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths, options = cfg["paths"], cfg["preprocessing"]

    metadata_path = Path(paths["splits_metadata_csv"])
    if args.rebuild_splits or not metadata_path.exists():
        table = build_split_table(paths["clinical_excel"], paths["official_splits_csv"], metadata_path,
                                  options["val_ratio"], cfg["project"]["seed"])
        print(table.split.value_counts().to_string())
    metadata = pd.read_csv(metadata_path)

    images = {p.name.lower(): p for p in Path(paths["raw_images_dir"]).iterdir() if p.is_dir()}
    masks = {p.name.lower(): p for p in Path(paths["raw_expert_seg_dir"]).glob("*.nii.gz")}
    destination = Path(paths["processed_npz_dir"])
    failures = {}
    for index, case_id in enumerate(metadata.patient_id.astype(str), 1):
        target = destination / f"{case_id}.npz"
        if target.exists() and not args.overwrite:
            continue
        try:
            folder = images[case_id.lower()]
            phases = sorted(p for p in folder.glob("*_[0-9][0-9][0-9][0-9].nii.gz"))
            data = preprocess_case(phases, masks[f"{case_id.lower()}.nii.gz"], tuple(options["spacing"]),
                                   options["zscore_eps"], options["output_dtype"])
            save_case(target, data)
            print(f"[{index}/{len(metadata)}] {case_id} ok", flush=True)
        except Exception as error:   # keep going; report all failures at the end
            failures[case_id] = f"{type(error).__name__}: {error}"
            print(f"[{index}/{len(metadata)}] {case_id} FAILED {error}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} cases failed: {failures}")


if __name__ == "__main__":
    main()

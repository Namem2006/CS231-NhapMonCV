"""Predict every case of a split, then score the raw mask and the post-processed mask.

Writes, per network:
  <outputs>/<MODEL>_<IP>/<split>/metrics.csv                 raw mask (p >= threshold)
  <outputs>/<MODEL>_<IP>/<split>_postprocessed/metrics.csv   after post-processing
  <outputs>/<MODEL>_<IP>/<split>/<case>_prob.npz             probability maps (reused by tuning/figures)
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.data.dataset import MAMA_MIA_Dataset
from src.engine.inference import predict_probability, raw_mask
from src.evaluation.metrics import score_case, train_size_threshold
from src.models import build_model
from src.postprocessing import postprocess
from src.utils import load_config, resolve_device


def bilateral_flags(clinical_excel):
    """patient_id (lower case) -> True if the scan covers both breasts."""
    clinical = pd.read_excel(clinical_excel, sheet_name="dataset_info")
    return {str(p).strip().casefold(): bool(b) for p, b in zip(clinical.patient_id, clinical.bilateral_mri)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["M1", "M2", "M3"], required=True)
    parser.add_argument("--ip", choices=["IP1", "IP2", "IP3"], default="IP3")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--reuse-probs", action="store_true", help="skip prediction if a probability map exists")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    root = Path(args.outputs_dir or paths["outputs_dir"]) / f"{args.model}_{args.ip}"
    checkpoint = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    saved = checkpoint["run_config"]
    patch_size = tuple(saved["training"]["patch_size"])
    device = resolve_device(args.device)
    model = build_model(args.model, args.ip, saved["model_config"], patch_size)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    threshold = cfg["inference"]["threshold"]
    pp_config = cfg["postprocessing"]
    bilateral = bilateral_flags(paths["clinical_excel"])
    size_threshold = train_size_threshold(paths["splits_metadata_csv"], paths["processed_npz_dir"])
    dataset = MAMA_MIA_Dataset(paths["splits_metadata_csv"], paths["processed_npz_dir"], args.split, args.ip)
    raw_dir, pp_dir = root / args.split, root / f"{args.split}_postprocessed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pp_dir.mkdir(parents=True, exist_ok=True)

    raw_rows, pp_rows = [], []
    for index in range(len(dataset)):
        item = dataset[index]
        case_id = str(item["patient_id"])
        prob_path = raw_dir / f"{case_id}_prob.npz"
        if args.reuse_probs and prob_path.is_file():
            probability = np.load(prob_path)["prob"].astype(np.float32)
        else:
            with torch.inference_mode():
                probability = predict_probability(
                    model, item["image"].unsqueeze(0), device, patch_size,
                    saved["training"]["sw_batch_size"], saved["training"]["sw_overlap"],
                    stitch_on_device=device.type == "cuda")
            np.savez_compressed(prob_path, prob=probability.astype(np.float16))
        truth = item["mask"][0].numpy().astype(bool)
        with np.load(Path(paths["processed_npz_dir"]) / f"{case_id}.npz") as case:
            spacing = case["spacing"]
        cleaned = postprocess(probability, pp_config, spacing[::-1], bilateral[case_id.casefold()])
        base = {"patient_id": case_id, "dataset": item["dataset"]}
        raw_rows.append({**base, **score_case(raw_mask(probability, threshold), truth, spacing, size_threshold)})
        pp_rows.append({**base, **score_case(cleaned, truth, spacing, size_threshold)})
        print(f"[{index + 1}/{len(dataset)}] {case_id} Dice raw={raw_rows[-1]['dice']:.3f} "
              f"post-processed={pp_rows[-1]['dice']:.3f}", flush=True)

    pd.DataFrame(raw_rows).to_csv(raw_dir / "metrics.csv", index=False)
    pd.DataFrame(pp_rows).to_csv(pp_dir / "metrics.csv", index=False)
    (root / f"{args.split}_protocol.json").write_text(json.dumps(
        {"threshold": threshold, "postprocessing": pp_config, "patch_size": patch_size,
         "size_threshold_mm3": size_threshold}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

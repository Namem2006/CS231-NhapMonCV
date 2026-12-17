"""Figures: validation learning curves, and a qualitative comparison on chosen cases.

  python scripts/make_figures.py curves
  python scripts/make_figures.py cases --model M1 --cases DUKE_789 NACT_39 --split test
Case figure columns: Post1 | expert mask | raw prediction | post-processed prediction (axial slice
through the centre of the expert mask; green = correct, red = false alarm, blue = missed).
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.evaluate import bilateral_flags
from src.engine.inference import raw_mask
from src.postprocessing import postprocess
from src.utils import load_config


def curves(cfg, args):
    figure, axis = plt.subplots(figsize=(6.5, 4))
    for model in args.models:
        folder = Path(cfg["paths"]["outputs_dir"]) / f"{model}_{args.ip}"
        history = pd.read_csv(folder / "history.csv").dropna(subset=["val_dice"])
        line, = axis.plot(history.epoch, history.val_dice, label=model)
        best = history.loc[history.val_dice.idxmax()]
        axis.scatter([best.epoch], [best.val_dice], color=line.get_color(), marker="*", s=90)
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation Dice")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    out = Path(args.output or Path(cfg["paths"]["outputs_dir"]).parent / "figures" / "learning_curves.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=160)
    print(out)


def error_overlay(prediction, truth):
    """RGB image: green = true positive, red = false positive, blue = false negative."""
    rgb = np.zeros((*truth.shape, 3), np.float32)
    rgb[prediction & truth] = (0.1, 0.8, 0.2)
    rgb[prediction & ~truth] = (0.9, 0.1, 0.1)
    rgb[~prediction & truth] = (0.2, 0.4, 1.0)
    return rgb


def cases(cfg, args):
    paths = cfg["paths"]
    bilateral = bilateral_flags(paths["clinical_excel"])
    figure, axes = plt.subplots(len(args.cases), 4, figsize=(11, 2.9 * len(args.cases)), squeeze=False)
    for row, case_id in enumerate(args.cases):
        folder = Path(paths["outputs_dir"]) / f"{args.model}_{args.ip}" / args.split
        probability = np.load(folder / f"{case_id}_prob.npz")["prob"].astype(np.float32)
        with np.load(Path(paths["processed_npz_dir"]) / f"{case_id}.npz") as case:
            post1 = case["image"][0]
            truth = case["mask"][0].astype(bool)
            spacing = case["spacing"]
        raw = raw_mask(probability, cfg["inference"]["threshold"])
        cleaned = postprocess(probability, cfg["postprocessing"], spacing[::-1], bilateral[case_id.casefold()])
        z = int(np.round(np.argwhere(truth)[:, 0].mean())) if truth.any() else truth.shape[0] // 2
        shown = [("Post1", None), ("expert mask", None), ("raw prediction", raw), ("post-processed", cleaned)]
        for col, (title, mask) in enumerate(shown):
            axis = axes[row, col]
            axis.imshow(post1[z], cmap="gray", origin="lower")
            if col == 1:
                axis.contour(truth[z], levels=[0.5], colors="yellow", linewidths=1)
            elif mask is not None:
                axis.imshow(error_overlay(mask[z], truth[z]), alpha=np.where(mask[z] | truth[z], 0.55, 0.0),
                            origin="lower")
            axis.set_title(f"{case_id}: {title}" if col == 0 else title, fontsize=9)
            axis.axis("off")
    figure.tight_layout()
    out = Path(args.output or Path(paths["outputs_dir"]).parent / "figures" / "cases.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=150)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    plot = sub.add_parser("curves")
    plot.add_argument("--models", nargs="+", default=["M1", "M2", "M3"])
    plot.set_defaults(handler=curves)
    case = sub.add_parser("cases")
    case.add_argument("--model", default="M1")
    case.add_argument("--cases", nargs="+", required=True)
    case.add_argument("--split", default="test")
    case.set_defaults(handler=cases)
    for command in (plot, case):
        command.add_argument("--ip", default="IP3")
        command.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.handler(load_config(args.config), args)


if __name__ == "__main__":
    main()

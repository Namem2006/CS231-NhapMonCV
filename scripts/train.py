"""Train one network (M1, M2 or M3) from scratch and keep the checkpoint with the best validation Dice."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.data.dataset import build_loaders
from src.engine import LinearWarmupCosineAnnealingLR, Trainer
from src.losses import DiceBCELoss
from src.models import build_model, validate_patch_size
from src.utils import load_config, resolve_device, seed_everything, training_settings


def run_directory(cfg, model, ip):
    return Path(cfg["paths"]["outputs_dir"]) / f"{model}_{ip}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", choices=["M1", "M2", "M3"], required=True)
    parser.add_argument("--ip", choices=["IP1", "IP2", "IP3"], default="IP3",
                        help="input channels: IP1 = Post1, IP2 = Post1 - Pre, IP3 = both")
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    parser.add_argument("--outputs-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.outputs_dir is not None:
        cfg["paths"]["outputs_dir"] = str(args.outputs_dir)
    seed_everything(cfg["project"]["seed"])
    training = training_settings(cfg, args.model)
    if args.epochs is not None:
        training["epochs"] = args.epochs
    patch_size = tuple(training["patch_size"])
    validate_patch_size(args.model, patch_size, cfg["model"])

    device = resolve_device(args.device)
    model = build_model(args.model, args.ip, cfg["model"], patch_size).to(device)
    paths = cfg["paths"]
    loaders = build_loaders(
        paths["splits_metadata_csv"], paths["processed_npz_dir"], args.ip, training["batch_size"],
        patch_size, cfg["project"]["num_workers"], training["cache_rate"], cfg["project"]["seed"],
        training["positive_patch_probability"], training["patches_per_case"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"],
                                  weight_decay=training["weight_decay"],
                                  **({"fused": True} if device.type == "cuda" else {}))
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, training["warmup_epochs"], training["epochs"])
    trainer = Trainer(
        model, optimizer, DiceBCELoss(), scheduler, device=device, use_amp=training["use_amp"],
        grad_clip=training["grad_clip"], val_roi_size=patch_size, sw_batch_size=training["sw_batch_size"],
        sw_overlap=training["sw_overlap"], prob_threshold=cfg["inference"]["threshold"],
        val_interval=training["val_interval"], early_stopping_patience=training["early_stopping_patience"],
        early_stopping_min_epochs=training["early_stopping_min_epochs"],
        grad_accum_steps=training["grad_accum_steps"])
    run_config = {"model": args.model, "ip": args.ip, "seed": cfg["project"]["seed"],
                  "model_config": cfg["model"], "training": training, "inference": cfg["inference"]}
    trainer.fit(loaders["train"], loaders["val"], training["epochs"],
                run_directory(cfg, args.model, args.ip), run_config)


if __name__ == "__main__":
    main()

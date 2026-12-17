"""Configuration, seeding and device helpers."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GMT7 = timezone(timedelta(hours=7))


def now_gmt7():
    return datetime.now(GMT7).strftime("%d-%m-%Y %H:%M:%S")


def load_config(config_path="configs/config.yaml"):
    """Load the YAML config; relative paths are resolved against the repository root."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for key, value in config["paths"].items():
        value = Path(value)
        config["paths"][key] = str(value if value.is_absolute() else PROJECT_ROOT / value)
    return config


def training_settings(config, model):
    """Training block with the per-model overrides applied (e.g. M3: batch 4, accumulation 2)."""
    settings = {k: v for k, v in config["training"].items() if k != "per_model"}
    settings.update(config["training"].get("per_model", {}).get(model, {}))
    return settings


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested=None):
    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    return device

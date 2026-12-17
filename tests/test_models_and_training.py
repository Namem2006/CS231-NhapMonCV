import json

import pandas as pd
import pytest
import torch

from src.data.dataset import build_loaders
from src.engine import LinearWarmupCosineAnnealingLR, Trainer
from src.engine.inference import predict_probability, raw_mask
from src.losses import DiceBCELoss
from src.models import build_model, validate_patch_size
from src.utils import training_settings

SMALL = {"nnunet_features": (8, 16, 32, 64, 64), "attention_channels": (8, 16, 32, 64, 64),
         "swin_feature_size": 12, "swin_use_checkpoint": False}


@pytest.mark.parametrize("arch", ["M1", "M2", "M3"])
def test_each_network_maps_two_channels_to_one_logit_channel(arch):
    side = 64 if arch == "M3" else 32           # Swin UNETR needs a larger bottleneck than 1 voxel
    model = build_model(arch, "IP3", SMALL, patch_size=(side,) * 3).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 2, side, side, side))
    assert out.shape == (1, 1, side, side, side)


def test_patch_size_must_match_the_downsampling_factor():
    validate_patch_size("M1", (96, 96, 96))
    with pytest.raises(ValueError):
        validate_patch_size("M1", (90, 96, 96))
    with pytest.raises(ValueError):                  # bottleneck would be a single voxel
        validate_patch_size("M1", (32, 32, 32))


def test_lr_schedule_warms_up_then_follows_a_cosine():
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=3e-4)
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=5, max_epochs=120)
    rates = []
    for _ in range(120):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == pytest.approx(3e-4 / 5) and rates[4] == pytest.approx(3e-4)
    assert max(rates) == pytest.approx(3e-4) and rates[-1] < 1e-6
    assert all(a >= b for a, b in zip(rates[5:], rates[6:]))


def test_per_model_overrides_give_m3_batch_4_with_accumulation_2():
    from src.utils import load_config
    cfg = load_config()
    assert training_settings(cfg, "M1")["batch_size"] == 8
    m3 = training_settings(cfg, "M3")
    assert (m3["batch_size"], m3["grad_accum_steps"]) == (4, 2)


def test_training_loop_saves_best_checkpoint_and_stops_early(synthetic_data, tmp_path):
    csv, npz = synthetic_data
    torch.manual_seed(0)
    model = build_model("M1", "IP3", SMALL, (32, 32, 32))
    loaders = build_loaders(csv, npz, "IP3", batch_size=2, patch_size=(32, 32, 32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=1, max_epochs=8)
    trainer = Trainer(model, optimizer, DiceBCELoss(), scheduler, device="cpu", val_roi_size=(32, 32, 32),
                      val_interval=2, early_stopping_patience=4, early_stopping_min_epochs=4,
                      grad_accum_steps=2)
    history = trainer.fit(loaders["train"], loaders["val"], 8, tmp_path / "run", {"model": "M1"})
    assert (tmp_path / "run" / "best.pt").is_file() and (tmp_path / "run" / "last.pt").is_file()
    assert history.val_dice.notna().sum() >= 2 and history.val_dice.isna().sum() >= 1   # val every 2 epochs
    summary = json.loads((tmp_path / "run" / "run_summary.json").read_text())
    best = torch.load(tmp_path / "run" / "best.pt", weights_only=True)
    assert summary["best_val_dice"] == pytest.approx(best["val_dice"])
    assert pd.read_csv(tmp_path / "run" / "history.csv").val_dice.max() == pytest.approx(best["val_dice"])


def test_early_stopping_waits_for_min_epochs_and_patience(synthetic_data, tmp_path):
    csv, npz = synthetic_data
    model = build_model("M1", "IP3", SMALL, (32, 32, 32))
    loaders = build_loaders(csv, npz, "IP3", batch_size=2, patch_size=(32, 32, 32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)       # lr = 0: val Dice never improves
    trainer = Trainer(model, optimizer, DiceBCELoss(), None, device="cpu", val_roi_size=(32, 32, 32),
                      val_interval=1, early_stopping_patience=2, early_stopping_min_epochs=3)
    history = trainer.fit(loaders["train"], loaders["val"], 10, tmp_path / "run")
    assert history.epoch.iloc[-1] == 3            # best at epoch 1, patience 2 satisfied at epoch 3 = min_epochs
    assert json.loads((tmp_path / "run" / "run_summary.json").read_text())["stopped_early"]


def test_sliding_window_prediction_covers_the_whole_scan(synthetic_data):
    torch.manual_seed(0)
    model = build_model("M1", "IP3", SMALL, (32, 32, 32)).eval()
    image = torch.randn(1, 2, 40, 44, 36)              # not a multiple of the window
    with torch.no_grad():
        prob = predict_probability(model, image, "cpu", (32, 32, 32), 1, 0.5)
    assert prob.shape == (40, 44, 36) and prob.min() >= 0 and prob.max() <= 1
    assert raw_mask(prob, 0.5).dtype == bool

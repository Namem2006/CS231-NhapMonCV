"""Training loop: AdamW, warmup + cosine LR, bf16, gradient clipping, validation on whole
scans, early stopping, and the checkpoint with the best validation Dice."""

import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.optim.lr_scheduler import LRScheduler

from src.utils import now_gmt7
from .inference import predict_logits


class LinearWarmupCosineAnnealingLR(LRScheduler):
    """LR rises linearly for `warmup_epochs`, then decays along a cosine to `min_lr`."""

    def __init__(self, optimizer, warmup_epochs=5, max_epochs=120, min_lr=0.0, last_epoch=-1):
        if max_epochs < 1 or not 0 <= warmup_epochs < max_epochs:
            raise ValueError("Require max_epochs >= 1 and 0 <= warmup_epochs < max_epochs")
        self.warmup_epochs, self.max_epochs, self.min_lr = warmup_epochs, max_epochs, min_lr
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            return [base * (epoch + 1) / self.warmup_epochs for base in self.base_lrs]
        progress = min(1.0, (epoch - self.warmup_epochs) /
                       max(1, self.max_epochs - self.warmup_epochs - 1))
        return [self.min_lr + (base - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
                for base in self.base_lrs]


class Trainer:
    def __init__(self, model, optimizer, criterion, scheduler=None, device=None, use_amp=True,
                 grad_clip=1.0, val_roi_size=(96, 96, 96), sw_batch_size=1, sw_overlap=0.5,
                 prob_threshold=0.5, val_interval=5, early_stopping_patience=25,
                 early_stopping_min_epochs=40, grad_accum_steps=1):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.optimizer, self.criterion, self.scheduler = optimizer, criterion, scheduler
        self.amp_enabled = bool(use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.grad_clip = grad_clip
        self.val_roi_size, self.sw_batch_size, self.sw_overlap = tuple(val_roi_size), sw_batch_size, sw_overlap
        self.prob_threshold = prob_threshold
        self.val_interval = max(1, int(val_interval))
        self.patience = max(0, int(early_stopping_patience))
        self.min_epochs = max(0, int(early_stopping_min_epochs))
        self.grad_accum_steps = max(1, int(grad_accum_steps))

    def _epoch(self, loader, training):
        """One pass over `loader`. Returns mean loss and mean Dice at the probability threshold."""
        self.model.train(training)
        loss_sum = dice_sum = 0.0
        count = 0
        accum = self.grad_accum_steps if training else 1
        num_batches = len(loader)
        if training:
            self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            image = batch["image"].to(self.device, dtype=torch.float32, non_blocking=True)
            target = batch["mask"].to(self.device, dtype=torch.float32, non_blocking=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                    enabled=self.amp_enabled):
                    if training:
                        logits = self.model(image)
                    else:  # validation: whole scan with the sliding window
                        logits = predict_logits(self.model, image, self.device, self.val_roi_size,
                                                self.sw_batch_size, self.sw_overlap,
                                                stitch_on_device=self.device.type == "cuda")
                        target = target.to(logits.device)
                    loss = self.criterion(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                if training:
                    # Gradient accumulation: average over the micro-batches of one window.
                    window = min(accum, num_batches - ((step - 1) // accum) * accum)
                    (loss / window).backward()
                    if step % accum == 0 or step == num_batches:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip,
                                                       error_if_nonfinite=True)
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
            pred = logits.detach().float().sigmoid() >= self.prob_threshold
            truth = target.bool()
            dims = (1, 2, 3, 4)
            denominator = pred.sum(dims) + truth.sum(dims)
            dice = torch.where(denominator > 0, 2 * (pred & truth).sum(dims) / denominator.clamp_min(1), 1.0)
            count += image.shape[0]
            loss_sum += float(loss.detach()) * image.shape[0]
            dice_sum += float(dice.sum())
        if not count:
            raise ValueError("Empty loader")
        return {"loss": loss_sum / count, "dice": dice_sum / count}

    @staticmethod
    def _atomic_save(data, path):
        temporary = path.with_suffix(".tmp")
        try:
            torch.save(data, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def fit(self, train_loader, val_loader, epochs, output_dir, run_config=None):
        """Train for up to `epochs`. best.pt keeps the highest validation Dice, last.pt the latest."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        history, best_dice, best_epoch, stopped_early = [], -1.0, 0, False
        last_epoch = 0
        for epoch in range(epochs):
            start = time.time()
            lr = self.optimizer.param_groups[0]["lr"]
            train = self._epoch(train_loader, True)
            if self.scheduler is not None:
                self.scheduler.step()
            last_epoch = epoch + 1
            do_val = last_epoch % self.val_interval == 0 or last_epoch == epochs
            improved = False
            val_loss = val_dice = float("nan")
            if do_val:
                with torch.no_grad():
                    val = self._epoch(val_loader, False)
                val_loss, val_dice = val["loss"], val["dice"]
                improved = val_dice > best_dice
                if improved:
                    best_dice, best_epoch = val_dice, last_epoch
                # Early stopping: only after `min_epochs`, if val Dice has not improved for `patience` epochs.
                stopped_early = (self.patience > 0 and last_epoch < epochs and last_epoch >= self.min_epochs
                                 and best_epoch > 0 and last_epoch - best_epoch >= self.patience)
            history.append({"epoch": last_epoch, "lr": lr, "train_loss": train["loss"],
                            "train_dice": train["dice"], "val_loss": val_loss, "val_dice": val_dice})
            checkpoint = {"epoch": last_epoch, "model": self.model.state_dict(),
                          "best_dice": best_dice, "best_epoch": best_epoch, "run_config": run_config or {}}
            if improved:
                self._atomic_save({**checkpoint, "val_dice": val_dice}, output_dir / "best.pt")
            self._atomic_save(checkpoint, output_dir / "last.pt")
            pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
            print(f"[{now_gmt7()}] epoch {last_epoch}/{epochs} | {time.time() - start:.1f}s | "
                  f"train_loss={train['loss']:.4f} | val_dice={val_dice:.4f} "
                  f"(best={best_dice:.4f}@{best_epoch})", flush=True)
            if stopped_early:
                print(f"[EARLY STOP] no val Dice gain for {last_epoch - best_epoch} epochs", flush=True)
                break
        summary = {"best_val_dice": best_dice, "best_epoch": best_epoch, "last_epoch": last_epoch,
                   "stopped_early": stopped_early, "run_config": run_config or {}}
        (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return pd.DataFrame(history)

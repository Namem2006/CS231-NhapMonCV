"""Prediction on a whole scan: sliding window, Gaussian stitching, sigmoid."""

import numpy as np
import torch
from monai.inferers import sliding_window_inference


def predict_logits(model, image, device, roi_size=(96, 96, 96), sw_batch_size=1, overlap=0.5,
                   stitch_on_device=False):
    """Move a roi_size window over the scan. Windows overlap by `overlap` (0.5 = 50%) and are merged
    with a Gaussian importance map, so the centre of a window counts more than its border (this
    removes seams). Returns logits of shape (1, 1, D, H, W)."""
    if image.ndim != 5 or image.shape[0] != 1:
        raise ValueError("Full-volume inference requires one case (1, C, D, H, W)")
    if not 0 <= overlap < 1 or sw_batch_size < 1:
        raise ValueError("Invalid sliding-window parameters")
    sw_device = torch.device(device)

    def run(inputs, output_device):
        return sliding_window_inference(
            inputs=inputs, roi_size=tuple(roi_size), sw_batch_size=sw_batch_size,
            predictor=lambda patches: model(patches.float()), overlap=overlap, mode="gaussian",
            sw_device=sw_device, device=output_device)

    if stitch_on_device and sw_device.type == "cuda":
        try:
            return run(image.to(sw_device, dtype=torch.float32, non_blocking=True), sw_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return run(image.cpu().float(), torch.device("cpu"))


def predict_probability(model, image, device, roi_size=(96, 96, 96), sw_batch_size=1, overlap=0.5,
                        stitch_on_device=False):
    """Probability map p in [0, 1] for every voxel, as a (D, H, W) float32 array."""
    logits = predict_logits(model, image, device, roi_size, sw_batch_size, overlap, stitch_on_device)
    return logits[0, 0].float().sigmoid().cpu().numpy().astype(np.float32)


def raw_mask(probability, threshold=0.5):
    """Raw mask (before post-processing): voxels with p >= threshold are tumour."""
    return np.asarray(probability) >= threshold

"""Training data: patch sampling and augmentation. Val/test keep the full scan.

Sampling   : a random 96x96x96 block per scan; with probability 0.5 it is placed so that it contains a
             tumour voxel, otherwise it is drawn anywhere (mostly background).
Augmentation (training only): flip each axis (p = 0.5), rotate 90 degrees (p = 0.3),
             scale intensity by a random factor within +-10% (p = 0.5).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.transforms import (Compose, MapTransform, RandFlipd, RandRotate90d,
                              RandScaleIntensityd, RandomizableTransform, SpatialPadd)

from .preprocessing import CONTRACT_VERSION

# Which of the two preprocessed channels the network receives (input ablation).
IP_CHANNELS = {"IP1": [0], "IP2": [1], "IP3": [0, 1]}


class LoadNPZd(MapTransform):
    """Read one preprocessed case and select the input channels."""

    def __init__(self, ip_mode, require_mask=True):
        super().__init__(["npz_path"])
        if ip_mode not in IP_CHANNELS:
            raise ValueError(f"Unknown ip_mode {ip_mode!r}")
        self.channels = IP_CHANNELS[ip_mode]
        self.require_mask = require_mask

    def __call__(self, item):
        result = dict(item)
        path = result.pop("npz_path")
        with np.load(path, allow_pickle=False) as data:
            if "contract_version" not in data or str(data["contract_version"]) != CONTRACT_VERSION:
                raise ValueError(f"{path}: regenerate this case with scripts/prepare_data.py")
            image = data["image"]
            if image.ndim != 4 or image.shape[0] != 2 or not np.isfinite(image).all():
                raise ValueError(f"{path}: expected a finite image (2, D, H, W)")
            result["image"] = torch.from_numpy(image[self.channels].astype(np.float32))
            if self.require_mask:
                mask = data["mask"]
                if mask.shape != (1, *image.shape[1:]) or not ((mask == 0) | (mask == 1)).all():
                    raise ValueError(f"{path}: mask must be binary and aligned with the image")
                result["mask"] = torch.from_numpy(mask.astype(np.float32))
        return result


class PrecomputeFgCoordsd(MapTransform):
    """Cache the tumour voxel coordinates once, instead of scanning ~20M voxels every epoch."""

    def __init__(self, label_key="mask"):
        super().__init__([label_key])
        self.label_key = label_key

    def __call__(self, item):
        result = dict(item)
        fg = torch.nonzero(result[self.label_key][0] > 0, as_tuple=False)
        result[f"{self.label_key}_fg_coords"] = fg.to(torch.int16)
        return result


class FastRandCropByPosNegLabeld(RandomizableTransform, MapTransform):
    """Patch sampling: with probability `pos` the patch is placed at random but must contain a randomly
    chosen tumour voxel (positive patch); otherwise it is placed uniformly at random."""

    def __init__(self, keys, label_key="mask", spatial_size=(96, 96, 96), pos=0.5, num_samples=1):
        RandomizableTransform.__init__(self, prob=1.0)
        MapTransform.__init__(self, keys)
        self.label_key = label_key
        self.spatial_size = tuple(int(s) for s in spatial_size)
        self.pos_prob = float(pos)
        self.num_samples = int(num_samples)
        self._fg_key = f"{label_key}_fg_coords"

    def __call__(self, item):
        shape = item[self.keys[0]].shape[1:]
        fg_coords = item.get(self._fg_key)
        has_fg = fg_coords is not None and fg_coords.numel() > 0
        patches = []
        for _ in range(self.num_samples):
            if has_fg and self.R.random() < self.pos_prob:
                center = fg_coords[int(self.R.randint(0, fg_coords.shape[0]))].tolist()
                starts = [int(self.R.randint(max(0, c - p + 1), min(dim - p, c) + 1))
                          for c, dim, p in zip(center, shape, self.spatial_size)]
            else:
                starts = [0 if dim == p else int(self.R.randint(0, dim - p + 1))
                          for dim, p in zip(shape, self.spatial_size)]
            z0, y0, x0 = starts
            z1, y1, x1 = z0 + self.spatial_size[0], y0 + self.spatial_size[1], x0 + self.spatial_size[2]
            patch = {k: v for k, v in item.items() if k != self._fg_key and k not in self.keys}
            for key in self.keys:
                patch[key] = item[key][:, z0:z1, y0:y1, x0:x1].contiguous().to(torch.float32)
            patches.append(patch)
        return patches


class MAMA_MIA_Dataset(CacheDataset):
    """One split of the MAMA-MIA table. Training draws patches; val/test return the full scan."""

    def __init__(self, metadata_csv, npz_dir, split="train", ip_mode="IP3",
                 patch_size=(96, 96, 96), augment=True, cache_rate=0.0, seed=42,
                 positive_patch_probability=0.5, patches_per_case=1):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        frame = pd.read_csv(metadata_csv)
        if frame.patient_id.duplicated().any() or not frame.split.isin(["train", "val", "test"]).all():
            raise ValueError("Metadata has duplicate patients or an invalid split")
        frame = frame.loc[frame.split == split].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No cases for split={split}")
        records = []
        for row in frame.to_dict("records"):
            path = Path(npz_dir) / f"{row['patient_id']}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            records.append({"patient_id": str(row["patient_id"]),
                           "dataset": str(row.get("dataset", "unknown")), "npz_path": str(path)})
        transforms = [LoadNPZd(ip_mode)]
        if split == "train":
            keys = ["image", "mask"]
            transforms += [
                SpatialPadd(keys, spatial_size=patch_size),
                PrecomputeFgCoordsd("mask"),
                FastRandCropByPosNegLabeld(keys, "mask", patch_size, positive_patch_probability,
                                           patches_per_case),
            ]
            if augment:
                transforms += [RandFlipd(keys, prob=0.5, spatial_axis=axis) for axis in range(3)]
                planes = next(((a, b) for a, b in [(0, 1), (0, 2), (1, 2)]
                               if patch_size[a] == patch_size[b]), None)
                if planes is not None:
                    transforms.append(RandRotate90d(keys, prob=0.3, spatial_axes=planes))
                transforms.append(RandScaleIntensityd(["image"], factors=0.1, prob=0.5))
        transform = Compose(transforms)
        transform.set_random_state(seed=seed)
        super().__init__(records, transform, cache_rate=cache_rate, num_workers=1,
                         progress=False, copy_cache=False)
        self.metadata = frame


def build_loaders(metadata_csv, npz_dir, ip_mode="IP3", batch_size=8, patch_size=(96, 96, 96),
                  num_workers=0, cache_rate=0.0, seed=42, positive_patch_probability=0.5,
                  patches_per_case=1):
    """Train loader (patches, shuffled) and val loader (full scans, one at a time)."""
    loaders = {}
    for split in ("train", "val"):
        dataset = MAMA_MIA_Dataset(metadata_csv, npz_dir, split, ip_mode, patch_size=patch_size,
                                   cache_rate=cache_rate, seed=seed,
                                   positive_patch_probability=positive_patch_probability,
                                   patches_per_case=patches_per_case)
        workers = num_workers if split == "train" else 0
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size if split == "train" else 1, shuffle=split == "train",
            num_workers=workers, pin_memory=torch.cuda.is_available() and split == "train",
            persistent_workers=workers > 0, collate_fn=list_data_collate,
            generator=torch.Generator().manual_seed(seed))
    return loaders

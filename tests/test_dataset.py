import numpy as np
import torch

from src.data.dataset import FastRandCropByPosNegLabeld, MAMA_MIA_Dataset, build_loaders


def test_half_of_the_patches_are_centred_on_the_tumour():
    mask = torch.zeros(1, 160, 160, 160)       # tiny tumour: a random background crop almost never hits it
    mask[0, 80:82, 80:82, 80:82] = 1
    item = {"image": torch.randn(2, 160, 160, 160), "mask": mask,
            "mask_fg_coords": torch.nonzero(mask[0] > 0).to(torch.int16)}
    crop = FastRandCropByPosNegLabeld(["image", "mask"], spatial_size=(32, 32, 32), pos=0.5, num_samples=1)
    crop.set_random_state(seed=0)
    hits = sum(float(crop(item)[0]["mask"].sum()) > 0 for _ in range(400))
    assert 0.42 < hits / 400 < 0.58        # ~50% of the patches contain the tumour


def test_patch_shape_augmentation_and_full_scan_for_val(synthetic_data):
    csv, npz = synthetic_data
    train = MAMA_MIA_Dataset(csv, npz, "train", "IP3", patch_size=(32, 32, 32))
    patch = train[0][0] if isinstance(train[0], list) else train[0]
    assert patch["image"].shape == (2, 32, 32, 32) and patch["mask"].shape == (1, 32, 32, 32)
    assert set(patch["mask"].unique().tolist()) <= {0.0, 1.0}
    val = MAMA_MIA_Dataset(csv, npz, "val", "IP3")
    assert val[0]["image"].shape == (2, 40, 40, 40)       # whole scan, no cropping


def test_input_channel_selection(synthetic_data):
    csv, npz = synthetic_data
    for ip, channels in (("IP1", 1), ("IP2", 1), ("IP3", 2)):
        assert MAMA_MIA_Dataset(csv, npz, "val", ip)[0]["image"].shape[0] == channels


def test_loader_batches_patches(synthetic_data):
    csv, npz = synthetic_data
    loaders = build_loaders(csv, npz, "IP3", batch_size=2, patch_size=(32, 32, 32))
    batch = next(iter(loaders["train"]))
    assert batch["image"].shape == (2, 2, 32, 32, 32) and batch["mask"].shape == (2, 1, 32, 32, 32)
    assert next(iter(loaders["val"]))["image"].shape == (1, 2, 40, 40, 40)

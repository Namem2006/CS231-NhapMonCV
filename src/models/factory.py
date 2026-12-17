"""Build one of the three segmentation networks. All take the same input and are trained from scratch."""

from src.data.dataset import IP_CHANNELS
from .attention_unet3d import SCBAttentionUNet3D
from .nnunet3d import NNUNet3D
from .swin_unetr3d import SCBSwinUNETR3D


def build_model(arch, ip_mode="IP3", config=None, patch_size=(96, 96, 96)):
    cfg = config or {}
    channels = len(IP_CHANNELS[ip_mode])
    key = arch.upper()
    if key == "M1":
        return NNUNet3D(channels, cfg.get("nnunet_features", (32, 64, 128, 256, 320, 320)))
    if key == "M2":
        return SCBAttentionUNet3D(channels, cfg.get("attention_channels", (32, 64, 128, 256, 320)))
    if key == "M3":
        return SCBSwinUNETR3D(channels, cfg.get("swin_feature_size", 48),
                              cfg.get("swin_use_checkpoint", True), patch_size)
    raise ValueError("arch must be M1, M2 or M3")


def validate_patch_size(arch, patch_size, config=None):
    """Patch sides must be divisible by the total down-sampling factor of the network."""
    cfg = config or {}
    stages = {"M1": len(cfg.get("nnunet_features", [32, 64, 128, 256, 320, 320])),
              "M2": len(cfg.get("attention_channels", [32, 64, 128, 256, 320]))}
    divisor = 32 if arch == "M3" else 2 ** (stages[arch] - 1)
    if len(patch_size) != 3 or any(n <= 0 or n % divisor for n in patch_size):
        raise ValueError(f"{arch} patch dimensions must be positive multiples of {divisor}")
    if all(n == divisor for n in patch_size):
        raise ValueError(f"{arch} needs more than one spatial voxel at the bottleneck")

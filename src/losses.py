"""Loss: L = L_Dice + L_BCE on logits.

L_Dice = 1 - (2 * sum(p*y) + eps) / (sum(p) + sum(y) + eps)       p = sigmoid(logit), y = expert mask
L_BCE  = -(1/N) * sum( y*log(p) + (1-y)*log(1-p) )                N = number of voxels
"""

import torch
from torch import nn
from torch.nn import functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        if target.ndim != 5 or target.shape[1] != 1 or logits.shape != target.shape:
            raise ValueError("logits and target must both be (B, 1, D, H, W)")
        # float32 reductions keep tiny foreground regions stable under bf16 autocast
        logits, target = logits.float(), target.float()
        prob = logits.sigmoid()
        dims = (2, 3, 4)
        dice = (2 * (prob * target).sum(dims) + self.smooth) / (
            prob.sum(dims) + target.sum(dims) + self.smooth)
        return (1 - dice).mean() + F.binary_cross_entropy_with_logits(logits, target)

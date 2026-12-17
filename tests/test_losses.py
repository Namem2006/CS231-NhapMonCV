import torch

from src.losses import DiceBCELoss


def manual(logits, target, eps=1e-5):
    p = logits.sigmoid()
    dice = (2 * (p * target).sum() + eps) / (p.sum() + target.sum() + eps)
    bce = -(target * p.log() + (1 - target) * (1 - p).log()).mean()
    return (1 - dice) + bce


def test_matches_the_formula():
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 6, 6, 6)
    target = (torch.rand(1, 1, 6, 6, 6) > 0.7).float()
    assert torch.isclose(DiceBCELoss()(logits, target), manual(logits, target), atol=1e-5)


def test_perfect_prediction_is_near_zero_and_wrong_one_is_large():
    target = torch.zeros(1, 1, 8, 8, 8)
    target[..., 2:5, 2:5, 2:5] = 1
    good = (target * 2 - 1) * 20
    assert DiceBCELoss()(good, target) < 1e-3
    assert DiceBCELoss()(-good, target) > 5


def test_empty_target_is_finite():
    """With no tumour the Dice term cannot be satisfied by any non-zero prediction, but must not blow up."""
    loss = DiceBCELoss()(torch.full((1, 1, 4, 4, 4), -10.0), torch.zeros(1, 1, 4, 4, 4))
    assert torch.isfinite(loss) and 0 < loss <= 1.01

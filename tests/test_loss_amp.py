"""DiceBCELoss must be numerically stable for float16 logits on large maps."""

import torch

from fibroid.losses import DiceBCELoss
from fibroid.suppress import soft_dice_bce_from_logits


def test_dice_bce_float16_matches_float32_large_map():
    torch.manual_seed(0)
    logits = torch.full((16, 1, 256, 256), 2.0)
    target = torch.ones(16, 1, 256, 256)
    criterion = DiceBCELoss()
    loss32 = criterion(logits.float(), target.float())
    loss16 = criterion(logits.half(), target.half())
    # Exact float32 reference from the reported overflow case is ~0.19, not ~1.13.
    assert torch.isfinite(loss16)
    assert abs(float(loss16) - float(loss32)) < 1e-3
    assert float(loss16) < 0.5


def test_scoring_loss_float16_stable():
    logits = torch.full((8, 1, 128, 128), 2.0).half()
    target = torch.ones(8, 1, 128, 128).half()
    loss = soft_dice_bce_from_logits(logits, target)
    assert torch.isfinite(loss)
    assert float(loss) < 0.5

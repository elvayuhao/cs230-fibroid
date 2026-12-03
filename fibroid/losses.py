import torch
import torch.nn.functional as F
from torch import nn


class DiceBCELoss(nn.Module):
    """Binary cross-entropy plus soft Dice loss, both computed from logits.

    Dice is taken over the whole batch rather than per slice, so slices with
    no fibroid do not produce a degenerate 0/0 term.

    Reductions for the Dice term are always performed in float32 so AMP/float16
    logits cannot overflow ``prob.sum()`` on large spatial maps (e.g. 16x1x256x256).
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        # BCE with logits is AMP-safe; keep it on the incoming dtype.
        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())
        prob = torch.sigmoid(logits.float())
        target_f = target.float()
        intersection = (prob * target_f).sum()
        dice = (2 * intersection + self.smooth) / (prob.sum() + target_f.sum() + self.smooth)
        return bce + 1 - dice

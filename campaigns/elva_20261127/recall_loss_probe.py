"""Isolated, unlaunched loss candidate; legacy training code remains unchanged.

Tversky with explicit FP/FN weights, added to the SAME BCE. No focal exponent,
sampling change, architecture change, or hidden optimizer/launch side effect.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

class BCETverskyLoss(nn.Module):
    def __init__(self, fn_weight=.7, smooth=.5):
        super().__init__()
        if not math.isfinite(fn_weight) or not 0<fn_weight<1 or not math.isfinite(smooth) or smooth<=0:
            raise ValueError('Finite positive smoothing and interior FN weight required')
        self.fn_weight=float(fn_weight); self.fp_weight=1-float(fn_weight); self.smooth=float(smooth)

    def forward(self,logits,target):
        if logits.shape!=target.shape:raise ValueError('Identical prediction/target grid required')
        if not torch.isfinite(logits).all() or not torch.isfinite(target).all() or ((target<0)|(target>1)).any():
            raise ValueError('Finite logits and [0,1] targets required')
        p=logits.float().sigmoid();y=target.float()
        tp=(p*y).sum();fp=(p*(1-y)).sum();fn=((1-p)*y).sum()
        index=(tp+self.smooth)/(tp+self.fp_weight*fp+self.fn_weight*fn+self.smooth)
        return F.binary_cross_entropy_with_logits(logits.float(),y)+1-index

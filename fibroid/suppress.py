"""Training-time bottleneck feature suppression (Elva extension; opt-in).

Modes
-----
none        No suppression (baseline behavior).
random      Drop a fixed fraction of bottleneck channels (batch-shared mask).
importance  RSC-inspired: score channels by |feature * gradient|, drop the
            highest-scoring fraction. Selection mask is detached.

Mask granularity
----------------
Both random and importance use a single channel mask shared across the batch
so they are matched controls (same number of dropped channels, same shape).

Importance scoring path (deterministic side-effect free)
--------------------------------------------------------
The scoring decode must NOT update BatchNorm running stats or inject DropBlock
/ Dropout randomness. Procedure:

1. Require ``model.training`` (callers must not suppress under ``model.eval()``).
2. Temporarily switch the model to ``eval()`` for the scoring decode only.
3. Score on a detached bottleneck copy with ``create_graph=False``.
4. Restore the previous train/eval mode.
5. Apply the detached mask to the live features; the subsequent training decode
   performs the single intended BN update for that optimizer step.

These are research heuristics for a matched A/B/C pilot, not Kuba's
unpublished importance_hardship / slice_hardship implementations.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SUPPRESS_MODES = ("none", "random", "importance")


def soft_dice_bce_from_logits(logits, target, smooth=1.0):
    """Scoring-path loss; float32 reductions match ``DiceBCELoss`` (AMP-safe)."""
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())
    prob = torch.sigmoid(logits.float())
    target_f = target.float()
    intersection = (prob * target_f).sum()
    dice = (2 * intersection + smooth) / (prob.sum() + target_f.sum() + smooth)
    return bce + 1 - dice


def bn_num_batches_tracked(module: torch.nn.Module) -> dict[str, int]:
    """Snapshot BatchNorm num_batches_tracked counters (for unit tests)."""
    out = {}
    for name, child in module.named_modules():
        if isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
            out[name] = int(child.num_batches_tracked.item())
    return out


class BottleneckSuppressor:
    """Callable applied to bottleneck feature maps during training only."""

    def __init__(self, mode: str = "none", ratio: float = 0.25):
        if mode not in SUPPRESS_MODES:
            raise ValueError(f"unknown suppress mode {mode!r}")
        self.mode = mode
        self.ratio = float(ratio)
        self.current_target = None
        self.last_stats = {"mode": mode, "ratio": self.ratio, "dropped": 0}

    def set_target(self, target):
        self.current_target = target

    def channel_mask(self, channels: int, device, *, scores: torch.Tensor | None = None) -> torch.Tensor:
        """Return shape (1, C, 1, 1) keep-mask shared across the batch."""
        n_drop = int(round(self.ratio * channels))
        keep = torch.ones(channels, device=device)
        if n_drop <= 0 or n_drop >= channels:
            return keep.view(1, channels, 1, 1), 0
        if scores is None:
            idx = torch.randperm(channels, device=device)[:n_drop]
        else:
            idx = torch.topk(scores, n_drop).indices
        keep[idx] = 0
        return keep.view(1, channels, 1, 1), n_drop

    def apply(self, model, features: torch.Tensor, skips) -> torch.Tensor:
        """Apply suppression. Must be called only when ``model.training`` is True."""
        if self.mode == "none":
            self.last_stats = {"mode": "none", "ratio": self.ratio, "dropped": 0}
            return features
        if not model.training:
            # Explicit training gate: eval parity must hold even if suppress_fn is passed.
            self.last_stats = {"mode": self.mode, "ratio": self.ratio, "dropped": 0, "skipped": "eval"}
            return features
        if not torch.is_grad_enabled():
            self.last_stats = {"mode": self.mode, "ratio": self.ratio, "dropped": 0, "skipped": "no_grad"}
            return features

        channels = features.shape[1]
        if self.mode == "random":
            mask, n_drop = self.channel_mask(channels, features.device)
            self.last_stats = {"mode": "random", "ratio": self.ratio, "dropped": n_drop, "granularity": "batch"}
            return features * mask

        if self.current_target is None:
            raise RuntimeError("importance suppression requires set_target()")

        # Deterministic scoring path: eval freezes BN buffers and DropBlock/Dropout.
        was_training = model.training
        model.eval()
        try:
            feat = features.detach().requires_grad_(True)

            def logits_fn(f):
                return model.decode_from_bottleneck(f, skips)

            with torch.enable_grad():
                logits = logits_fn(feat)
                loss = soft_dice_bce_from_logits(logits, self.current_target)
                (grad,) = torch.autograd.grad(loss, feat, retain_graph=False, create_graph=False)
            score = (feat.detach() * grad.detach()).abs().mean(dim=(0, 2, 3))
            n_drop = int(round(self.ratio * channels))
            if n_drop <= 0 or n_drop >= channels:
                mask = torch.ones(1, channels, 1, 1, device=features.device)
                drop_idx = score.new_empty(0, dtype=torch.long)
                n_drop = 0
            else:
                drop_idx = torch.topk(score, n_drop).indices
                keep = torch.ones(channels, device=features.device)
                keep[drop_idx] = 0
                mask = keep.view(1, channels, 1, 1)
            self.last_stats = {
                "mode": "importance",
                "ratio": self.ratio,
                "dropped": n_drop,
                "granularity": "batch",
                "top_score": float(score.max().item()),
                "drop_score_mean": float(score[drop_idx].mean().item()) if n_drop else 0.0,
            }
        finally:
            if was_training:
                model.train()

        return features * mask.detach()

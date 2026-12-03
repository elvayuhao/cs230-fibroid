"""Channel-RSC-inspired binary-segmentation adaptation (Stage 2).

Explicitly NOT an exact reproduction of Huang et al. ECCV 2020 RSC
(https://arxiv.org/html/2007.02454v1 §3.3; https://github.com/DeLightCMU/RSC).

CLI / identity arms are ``control`` / ``random5`` / ``rsc5``. The suppressor
internal mode for control is ``none`` via ``arm_to_suppressor_mode``.

Adaptations for this dense MRI segmentation pilot
-------------------------------------------------
- Correct-class score is class-balanced over present foreground/background
  voxels from signed logits (mean(z|y=1) and mean(-z|y=0)).
- Channel masks are per-example; mute highest **signed** spatial-mean gradients.
- Batch gate selects floor(0.5*B) images with a dedicated mask RNG indexed by
  seed/epoch/batch (paper batch-percentage variant). NOT the released
  probability-drop sample gate.
- Scoring restores every original module training flag exactly; validates finite
  logits/scores/gradients before topk; preserves pre-existing parameter .grad.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import torch
from torch import nn

RSC_ARMS = ("control", "random5", "rsc5")
SUPPRESSOR_MODES = ("none", "random5", "rsc5")
ARM_TO_MODE = {"control": "none", "random5": "random5", "rsc5": "rsc5"}
# Back-compat alias used by older call sites / docs.
RSC_MODES = SUPPRESSOR_MODES

CHANNEL_DROP_RATIO = 0.05
BATCH_GATE_FRACTION = 0.5

MASK_STREAM_DEFINITION = {
    "score_type": "signed_correct_class_logit_mean_present_classes",
    "mask_granularity": "per_example",
    "batch_gate": "floor(0.5*B)_shared_random_indices",
    "paper_gate_omitted": "probability_drop_sample_gate",
    "label": "channel_RSC_inspired_binary_segmentation_adaptation",
    "channel_ratio": CHANNEL_DROP_RATIO,
    "batch_gate_fraction": BATCH_GATE_FRACTION,
}


def arm_to_suppressor_mode(arm: str) -> str:
    if arm not in ARM_TO_MODE:
        raise ValueError(f"unknown arm {arm!r}; choose from {RSC_ARMS}")
    return ARM_TO_MODE[arm]


def n_drop_channels(channels: int, ratio: float = CHANNEL_DROP_RATIO) -> int:
    return int(round(ratio * channels))


def n_gated_examples(batch_size: int, fraction: float = BATCH_GATE_FRACTION) -> int:
    return int(math.floor(fraction * batch_size))


def stable_mask_seed(base_seed: int, epoch: int, batch_idx: int, salt: str) -> int:
    """Deterministic 31-bit seed so mask draws never touch data/augment RNG."""
    payload = f"{base_seed}|{epoch}|{batch_idx}|{salt}".encode()
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def make_generator(base_seed: int, epoch: int, batch_idx: int, salt: str) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(stable_mask_seed(base_seed, epoch, batch_idx, salt))
    return gen


def select_gated_indices(
    batch_size: int,
    *,
    base_seed: int,
    epoch: int,
    batch_idx: int,
    fraction: float = BATCH_GATE_FRACTION,
) -> torch.Tensor:
    """Return sorted indices of examples that receive masking (shared across arms)."""
    n = n_gated_examples(batch_size, fraction)
    if n <= 0:
        return torch.zeros(0, dtype=torch.long)
    gen = make_generator(base_seed, epoch, batch_idx, "batch_gate")
    perm = torch.randperm(batch_size, generator=gen)
    return perm[:n].sort().values


def gate_indices_hash(indices: torch.Tensor) -> str:
    payload = ",".join(str(int(i)) for i in indices.detach().cpu().tolist())
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def correct_class_score(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-example dense correct-class score S_i (adaptation for binary seg)."""
    if logits.shape != targets.shape:
        raise ValueError(f"logits/targets shape mismatch: {tuple(logits.shape)} vs {tuple(targets.shape)}")
    flat_logits = logits.reshape(logits.shape[0], -1)
    flat_targets = targets.reshape(targets.shape[0], -1) > 0.5
    scores = []
    for i in range(flat_logits.shape[0]):
        z = flat_logits[i]
        y = flat_targets[i]
        terms = []
        if bool(y.any()):
            terms.append(z[y].mean())
        if bool((~y).any()):
            terms.append((-z[~y]).mean())
        if not terms:
            scores.append(z.new_zeros(()))
        else:
            scores.append(torch.stack(terms).mean())
    return torch.stack(scores)


def per_example_channel_keep_mask(
    channels: int,
    drop_indices_per_example: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    batch = len(drop_indices_per_example)
    keep = torch.ones(batch, channels, 1, 1, device=device)
    for i, idx in enumerate(drop_indices_per_example):
        if idx.numel():
            keep[i, idx, 0, 0] = 0
    return keep


def snapshot_module_training_flags(model: nn.Module) -> dict[str, bool]:
    return {name: mod.training for name, mod in model.named_modules()}


def restore_module_training_flags(model: nn.Module, flags: dict[str, bool]) -> None:
    named = dict(model.named_modules())
    if set(named) != set(flags):
        raise RuntimeError("module training-flag snapshot key mismatch on restore")
    for name, mod in named.items():
        mod.train(flags[name])


def _snapshot_param_grads(model: nn.Module) -> dict[int, torch.Tensor | None]:
    out = {}
    for p in model.parameters():
        out[id(p)] = None if p.grad is None else p.grad.detach().cpu().clone()
    return out


def _assert_param_grads_unchanged(model: nn.Module, before: dict[int, torch.Tensor | None]) -> None:
    for p in model.parameters():
        prev = before[id(p)]
        cur = p.grad
        if prev is None and cur is None:
            continue
        if prev is None or cur is None:
            raise RuntimeError("rsc scoring changed parameter .grad presence")
        if not torch.equal(prev, cur.detach().cpu()):
            raise RuntimeError("rsc scoring mutated existing parameter .grad")


class ChannelRSCSuppressor:
    """Per-example channel mute with shared batch gate and dedicated mask RNG."""

    def __init__(
        self,
        mode: str,
        *,
        mask_seed: int,
        channel_ratio: float = CHANNEL_DROP_RATIO,
        batch_gate_fraction: float = BATCH_GATE_FRACTION,
    ):
        if mode not in SUPPRESSOR_MODES:
            raise ValueError(f"unknown suppressor mode {mode!r}; choose from {SUPPRESSOR_MODES}")
        self.mode = mode
        self.mask_seed = int(mask_seed)
        self.channel_ratio = float(channel_ratio)
        self.batch_gate_fraction = float(batch_gate_fraction)
        self.epoch = 1
        self.batch_idx = 0
        self.current_target = None
        self.last_stats: dict[str, Any] = {"mode": mode, "dropped": 0}
        self.last_gate_hash: str | None = None

    @classmethod
    def from_arm(cls, arm: str, *, mask_seed: int, **kwargs) -> "ChannelRSCSuppressor":
        return cls(arm_to_suppressor_mode(arm), mask_seed=mask_seed, **kwargs)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.batch_idx = 0

    def set_target(self, target: torch.Tensor) -> None:
        self.current_target = target

    def definition(self) -> dict[str, Any]:
        return {
            **MASK_STREAM_DEFINITION,
            "mode": self.mode,
            "channel_ratio": self.channel_ratio,
            "batch_gate_fraction": self.batch_gate_fraction,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "mask_seed": self.mask_seed,
            "channel_ratio": self.channel_ratio,
            "batch_gate_fraction": self.batch_gate_fraction,
            "epoch": self.epoch,
            "batch_idx": self.batch_idx,
            "definition": self.definition(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("mode") != self.mode:
            raise RuntimeError(f"mask stream mode mismatch: {state.get('mode')} != {self.mode}")
        if int(state.get("mask_seed", -1)) != self.mask_seed:
            raise RuntimeError("mask stream seed mismatch")
        if abs(float(state.get("channel_ratio", -1)) - self.channel_ratio) > 1e-12:
            raise RuntimeError("mask stream channel_ratio mismatch")
        if abs(float(state.get("batch_gate_fraction", -1)) - self.batch_gate_fraction) > 1e-12:
            raise RuntimeError("mask stream batch_gate_fraction mismatch")
        expected_def = self.definition()
        got_def = state.get("definition") or {}
        for key in (
            "score_type",
            "mask_granularity",
            "batch_gate",
            "paper_gate_omitted",
            "label",
            "channel_ratio",
            "batch_gate_fraction",
            "mode",
        ):
            if got_def.get(key) != expected_def.get(key):
                raise RuntimeError(f"mask stream definition mismatch at {key}: {got_def.get(key)!r}")
        self.epoch = int(state["epoch"])
        self.batch_idx = int(state["batch_idx"])

    def _drop_count(self, channels: int) -> int:
        return n_drop_channels(channels, self.channel_ratio)

    def apply(self, model: nn.Module, features: torch.Tensor, skips) -> torch.Tensor:
        if self.mode == "none":
            self.last_stats = {
                "mode": "none",
                "dropped": 0,
                "n_gated": 0,
                "realized_channel_fraction": 0.0,
                "realized_example_fraction": 0.0,
                "gate_hash": None,
            }
            self.last_gate_hash = None
            self.batch_idx += 1
            return features
        if not model.training:
            self.last_stats = {"mode": self.mode, "dropped": 0, "skipped": "eval"}
            return features
        if not torch.is_grad_enabled():
            self.last_stats = {"mode": self.mode, "dropped": 0, "skipped": "no_grad"}
            return features

        batch, channels = features.shape[0], features.shape[1]
        n_drop = self._drop_count(channels)
        gated = select_gated_indices(
            batch,
            base_seed=self.mask_seed,
            epoch=self.epoch,
            batch_idx=self.batch_idx,
            fraction=self.batch_gate_fraction,
        )
        self.last_gate_hash = gate_indices_hash(gated)
        drop_lists: list[torch.Tensor] = [features.new_empty(0, dtype=torch.long) for _ in range(batch)]

        if n_drop > 0 and gated.numel() > 0:
            if self.mode == "random5":
                gen = make_generator(self.mask_seed, self.epoch, self.batch_idx, "channel_random")
                for i in gated.tolist():
                    drop_lists[i] = torch.randperm(channels, generator=gen)[:n_drop].to(features.device)
            elif self.mode == "rsc5":
                if self.current_target is None:
                    raise RuntimeError("rsc5 requires set_target()")
                drop_lists = self._rsc_drop_indices(model, features, skips, gated, n_drop)
            else:
                raise RuntimeError(f"unhandled mode {self.mode}")

        mask = per_example_channel_keep_mask(channels, drop_lists, features.device)
        n_muted_examples = int(gated.numel())
        realized_channel = (n_drop / channels) if channels else 0.0
        realized_example = n_muted_examples / batch if batch else 0.0
        self.last_stats = {
            "mode": self.mode,
            "dropped": n_drop,
            "n_gated": n_muted_examples,
            "gated_indices": gated.detach().cpu().tolist(),
            "gate_hash": self.last_gate_hash,
            "realized_channel_fraction": realized_channel,
            "realized_example_fraction": realized_example,
            "granularity": "per_example",
            "batch_gate": "floor_half_batch_shared",
            "adaptation_label": "channel_RSC_inspired_binary_segmentation_adaptation",
        }
        self.batch_idx += 1
        return features * mask.detach()

    def _rsc_drop_indices(
        self,
        model: nn.Module,
        features: torch.Tensor,
        skips,
        gated: torch.Tensor,
        n_drop: int,
    ) -> list[torch.Tensor]:
        """Signed correct-class gradient channel ranks; mute top channels on gated rows."""
        flags = snapshot_module_training_flags(model)
        grads_before = _snapshot_param_grads(model)
        batch = features.shape[0]
        drop_lists: list[torch.Tensor] = [features.new_empty(0, dtype=torch.long) for _ in range(batch)]
        try:
            model.eval()
            feat = features.detach().requires_grad_(True)
            skips_det = [s.detach() for s in skips]
            with torch.enable_grad():
                logits = model.decode_from_bottleneck(feat, skips_det)
                if not torch.isfinite(logits).all():
                    raise RuntimeError("non-finite logits during rsc scoring")
                scores = correct_class_score(logits, self.current_target)
                if not torch.isfinite(scores).all():
                    raise RuntimeError("non-finite correct-class scores during rsc scoring")
                (grad,) = torch.autograd.grad(
                    scores.sum(),
                    feat,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=False,
                )
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError("non-finite bottleneck gradients during rsc scoring")
            channel_scores = grad.detach().mean(dim=(2, 3))
            if not torch.isfinite(channel_scores).all():
                raise RuntimeError("non-finite channel scores before topk")
            for i in gated.tolist():
                drop_lists[i] = torch.topk(channel_scores[i], n_drop).indices
            _assert_param_grads_unchanged(model, grads_before)
        finally:
            restore_module_training_flags(model, flags)
        return drop_lists

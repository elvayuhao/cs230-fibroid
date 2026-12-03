"""Bottleneck feature / RSC ranking diagnostics for Stage-3A (eval-only, no optimizer)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from .frozen_bn import FrozenBNRunningStats, snapshot_bn_running_buffers
from .rsc_suppress import (
    ChannelRSCSuppressor,
    correct_class_score,
    n_drop_channels,
    restore_module_training_flags,
    snapshot_module_training_flags,
)
from .train import soft_batch_dice

SENSITIVITY_EPS = 1e-6


def capture_torch_rng():
    return torch.get_rng_state()


def capture_numpy_rng():
    return np.random.get_state()


def restore_torch_rng(state) -> None:
    torch.set_rng_state(state)


def restore_numpy_rng(state) -> None:
    np.random.set_state(state)


def snapshot_param_values(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def snapshot_param_grads(model: nn.Module) -> dict[int, torch.Tensor | None]:
    return {id(p): (None if p.grad is None else p.grad.detach().cpu().clone()) for p in model.parameters()}


def assert_params_unchanged(model: nn.Module, before: dict[str, torch.Tensor], label: str) -> None:
    for name, p in model.named_parameters():
        if not torch.equal(before[name], p.detach().cpu()):
            raise RuntimeError(f"{label}: parameter mutated: {name}")


def assert_grads_unchanged(model: nn.Module, before: dict[int, torch.Tensor | None], label: str) -> None:
    for p in model.parameters():
        prev = before[id(p)]
        cur = p.grad
        if prev is None and cur is None:
            continue
        if prev is None or cur is None or not torch.equal(prev, cur.detach().cpu()):
            raise RuntimeError(f"{label}: parameter .grad mutated")


def assert_bn_unchanged(model: nn.Module, before: dict[str, torch.Tensor], label: str) -> None:
    after = snapshot_bn_running_buffers(model)
    if after.keys() != before.keys():
        raise RuntimeError(f"{label}: BN buffer key mismatch")
    for name in before:
        if not torch.equal(before[name], after[name]):
            raise RuntimeError(f"{label}: BN buffer mutated: {name}")


def encode_unet(model: nn.Module, image: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run encoder only; returns bottleneck features and skip list (same as UNet.forward)."""
    skips = []
    x = image
    for encoder in model.encoders[:-1]:
        x = encoder(x)
        skips.append(x)
        x = model.pool(x)
    x = model.encoders[-1](x)
    return x, skips


def recomposed_forward_parity(model: nn.Module, image: torch.Tensor, atol: float = 0.0) -> torch.Tensor:
    """Assert decode(encode(x)) == model(x); restore caller module modes exactly."""
    flags = snapshot_module_training_flags(model)
    params_before = snapshot_param_values(model)
    grads_before = snapshot_param_grads(model)
    bn_before = snapshot_bn_running_buffers(model)
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    try:
        model.eval()
        with torch.no_grad():
            clean = model(image)
            bottleneck, skips = encode_unet(model, image)
            recomposed = model.decode_from_bottleneck(bottleneck, skips)
        if not torch.equal(clean, recomposed) and not torch.allclose(clean, recomposed, atol=atol, rtol=0.0):
            raise RuntimeError("recomposed forward parity failed")
        return clean.detach()
    finally:
        restore_module_training_flags(model, flags)
        assert_params_unchanged(model, params_before, "recomposed_forward")
        assert_grads_unchanged(model, grads_before, "recomposed_forward")
        assert_bn_unchanged(model, bn_before, "recomposed_forward")
        restore_torch_rng(rng_t)
        restore_numpy_rng(rng_n)


def signed_rsc_channel_ranks(
    model: nn.Module,
    image: torch.Tensor,
    target: torch.Tensor,
    *,
    n_drop: int | None = None,
) -> dict[str, Any]:
    """Signed spatial-mean correct-class bottleneck gradient ranks (Stage-2 RSC parity).

    Snapshots module flags **before** eval so mixed caller modes are restored.
    Only ``autograd.grad`` on a detached bottleneck — no parameter backward.
    """
    if image.ndim != 4 or target.ndim != 4:
        raise ValueError("image/target must be NCHW")
    if image.shape != target.shape:
        raise ValueError(f"image/target shape mismatch: {tuple(image.shape)} vs {tuple(target.shape)}")
    flags = snapshot_module_training_flags(model)
    grads_before = snapshot_param_grads(model)
    params_before = snapshot_param_values(model)
    bn_before = snapshot_bn_running_buffers(model)
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    try:
        model.eval()
        with torch.no_grad():
            bottleneck, skips = encode_unet(model, image)
        channels = bottleneck.shape[1]
        k = n_drop_channels(channels) if n_drop is None else int(n_drop)
        feat = bottleneck.detach().requires_grad_(True)
        skips_det = [s.detach() for s in skips]
        with torch.enable_grad():
            logits = model.decode_from_bottleneck(feat, skips_det)
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite logits during RSC ranking")
            scores = correct_class_score(logits, target)
            if not torch.isfinite(scores).all():
                raise RuntimeError("non-finite scores during RSC ranking")
            (grad,) = torch.autograd.grad(
                scores.sum(),
                feat,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError("non-finite bottleneck grad during RSC ranking")
        channel_scores = grad.detach().mean(dim=(2, 3))
        if not torch.isfinite(channel_scores).all():
            raise RuntimeError("non-finite channel scores during RSC ranking")
        drop_indices = [torch.topk(channel_scores[i], k).indices.detach().cpu() for i in range(channel_scores.shape[0])]
        assert_grads_unchanged(model, grads_before, "signed_rsc_channel_ranks")
        assert_params_unchanged(model, params_before, "signed_rsc_channel_ranks")
        assert_bn_unchanged(model, bn_before, "signed_rsc_channel_ranks")
        return {
            "channel_scores": channel_scores.detach().cpu(),
            "drop_indices": drop_indices,
            "n_drop": k,
            "logits": logits.detach().cpu(),
            "scores": scores.detach().cpu(),
            "bottleneck": bottleneck.detach().cpu(),
            "skips": [s.detach().cpu() for s in skips],
        }
    finally:
        restore_module_training_flags(model, flags)
        restore_torch_rng(rng_t)
        restore_numpy_rng(rng_n)


def stage2_rsc_drop_indices_parity(
    model: nn.Module,
    image: torch.Tensor,
    target: torch.Tensor,
    *,
    mask_seed: int = 0,
) -> torch.Tensor:
    """Stage-2 suppressor ranking via encode(eval) + ``_rsc_drop_indices`` with gate [0]."""
    if image.ndim != 4 or target.ndim != 4:
        raise ValueError("image/target must be NCHW")
    flags = snapshot_module_training_flags(model)
    grads_before = snapshot_param_grads(model)
    params_before = snapshot_param_values(model)
    bn_before = snapshot_bn_running_buffers(model)
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    suppressor = ChannelRSCSuppressor("rsc5", mask_seed=mask_seed)
    suppressor.set_epoch(1)
    suppressor.set_target(target)
    try:
        model.eval()
        with torch.no_grad():
            bottleneck, skips = encode_unet(model, image)
        gated = torch.tensor([0], dtype=torch.long)
        n_drop = n_drop_channels(bottleneck.shape[1])
        drop_lists = suppressor._rsc_drop_indices(model, bottleneck, skips, gated, n_drop)
        assert_grads_unchanged(model, grads_before, "stage2_rsc_drop_indices_parity")
        assert_params_unchanged(model, params_before, "stage2_rsc_drop_indices_parity")
        assert_bn_unchanged(model, bn_before, "stage2_rsc_drop_indices_parity")
        return drop_lists[0].detach().cpu()
    finally:
        restore_module_training_flags(model, flags)
        restore_torch_rng(rng_t)
        restore_numpy_rng(rng_n)


def channel_sensitivity(
    bottleneck_original: torch.Tensor | np.ndarray,
    bottleneck_edited: torch.Tensor | np.ndarray,
    *,
    eps: float = SENSITIVITY_EPS,
) -> dict[str, Any]:
    """Per-channel mean |Δ| / (mean |orig| + eps); flag near-zero denominators."""
    a = torch.as_tensor(bottleneck_original, dtype=torch.float32)
    b = torch.as_tensor(bottleneck_edited, dtype=torch.float32)
    if a.ndim != 4 or b.ndim != 4:
        raise ValueError(f"bottlenecks must be NCHW; got {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.shape != b.shape:
        raise ValueError(f"bottleneck shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise RuntimeError("non-finite bottleneck in channel_sensitivity")
    raw_diff = (b - a).abs().mean(dim=(0, 2, 3))
    denom = a.abs().mean(dim=(0, 2, 3)) + eps
    if not torch.isfinite(raw_diff).all() or not torch.isfinite(denom).all():
        raise RuntimeError("non-finite sensitivity aggregates")
    near_zero = denom <= (eps * 2)
    normalized = raw_diff / denom
    if not torch.isfinite(normalized).all():
        raise RuntimeError("non-finite normalized sensitivity")
    return {
        "raw_abs_diff": raw_diff.detach().cpu().numpy(),
        "denom": denom.detach().cpu().numpy(),
        "normalized": normalized.detach().cpu().numpy(),
        "near_zero_denom": near_zero.detach().cpu().numpy().astype(bool),
        "eps": eps,
    }


def lesion_minus_sham_contrast(
    lesion_sensitivity: np.ndarray,
    sham_sensitivities: list[np.ndarray],
) -> np.ndarray:
    lesion = np.asarray(lesion_sensitivity, dtype=np.float64)
    if lesion.ndim != 1:
        raise ValueError(f"lesion sensitivity must be 1D; got shape {lesion.shape}")
    if not sham_sensitivities:
        raise ValueError("sham_sensitivities must be non-empty")
    stacked = np.stack([np.asarray(s, dtype=np.float64) for s in sham_sensitivities], axis=0)
    if stacked.ndim != 2 or stacked.shape[1] != lesion.shape[0]:
        raise ValueError(f"sham/lesion sensitivity shape mismatch: {stacked.shape} vs {lesion.shape}")
    if not np.isfinite(lesion).all() or not np.isfinite(stacked).all():
        raise RuntimeError("non-finite values in lesion_minus_sham_contrast")
    out = lesion - np.median(stacked, axis=0)
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite contrast")
    return out


def overlap_fraction(selected: set[int] | list[int], reference: set[int] | list[int], k: int) -> float:
    """|intersection| / k (not enrichment)."""
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(selected) & set(reference)) / float(k)


def enrichment_vs_chance(selected: set[int] | list[int], reference: set[int] | list[int], k: int, n_channels: int) -> float:
    """overlap / E[overlap] with E = k*k/C under uniform draws without replacement approx."""
    if k <= 0 or n_channels <= 0:
        raise ValueError("k and n_channels must be positive")
    expected = (k * k) / float(n_channels)
    return len(set(selected) & set(reference)) / expected


def mask_bottleneck_channels(
    bottleneck: torch.Tensor,
    drop_indices: torch.Tensor | list[int],
) -> torch.Tensor:
    out = bottleneck.clone()
    idx = torch.as_tensor(drop_indices, device=out.device, dtype=torch.long)
    if idx.ndim == 0:
        idx = idx.unsqueeze(0)
    out[:, idx, :, :] = 0
    return out


def original_image_channel_ablation(
    model: nn.Module,
    image: torch.Tensor,
    target: torch.Tensor,
    *,
    rsc_drop_indices: torch.Tensor,
    random_masks: list[torch.Tensor],
) -> dict[str, Any]:
    """Clean vs RSC13 vs fixed random13 bottleneck ablations on ORIGINAL image/target.

    ``target`` must be the full-slice myoma mask (all lesions), matching Stage-2 scoring.
    """
    flags = snapshot_module_training_flags(model)
    grads_before = snapshot_param_grads(model)
    params_before = snapshot_param_values(model)
    bn_before = snapshot_bn_running_buffers(model)
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    try:
        model.eval()
        FrozenBNRunningStats(model).enforce(model)
        with torch.no_grad():
            bottleneck, skips = encode_unet(model, image)
            clean_logits = model.decode_from_bottleneck(bottleneck, skips)
            if not torch.isfinite(clean_logits).all():
                raise RuntimeError("non-finite clean logits in ablation")
            clean_score = correct_class_score(clean_logits, target)
            clean_dice = soft_batch_dice(clean_logits, target)
            fg = target > 0.5
            clean_fg_logit = float(clean_logits[fg].mean().item()) if bool(fg.any()) else None

            def _one(drop_idx, label: str) -> dict[str, Any]:
                muted = mask_bottleneck_channels(bottleneck, drop_idx)
                logits = model.decode_from_bottleneck(muted, skips)
                if not torch.isfinite(logits).all():
                    raise RuntimeError(f"non-finite logits in ablation {label}")
                score = correct_class_score(logits, target)
                dice = soft_batch_dice(logits, target)
                fg_logit = float(logits[fg].mean().item()) if bool(fg.any()) else None
                return {
                    "label": label,
                    "drop_indices": torch.as_tensor(drop_idx).detach().cpu().tolist(),
                    "fg_mean_logit": fg_logit,
                    "fg_mean_logit_delta": (
                        None if fg_logit is None or clean_fg_logit is None else fg_logit - clean_fg_logit
                    ),
                    "score": float(score.mean().item()),
                    "score_delta": float(score.mean().item() - clean_score.mean().item()),
                    "soft_dice": float(dice),
                    "soft_dice_delta": float(dice - clean_dice),
                }

            records = [_one(rsc_drop_indices, "rsc13")]
            for i, rnd in enumerate(random_masks):
                records.append(_one(rnd, f"random13_{i}"))
        assert_grads_unchanged(model, grads_before, "original_image_channel_ablation")
        assert_params_unchanged(model, params_before, "original_image_channel_ablation")
        assert_bn_unchanged(model, bn_before, "original_image_channel_ablation")
        return {
            "clean_fg_mean_logit": clean_fg_logit,
            "clean_score": float(clean_score.mean().item()),
            "clean_soft_dice": float(clean_dice),
            "ablations": records,
            "caveat": "bottleneck-only; U-Net skips can bypass muted channels",
        }
    finally:
        restore_module_training_flags(model, flags)
        restore_torch_rng(rng_t)
        restore_numpy_rng(rng_n)


def fixed_random_channel_masks(
    n_channels: int,
    n_drop: int,
    *,
    seed: int,
    n_masks: int = 3,
) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return [torch.randperm(n_channels, generator=gen)[:n_drop] for _ in range(n_masks)]

"""Stage-3A local training-only perturbation/feature audit runner.

Outputs go under ``.../stage3_qc_v1/audit/`` (never into the cache parent).
No optimizer, no retraining, no validation/test pixel loading, no Modal launch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import MYOMA
from .experiment import SOURCE_COMMIT_DEFAULT, atomic_write_json, dirty_diff_hash, file_sha256, git_commit
from .frozen_bn import FrozenBNRunningStats, snapshot_bn_running_buffers
from .model import UNet
from .qc_edits import (
    EDIT_METHODS,
    HARMONIC_ITERS,
    MIN_RING_PIXELS,
    RING_RADIUS,
    apply_edit,
    assert_outside_mask_preserved,
)
from .qc_features import (
    capture_numpy_rng,
    capture_torch_rng,
    channel_sensitivity,
    encode_unet,
    enrichment_vs_chance,
    fixed_random_channel_masks,
    lesion_minus_sham_contrast,
    original_image_channel_ablation,
    overlap_fraction,
    recomposed_forward_parity,
    restore_numpy_rng,
    restore_torch_rng,
    signed_rsc_channel_ranks,
    snapshot_param_grads,
    snapshot_param_values,
    stage2_rsc_drop_indices_parity,
)
from .qc_selection import (
    EXPECTED_FOLDS_SHA256,
    EXPECTED_SPLIT_HASH,
    MAX_ELIGIBLE,
    MAX_INSPECT,
    MIN_ELIGIBLE,
    N_SHAMS,
    QC_SEED,
    SHAM_MYOMA_CLEARANCE,
    select_qc_cases,
)
from .rsc_suppress import CHANNEL_DROP_RATIO, n_drop_channels
from .train import load_warm_start

W0_EXPECTED_SHA256 = "b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3"
DEFAULT_CACHE = Path("campaigns/elva_20261116/run_outputs/stage3_qc_v1/cache")
DEFAULT_AUDIT = Path("campaigns/elva_20261116/run_outputs/stage3_qc_v1/audit")
DEFAULT_W0 = Path(
    "campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
)

EDIT_CONFIG = {
    "methods": list(EDIT_METHODS),
    "ring_radius": RING_RADIUS,
    "min_ring_pixels": MIN_RING_PIXELS,
    "harmonic_iters": HARMONIC_ITERS,
    "n_shams": N_SHAMS,
    "sham_myoma_clearance_px": SHAM_MYOMA_CLEARANCE,
    "channel_drop_ratio": CHANNEL_DROP_RATIO,
    "sensitivity_eps": 1e-6,
}


def _set_threads(n: int = 4) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    torch.set_num_threads(n)


def refuse_existing_audit_root(audit_dir: Path) -> None:
    audit_dir = Path(audit_dir)
    if audit_dir.exists() and any(audit_dir.iterdir()):
        raise RuntimeError(f"refuse overwrite of existing audit root: {audit_dir}")


def assert_json_safe(obj: Any, path: str = "$") -> None:
    """Reject NaN/Inf so JSON never emits nonstandard tokens."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_json_safe(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_json_safe(v, f"{path}[{i}]")
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise RuntimeError(f"non-finite JSON value at {path}: {obj!r}")
        return
    if isinstance(obj, (np.integer,)):
        return
    if obj is None or isinstance(obj, (str, bool, int)):
        return
    raise TypeError(f"unsupported JSON type at {path}: {type(obj)}")


def write_json_strict(path: Path, obj: Any) -> None:
    assert_json_safe(obj)
    atomic_write_json(path, obj)


def _save_panel(path: Path, arrays: dict[str, np.ndarray], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(arrays.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.0))
    if len(keys) == 1:
        axes = [axes]
    for ax, key in zip(axes, keys):
        im = arrays[key]
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(key)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_case_diagnostics(
    model: torch.nn.Module,
    case: dict[str, Any],
    case_dir: Path,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Run edits + feature diagnostics for one eligible training case.

    RSC score/ranking and soft-Dice use ALL myoma pixels on the slice.
    The selected component support is the edit ROI only.
    """
    case_dir.mkdir(parents=True, exist_ok=True)
    image = np.asarray(case["slice_image"], dtype=np.float32)
    labels = np.asarray(case["slice_labels"])
    edit_roi = np.asarray(case["support"], dtype=bool)
    full_myoma = labels == MYOMA
    sham_masks = [np.asarray(s, dtype=bool) for s in case["sham_supports"]]
    if len(sham_masks) != 3:
        raise RuntimeError("expected exactly three sham masks")
    for sham in sham_masks:
        if sham.shape != edit_roi.shape or int(sham.sum()) != int(edit_roi.sum()):
            raise RuntimeError("sham/lesion support shape or area mismatch")
    if not bool((edit_roi & full_myoma).any()):
        raise RuntimeError("edit ROI has no overlap with myoma labels")
    if bool((edit_roi & ~full_myoma).any()):
        raise RuntimeError("edit ROI contains non-myoma pixels")

    np.savez_compressed(
        case_dir / "original.npz",
        image=image,
        labels=labels,
        edit_roi=edit_roi.astype(np.uint8),
        full_myoma=full_myoma.astype(np.uint8),
        sham0=sham_masks[0].astype(np.uint8),
        sham1=sham_masks[1].astype(np.uint8),
        sham2=sham_masks[2].astype(np.uint8),
    )
    _save_panel(
        case_dir / "overview.png",
        {
            "image": image,
            "edit_roi": edit_roi.astype(np.float32),
            "full_myoma": full_myoma.astype(np.float32),
            "sham0": sham_masks[0].astype(np.float32),
        },
        title=f"{case['id']} z={case['slice_index']} TRAINING-ONLY",
    )

    x = torch.from_numpy(image)[None, None].to(device)
    # Stage-2 target parity: all myoma voxels on this slice, not edit ROI alone.
    y = torch.from_numpy(full_myoma.astype(np.float32))[None, None].to(device)

    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    params_before = snapshot_param_values(model)
    grads_before = snapshot_param_grads(model)
    bn_before = snapshot_bn_running_buffers(model)
    try:
        FrozenBNRunningStats(model).enforce(model)
        model.eval()

        clean_logits = recomposed_forward_parity(model, x)
        ranking = signed_rsc_channel_ranks(model, x, y)
        parity_idx = stage2_rsc_drop_indices_parity(model, x, y, mask_seed=QC_SEED)
        if not torch.equal(ranking["drop_indices"][0], parity_idx):
            raise RuntimeError("QC RSC ranking disagrees with Stage-2 suppressor path")

        with torch.no_grad():
            bottleneck0, _skips0 = encode_unet(model, x)

        n_drop = ranking["n_drop"]
        n_channels = int(bottleneck0.shape[1])
        # Dedicated generator — does not consume global torch RNG.
        random_masks = fixed_random_channel_masks(
            n_channels, n_drop, seed=QC_SEED + 17, n_masks=3
        )
        ablation = original_image_channel_ablation(
            model, x, y, rsc_drop_indices=ranking["drop_indices"][0], random_masks=random_masks
        )

        method_records: dict[str, Any] = {}
        for method in EDIT_METHODS:
            lesion_edit, lesion_stats = apply_edit(method, image, edit_roi, labels)
            assert_outside_mask_preserved(image, lesion_edit, edit_roi)
            # Unedited myoma outside ROI must remain identical (multi-lesion safety).
            other_myoma = full_myoma & ~edit_roi
            if other_myoma.any() and not np.array_equal(image[other_myoma], lesion_edit[other_myoma]):
                raise RuntimeError("edit changed unedited myoma pixels (false background risk)")

            sham_edits = []
            sham_stats = []
            sham_sens_raw = []
            sham_sens_norm = []
            sham_denoms = []
            for j, sham in enumerate(sham_masks):
                edited, stats = apply_edit(method, image, sham, labels)
                assert_outside_mask_preserved(image, edited, sham)
                sham_edits.append(edited)
                sham_stats.append(stats)
                xt = torch.from_numpy(edited)[None, None].to(device)
                with torch.no_grad():
                    bn_e, _ = encode_unet(model, xt)
                sens = channel_sensitivity(bottleneck0, bn_e)
                sham_sens_raw.append(sens["raw_abs_diff"])
                sham_sens_norm.append(sens["normalized"])
                sham_denoms.append(sens["denom"])
                np.savez_compressed(
                    case_dir / f"{method}_sham{j}.npz",
                    edited=edited,
                    diff=(edited - image).astype(np.float32),
                    mask=sham.astype(np.uint8),
                )

            xt = torch.from_numpy(lesion_edit)[None, None].to(device)
            with torch.no_grad():
                bn_l, _ = encode_unet(model, xt)
            lesion_sens = channel_sensitivity(bottleneck0, bn_l)
            contrast_raw = lesion_minus_sham_contrast(lesion_sens["raw_abs_diff"], sham_sens_raw)
            contrast_norm = lesion_minus_sham_contrast(lesion_sens["normalized"], sham_sens_norm)
            top_raw = np.argsort(-contrast_raw)[:n_drop]
            top_norm = np.argsort(-contrast_norm)[:n_drop]
            rsc_set = set(int(i) for i in ranking["drop_indices"][0].tolist())
            top_raw_set = set(int(i) for i in top_raw.tolist())
            top_norm_set = set(int(i) for i in top_norm.tolist())

            np.savez_compressed(
                case_dir / f"{method}_lesion.npz",
                edited=lesion_edit,
                diff=(lesion_edit - image).astype(np.float32),
                mask=edit_roi.astype(np.uint8),
            )
            _save_panel(
                case_dir / f"{method}_diffs.png",
                {
                    "lesion_diff": (lesion_edit - image),
                    "sham0_diff": (sham_edits[0] - image),
                    "sham1_diff": (sham_edits[1] - image),
                    "sham2_diff": (sham_edits[2] - image),
                },
                title=f"{case['id']} {method} HYPOTHETICAL EDITS",
            )
            method_records[method] = {
                "lesion_edit_stats": lesion_stats,
                "sham_edit_stats": sham_stats,
                "lesion_sensitivity_raw": lesion_sens["raw_abs_diff"].tolist(),
                "lesion_sensitivity_normalized": lesion_sens["normalized"].tolist(),
                "lesion_denom": lesion_sens["denom"].tolist(),
                "lesion_near_zero_denom": lesion_sens["near_zero_denom"].tolist(),
                "sham_sensitivity_raw": [s.tolist() for s in sham_sens_raw],
                "sham_sensitivity_normalized": [s.tolist() for s in sham_sens_norm],
                "sham_denom": [d.tolist() for d in sham_denoms],
                "contrast_raw": contrast_raw.tolist(),
                "contrast_normalized": contrast_norm.tolist(),
                "top_contrast_raw_indices": top_raw.tolist(),
                "top_contrast_normalized_indices": top_norm.tolist(),
                "rsc_overlap_raw": len(rsc_set & top_raw_set),
                "rsc_overlap_normalized": len(rsc_set & top_norm_set),
                "rsc_overlap_fraction_raw": overlap_fraction(rsc_set, top_raw_set, n_drop),
                "rsc_overlap_fraction_normalized": overlap_fraction(rsc_set, top_norm_set, n_drop),
                "rsc_enrichment_vs_chance_raw": enrichment_vs_chance(
                    rsc_set, top_raw_set, n_drop, n_channels
                ),
                "rsc_enrichment_vs_chance_normalized": enrichment_vs_chance(
                    rsc_set, top_norm_set, n_drop, n_channels
                ),
            }

        for name, p in model.named_parameters():
            if not torch.equal(params_before[name], p.detach().cpu()):
                raise RuntimeError(f"parameter mutated during QC: {name}")
        for p in model.parameters():
            prev = grads_before[id(p)]
            cur = p.grad
            if prev is None and cur is None:
                continue
            if prev is None or cur is None or not torch.equal(prev, cur.detach().cpu()):
                raise RuntimeError("parameter .grad mutated during QC case")
        bn_after = snapshot_bn_running_buffers(model)
        for name in bn_before:
            if not torch.equal(bn_before[name], bn_after[name]):
                raise RuntimeError(f"BN buffer mutated during QC: {name}")

        record = {
            "id": case["id"],
            "slice_index": case["slice_index"],
            "component_id": case["component_id"],
            "edit_roi_area": int(edit_roi.sum()),
            "full_myoma_area": int(full_myoma.sum()),
            "n_unedited_myoma_pixels": int((full_myoma & ~edit_roi).sum()),
            "archive_sha256": case.get("archive_sha256"),
            "shams": case["shams"],
            "edit_config": EDIT_CONFIG,
            "rsc_drop_indices": ranking["drop_indices"][0].tolist(),
            "rsc_channel_scores": ranking["channel_scores"][0].tolist(),
            "n_drop": n_drop,
            "n_channels": n_channels,
            "channel_drop_ratio": CHANNEL_DROP_RATIO,
            "ablation": ablation,
            "methods": method_records,
            "clean_logits_finite": bool(torch.isfinite(clean_logits).all()),
            "target_definition": "all_myoma_pixels_on_slice",
            "edit_roi_definition": "selected_2d_component_only",
            "label": "TRAINING-ONLY / HYPOTHETICAL EDITS",
        }
        write_json_strict(case_dir / "record.json", record)
        return record
    finally:
        restore_torch_rng(rng_t)
        restore_numpy_rng(rng_n)


def run_audit(
    *,
    cache_dir: Path,
    audit_dir: Path,
    warm_start: Path,
    device: torch.device | None = None,
    max_inspect: int = MAX_INSPECT,
    max_eligible: int = MAX_ELIGIBLE,
    min_eligible: int = MIN_ELIGIBLE,
    allow_any_w0: bool = False,
    source_commit: str | None = None,
    dirty_hash: str | None = None,
) -> dict[str, Any]:
    _set_threads(4)
    cache_dir = Path(cache_dir)
    audit_dir = Path(audit_dir)
    refuse_existing_audit_root(audit_dir)
    # Capture launch identities BEFORE any patient processing / RNG use.
    launch_source_commit = source_commit or git_commit() or SOURCE_COMMIT_DEFAULT
    launch_dirty_hash = dirty_hash if dirty_hash is not None else dirty_diff_hash()
    audit_dir.mkdir(parents=True, exist_ok=True)

    folds_path = cache_dir / "folds.json"
    folds_sha = file_sha256(folds_path)
    if folds_sha != EXPECTED_FOLDS_SHA256:
        raise RuntimeError(f"folds.json SHA mismatch: {folds_sha} != {EXPECTED_FOLDS_SHA256}")
    w0_sha = file_sha256(warm_start)
    if w0_sha != W0_EXPECTED_SHA256 and not allow_any_w0:
        raise RuntimeError(f"W0 SHA mismatch: {w0_sha} != {W0_EXPECTED_SHA256}")

    identity = {
        "source_commit": launch_source_commit,
        "dirty_hash": launch_dirty_hash,
        "folds_sha256": folds_sha,
        "w0_sha256": w0_sha,
        "split_hash_expected": EXPECTED_SPLIT_HASH,
        "edit_config": EDIT_CONFIG,
        "captured_before_processing": True,
    }
    write_json_strict(audit_dir / "launch_identity.json", identity)

    selection = select_qc_cases(
        cache_dir,
        max_inspect=max_inspect,
        max_eligible=max_eligible,
        min_eligible=min_eligible,
    )
    # Hash every considered archive path recorded during selection.
    considered_hashed = []
    for row in selection["considered"]:
        entry = dict(row)
        pid = row["id"]
        arch = cache_dir / f"{pid}.npz"
        entry["archive_sha256"] = file_sha256(arch) if arch.is_file() else None
        considered_hashed.append(entry)
    for case in selection["selected"]:
        arch = cache_dir / f"{case['id']}.npz"
        case["archive_sha256"] = file_sha256(arch)

    selection_manifest = {
        **{k: v for k, v in selection.items() if k not in ("selected", "considered")},
        "considered": considered_hashed,
        "selected_ids": [c["id"] for c in selection["selected"]],
        "selected_meta": [
            {
                "id": c["id"],
                "slice_index": c["slice_index"],
                "component_id": c["component_id"],
                "area": c["area"],
                "shams": c["shams"],
                "archive_sha256": c.get("archive_sha256"),
            }
            for c in selection["selected"]
        ],
        "launch_identity": identity,
        "edit_config": EDIT_CONFIG,
    }
    write_json_strict(audit_dir / "selection_manifest.json", selection_manifest)
    if not selection["feasible"]:
        summary = {
            "status": "feasibility_failure",
            "n_eligible": selection["n_eligible"],
            "min_eligible": min_eligible,
            "message": "too few eligible patients; not a successful cohort",
            "split_hash": selection["split_hash"],
            "folds_sha256": folds_sha,
            "w0_sha256": w0_sha,
            "launch_identity": identity,
        }
        write_json_strict(audit_dir / "summary.json", summary)
        return summary

    device = device or torch.device("cpu")
    model = UNet(1, variant="standard").to(device)
    warm_meta = load_warm_start(model, warm_start, device)
    model.eval()
    FrozenBNRunningStats(model).enforce(model)

    case_records = []
    for case in selection["selected"]:
        case_dir = audit_dir / "cases" / case["id"]
        rec = run_case_diagnostics(model, case, case_dir, device=device)
        slim = {
            "id": rec["id"],
            "slice_index": rec["slice_index"],
            "component_id": rec["component_id"],
            "edit_roi_area": rec["edit_roi_area"],
            "full_myoma_area": rec["full_myoma_area"],
            "n_unedited_myoma_pixels": rec["n_unedited_myoma_pixels"],
            "archive_sha256": rec.get("archive_sha256"),
            "rsc_drop_indices": rec["rsc_drop_indices"],
            "record_path": str(case_dir / "record.json"),
        }
        case_records.append(slim)

    config = {
        "adaptation_label": "stage3a_training_only_perturbation_feature_audit",
        "cache_dir": str(cache_dir),
        "audit_dir": str(audit_dir),
        "warm_start": str(warm_start),
        "w0_sha256": w0_sha,
        "folds_sha256": folds_sha,
        "split_hash": EXPECTED_SPLIT_HASH,
        "max_inspect": max_inspect,
        "max_eligible": max_eligible,
        "min_eligible": min_eligible,
        "seed": QC_SEED,
        "edit_config": EDIT_CONFIG,
        "n_drop_channels_256": n_drop_channels(256),
        "launch_identity": identity,
        "device": str(device),
        "scientific_limits": [
            "hypothetical edits, not verified healthy tissue",
            "not a causal counterfactual",
            "not segmentation accuracy on edited images",
            "convenience QC subset, not clinical small-lesion cohort",
            "bottleneck-only ablations can be bypassed by U-Net skips",
        ],
    }
    write_json_strict(audit_dir / "config.json", config)
    write_json_strict(audit_dir / "warm_start.json", warm_meta)
    summary = {
        "status": "complete",
        "n_eligible": selection["n_eligible"],
        "feasible": True,
        "selected_ids": [c["id"] for c in selection["selected"]],
        "case_records": case_records,
        "config": config,
        "wandb": {"published": False, "note": "publish only after supervisor review"},
    }
    write_json_strict(audit_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_W0)
    parser.add_argument("--allow-any-w0", action="store_true")
    parser.add_argument("--max-inspect", type=int, default=MAX_INSPECT)
    parser.add_argument("--max-eligible", type=int, default=MAX_ELIGIBLE)
    parser.add_argument("--min-eligible", type=int, default=MIN_ELIGIBLE)
    parser.add_argument("--source-commit", default=None)
    parser.add_argument("--dirty-hash", default=None)
    args = parser.parse_args(argv)
    summary = run_audit(
        cache_dir=args.cache_dir,
        audit_dir=args.audit_dir,
        warm_start=args.warm_start,
        allow_any_w0=args.allow_any_w0,
        max_inspect=args.max_inspect,
        max_eligible=args.max_eligible,
        min_eligible=args.min_eligible,
        source_commit=args.source_commit,
        dirty_hash=args.dirty_hash,
    )
    print(json.dumps({"status": summary["status"], "n_eligible": summary.get("n_eligible")}, indent=2))
    return summary


if __name__ == "__main__":
    main()

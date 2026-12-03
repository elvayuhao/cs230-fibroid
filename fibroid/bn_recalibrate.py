"""Training-only BatchNorm recalibration diagnostic (not SWA averaging).

Hypothesis under test: decoder/encoder BatchNorm running statistics learned under
bottleneck masking may mismatch unmasked inference. This module copies each source
checkpoint into a fresh U-Net, updates ONLY BN running buffers on the fold-0 TRAIN
slice stream (no augmentation, no suppression, no optimizer), then re-evaluates the
unchanged validation set.

Mechanism borrowed from PyTorch 2.5.1 ``torch.optim.swa_utils.update_bn``
(https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/swa_utils.py): reset BN
stats, set ``momentum=None`` for a cumulative-batch estimator, one forward pass.
Differences from stock ``update_bn``: train mode is enabled ONLY on BatchNorm
modules (rest of the network stays in eval); calibration uses TRAIN patients only;
weights are never averaged or optimized.

Cumulative-batch estimator note
-------------------------------
With ``momentum=None``, PyTorch sets the EMA factor to ``1 / num_batches_tracked``,
so each *batch* receives equal weight regardless of batch size. The final smaller
batch (when ``len(dataset) % batch_size != 0``) therefore contributes the same
weight as a full batch of 16 even though it contains fewer slices. This diagnostic
documents that estimator; it does not reweight by slice count.

This is a research diagnostic, not a claim that any paper proposed this repair.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import SliceDataset, load_cases, load_meta, split_patients
from .experiment import (
    SOURCE_COMMIT_DEFAULT,
    atomic_torch_save,
    atomic_write_json,
    dataset_cache_fingerprint,
    dirty_diff_hash,
    file_sha256,
    folds_manifest_hash,
    git_commit,
    split_hash,
)
from .model import UNet
from .train import FORGE_WANDB_BASE_URL, configure_wandb, pick_device, predict_volume
from .validation_report import patient_record, summarize_records, training_size_cutoff

# Recorded best-checkpoint validation patient Dice (RESULTS.md / analysis_summary).
EXPECTED_BASELINE_DICE = {
    "W0": 0.5170988943,
    "A": 0.5236443963,
    "B": 0.4918668983,
    "C": 0.1538265040,
}

DEFAULT_LOCAL_SOURCES = {
    "W0": Path(
        "campaigns/elva_20261116/run_outputs/elva_campaign_20261116/"
        "immutable_w0/standard_s1_fold0_best.pt"
    ),
    "A": Path(
        "campaigns/elva_20261116/run_outputs/elva_campaign_20261116/"
        "pilot_abc/A_standard/standard_s1_f0_f3a0d7281131f888/fold0/best.pt"
    ),
    "B": Path(
        "campaigns/elva_20261116/run_outputs/elva_campaign_20261116/"
        "pilot_abc/B_random/standard_random_s1_f0_38ab8398186d15d0/fold0/best.pt"
    ),
    "C": Path(
        "campaigns/elva_20261116/run_outputs/elva_campaign_20261116/"
        "pilot_abc/C_importance/standard_importance_s1_f0_f48dcd3208369ce0/fold0/best.pt"
    ),
}

DEFAULT_CLOUD_SOURCES = {
    "W0": Path("/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"),
    "A": Path(
        "/runs/elva_campaign_20261116/pilot_abc/A_standard/"
        "standard_s1_f0_f3a0d7281131f888/fold0/best.pt"
    ),
    "B": Path(
        "/runs/elva_campaign_20261116/pilot_abc/B_random/"
        "standard_random_s1_f0_38ab8398186d15d0/fold0/best.pt"
    ),
    "C": Path(
        "/runs/elva_campaign_20261116/pilot_abc/C_importance/"
        "standard_importance_s1_f0_f48dcd3208369ce0/fold0/best.pt"
    ),
}

BN_BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")
CALIBRATION_NOTE = (
    "Training-only BN recalibration: momentum=None cumulative-batch estimator; "
    "each loader batch weighted equally regardless of size, so a smaller final "
    "batch is not down-weighted by slice count. No SWA weight averaging, no "
    "augmentation, no suppression, no optimizer, no validation/test calibration."
)


def assert_split_disjoint(train_ids, val_ids, test_ids) -> None:
    train, val, test = set(train_ids), set(val_ids), set(test_ids)
    overlap_tv = train & val
    overlap_tt = train & test
    overlap_vt = val & test
    if overlap_tv or overlap_tt or overlap_vt:
        raise RuntimeError(
            f"split overlap: train∩val={sorted(overlap_tv)[:5]} "
            f"train∩test={sorted(overlap_tt)[:5]} val∩test={sorted(overlap_vt)[:5]}"
        )


def reject_calibration_id_leak(calibration_ids, val_ids, test_ids) -> None:
    """Fail closed if any validation or test patient enters the calibration stream."""
    cal, val, test = set(calibration_ids), set(val_ids), set(test_ids)
    bad_val = cal & val
    bad_test = cal & test
    if bad_val or bad_test:
        raise RuntimeError(
            "calibration rejects validation/test IDs: "
            f"val_leak={sorted(bad_val)[:5]} test_leak={sorted(bad_test)[:5]}"
        )


def is_bn_running_buffer(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in BN_BUFFER_SUFFIXES


def snapshot_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters()}


def snapshot_non_bn_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.named_buffers()
        if not is_bn_running_buffer(k)
    }


def snapshot_bn_running_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.named_buffers()
        if is_bn_running_buffer(k)
    }


def assert_tensor_dict_equal(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor], label: str) -> None:
    if before.keys() != after.keys():
        raise RuntimeError(f"{label}: key mismatch")
    for key in before:
        if not torch.equal(before[key], after[key]):
            raise RuntimeError(f"{label}: bitwise change at {key}")


def assert_finite_number(value: Any, label: str) -> None:
    """Reject NaN/Inf; ``abs(nan - x) > tol`` is False in IEEE, so parity alone is unsafe."""
    if value is None:
        return
    if isinstance(value, (bool, np.bool_)):
        return
    if isinstance(value, (int, float, np.integer, np.floating)):
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite {label}: {value!r}")
        return
    raise TypeError(f"{label}: expected numeric or None, got {type(value)}")


def assert_finite_tensor(tensor: torch.Tensor, label: str) -> None:
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        raise RuntimeError(f"non-finite tensor {label}")


def assert_bn_buffers_finite(buffers: dict[str, torch.Tensor], label: str) -> None:
    for name, tensor in buffers.items():
        assert_finite_tensor(tensor, f"{label}:{name}")


def assert_summary_finite(summary: dict, label: str) -> None:
    for key, value in summary.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            assert_finite_number(value, f"{label}.{key}")


def assert_patients_finite(patients: list[dict], label: str) -> None:
    for patient in patients:
        assert_finite_number(patient["dice"], f"{label}.{patient['id']}.dice")
        assert_finite_number(patient["false_positives"], f"{label}.{patient['id']}.false_positives")
        for i, lesion in enumerate(patient["lesions"]):
            assert_finite_number(lesion["score"], f"{label}.{patient['id']}.lesion{i}.score")
            assert_finite_number(lesion["voxels"], f"{label}.{patient['id']}.lesion{i}.voxels")


def assert_baseline_dice_parity(measured: float, expected: float, source_name: str, tol: float = 1e-4) -> None:
    assert_finite_number(measured, f"{source_name}.baseline_dice_measured")
    assert_finite_number(expected, f"{source_name}.baseline_dice_expected")
    delta = abs(float(measured) - float(expected))
    if delta > tol:
        raise RuntimeError(
            f"{source_name} baseline Dice parity failed: measured={measured:.10f} "
            f"expected={expected:.10f} abs_delta={delta:.6g}"
        )


def iter_batchnorm_modules(model: nn.Module):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            yield module


def restore_batchnorm_modules(
    model: nn.Module,
    bn_modules: list[nn.Module],
    momenta: dict[nn.Module, float | None],
) -> None:
    for module in bn_modules:
        if module in momenta:
            module.momentum = momenta[module]
        module.eval()
    model.eval()


def make_calibration_loader(train_cases, n_slices: int, batch_size: int) -> DataLoader:
    """Deterministic train-slice iterator: fixed case order, shuffle=False, keep last batch."""
    dataset = SliceDataset(train_cases, n_slices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )


def recalibrate_batchnorm(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Update BN running stats only; leave parameters and non-BN buffers unchanged.

    Steps mirror ``update_bn``'s recomputation idea while keeping non-BN modules in
    eval mode so DropBlock/Dropout stay inactive even on non-standard variants.
    BN momenta and eval mode are always restored via ``try``/``finally``.
    """
    params_before = snapshot_parameters(model)
    non_bn_before = snapshot_non_bn_buffers(model)
    bn_before = snapshot_bn_running_buffers(model)
    assert_bn_buffers_finite(bn_before, "bn_before")

    momenta: dict[nn.Module, float | None] = {}
    bn_modules = list(iter_batchnorm_modules(model))
    if not bn_modules:
        raise RuntimeError("no BatchNorm modules found")

    n_batches = 0
    n_slices_seen = 0
    last_batch_size = 0
    model.eval()
    try:
        for module in bn_modules:
            momenta[module] = module.momentum
            module.reset_running_stats()
            module.train()  # BN-only train; parent and siblings stay eval
            module.momentum = None

        with torch.no_grad():
            for batch in loader:
                images = batch[0] if isinstance(batch, (list, tuple)) else batch
                images = images.to(device, non_blocking=True)
                last_batch_size = int(images.shape[0])
                n_slices_seen += last_batch_size
                logits = model(images)
                assert_finite_tensor(logits, "calibration_logits")
                n_batches += 1
    finally:
        restore_batchnorm_modules(model, bn_modules, momenta)

    params_after = snapshot_parameters(model)
    non_bn_after = snapshot_non_bn_buffers(model)
    bn_after = snapshot_bn_running_buffers(model)
    assert_tensor_dict_equal(params_before, params_after, "parameters")
    assert_tensor_dict_equal(non_bn_before, non_bn_after, "non-BN buffers")
    assert_bn_buffers_finite(bn_after, "bn_after")

    bn_changed = any(not torch.equal(bn_before[k], bn_after[k]) for k in bn_before)
    if n_batches > 0 and not bn_changed:
        raise RuntimeError("BN running buffers did not change after calibration pass")

    was_training = {name: mod.training for name, mod in model.named_modules()}
    if model.training:
        raise RuntimeError("model must be restored to eval mode")
    for module in bn_modules:
        if module.training:
            raise RuntimeError("BatchNorm module left in train mode")

    return {
        "n_batches": n_batches,
        "n_slices_seen": n_slices_seen,
        "last_batch_size": last_batch_size,
        "batch_size_nominal": loader.batch_size,
        "smaller_last_batch": bool(
            last_batch_size and loader.batch_size and last_batch_size < loader.batch_size
        ),
        "estimator": "momentum=None cumulative-batch (equal weight per batch)",
        "calibration_note": CALIBRATION_NOTE,
        "parameter_equality": True,
        "non_bn_buffer_equality": True,
        "bn_running_buffers_changed": bn_changed,
        "bn_buffers_finite": True,
        "modules_training_after": was_training,
    }


def load_fresh_standard_unet(checkpoint_path: Path, device: torch.device, n_slices: int = 1) -> tuple[UNet, dict]:
    """Instantiate a fresh standard 1-channel U-Net; never mutate the source file."""
    model = UNet(n_slices, variant="standard").to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=True)
    meta = {
        "path": str(checkpoint_path),
        "sha256": file_sha256(checkpoint_path),
        "source_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "source_val_dice": ckpt.get("val_dice") if isinstance(ckpt, dict) else None,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "recalibrated_label": False,
    }
    model.eval()
    return model, meta


def paired_patient_table(before_patients: list[dict], after_patients: list[dict]) -> list[dict]:
    after_by_id = {p["id"]: p for p in after_patients}
    rows = []
    for b in before_patients:
        a = after_by_id[b["id"]]
        rows.append(
            {
                "id": b["id"],
                "dice_before": b["dice"],
                "dice_after": a["dice"],
                "dice_delta": a["dice"] - b["dice"],
                "false_positives_before": b["false_positives"],
                "false_positives_after": a["false_positives"],
            }
        )
    return rows


def make_checked_validation_report(
    model,
    cases,
    training_cases,
    n_slices,
    device,
    predict,
    *,
    label: str,
    max_overlays: int = 3,
) -> dict:
    """Validation metrics with finite prediction/metric checks; never logs to W&B."""
    cutoff = training_size_cutoff(training_cases)
    if cutoff is not None:
        assert_finite_number(cutoff, f"{label}.small_voxel_cutoff")
    records = []
    overlay_specs = []
    for case in cases:
        prob = predict(model, case, n_slices, device)
        if not np.isfinite(prob).all():
            raise RuntimeError(f"non-finite prediction for patient {case['id']} ({label})")
        truth = case["myoma"].numpy()
        records.append(patient_record(case["id"], prob, truth, cutoff))
        if len(overlay_specs) < max_overlays:
            overlay_specs.append({"id": case["id"], "prob": prob, "truth": truth, "image": case["image"]})
    summary = summarize_records(records, cutoff)
    assert_summary_finite(summary, label)
    assert_patients_finite(records, label)
    return {
        "summary": summary,
        "patients": records,
        "overlay_specs": overlay_specs,
        "split": "validation",
    }


def build_wandb_overlays(overlay_specs: list[dict]) -> list:
    """Build W&B Images locally; caller logs them at an explicit monotonic step."""
    import wandb

    overlays = []
    for spec in overlay_specs:
        truth = spec["truth"]
        prob = spec["prob"]
        z = int(truth.sum(axis=(1, 2)).argmax())
        image = spec["image"][z].float().numpy()
        image = (image - image.min()) / max(float(image.max() - image.min()), 1e-8)
        if not np.isfinite(image).all():
            raise RuntimeError(f"non-finite overlay image for {spec['id']}")
        overlays.append(
            wandb.Image(
                image,
                caption=f"{spec['id']} slice {z}; GT-largest slice",
                masks={
                    "ground_truth": {
                        "mask_data": truth[z].astype(np.uint8),
                        "class_labels": {0: "background", 1: "fibroid"},
                    },
                    "prediction": {
                        "mask_data": (prob[z] >= 0.5).astype(np.uint8),
                        "class_labels": {0: "background", 1: "fibroid"},
                    },
                },
            )
        )
    return overlays


def maybe_wandb_analysis(args, source_name: str, config: dict):
    if not args.wandb:
        return None
    import wandb

    configure_wandb(args)
    init_kwargs = {
        "project": args.wandb_project,
        "entity": args.wandb_entity,
        "name": f"bn_recalibrate_{source_name}",
        "group": args.wandb_group or "elva_20261116_bn_recalibration",
        "job_type": "analysis",
        "config": config,
        "reinit": True,
    }
    try:
        init_kwargs["settings"] = wandb.Settings(base_url=os.environ.get("WANDB_BASE_URL"))
    except TypeError:
        pass
    return wandb.init(**{k: v for k, v in init_kwargs.items() if v is not None})


def wandb_run_identity(run) -> dict[str, str | None]:
    if run is None:
        return {"id": None, "url": None, "name": None, "project": None, "entity": None}
    url = getattr(run, "url", None)
    if not url:
        entity = getattr(run, "entity", None)
        project = getattr(run, "project", None)
        run_id = getattr(run, "id", None)
        base = os.environ.get("WANDB_BASE_URL", FORGE_WANDB_BASE_URL).rstrip("/")
        if entity and project and run_id:
            url = f"{base}/{entity}/{project}/runs/{run_id}"
    return {
        "id": getattr(run, "id", None),
        "url": url,
        "name": getattr(run, "name", None),
        "project": getattr(run, "project", None),
        "entity": getattr(run, "entity", None),
    }


def log_wandb_analysis(
    run,
    *,
    source_name: str,
    before: dict,
    after: dict,
    paired: list[dict],
    mean_dice_delta: float,
) -> int:
    """Log before/after/overlays/table with strictly increasing steps. Never calls make_validation_report."""
    import wandb

    step = 0
    before_payload = {
        "phase": "before_recalibration",
        "recalibration": "training_only_bn_running_stats",
    }
    for key, value in before["summary"].items():
        if isinstance(value, (int, float)) and value is not None:
            before_payload[f"before_recalibration/{key}"] = value
    run.log(before_payload, step=step)
    step += 1

    run.log(
        {
            "phase": "before_recalibration_overlays",
            "before_recalibration/overlays": build_wandb_overlays(before["overlay_specs"]),
            "recalibration": "training_only_bn_running_stats",
        },
        step=step,
    )
    step += 1

    after_payload = {
        "phase": "after_recalibration",
        "recalibration": "training_only_bn_running_stats",
    }
    for key, value in after["summary"].items():
        if isinstance(value, (int, float)) and value is not None:
            after_payload[f"after_recalibration/{key}"] = value
    run.log(after_payload, step=step)
    step += 1

    run.log(
        {
            "phase": "after_recalibration_overlays",
            "after_recalibration/overlays": build_wandb_overlays(after["overlay_specs"]),
            "recalibration": "training_only_bn_running_stats",
        },
        step=step,
    )
    step += 1

    table = wandb.Table(
        columns=[
            "patient_id",
            "dice_before",
            "dice_after",
            "dice_delta",
            "fp_before",
            "fp_after",
        ]
    )
    for row in paired:
        table.add_data(
            row["id"],
            row["dice_before"],
            row["dice_after"],
            row["dice_delta"],
            row["false_positives_before"],
            row["false_positives_after"],
        )
    run.log(
        {
            "paired_patient_metrics": table,
            "phase": "paired_delta_table",
            "recalibration": "training_only_bn_running_stats",
            "mean_dice_delta": mean_dice_delta,
        },
        step=step,
    )
    step += 1

    for key, value in after["summary"].items():
        if isinstance(value, (int, float)):
            run.summary[f"after/{key}"] = value
    for key, value in before["summary"].items():
        if isinstance(value, (int, float)):
            run.summary[f"before/{key}"] = value
    run.summary["mean_patient_dice_delta"] = mean_dice_delta
    run.summary["calibration_split"] = "train_only"
    run.summary["source_name"] = source_name
    run.summary["completion_status"] = "complete"
    return step


def run_source(
    *,
    source_name: str,
    checkpoint_path: Path,
    cache: Path,
    out_root: Path,
    device: torch.device,
    args,
) -> dict:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing source checkpoint: {checkpoint_path}")
    source_sha_before = file_sha256(checkpoint_path)

    meta = load_meta(cache)
    train_ids, val_ids, test_ids = split_patients(meta, fold=0, exclude_irregular=False)
    assert_split_disjoint(train_ids, val_ids, test_ids)
    reject_calibration_id_leak(train_ids, val_ids, test_ids)

    # Load TRAIN + VALIDATION only; never load or evaluate test cases.
    train_cases = load_cases(cache, train_ids)
    val_cases = load_cases(cache, val_ids)

    sh = split_hash(train_ids, val_ids, test_ids)
    folds_h = folds_manifest_hash(cache)
    data_h = dataset_cache_fingerprint(cache, train_ids + val_ids)

    out_dir = out_root / source_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    expected = EXPECTED_BASELINE_DICE[source_name]
    model, load_meta_info = load_fresh_standard_unet(checkpoint_path, device, n_slices=args.slices)

    before = make_checked_validation_report(
        model,
        val_cases,
        train_cases,
        args.slices,
        device,
        predict_volume,
        label=f"{source_name}.before",
    )
    before_dice = before["summary"]["val_best/patient_dice"]
    assert_baseline_dice_parity(before_dice, expected, source_name)

    loader = make_calibration_loader(train_cases, args.slices, args.batch_size)
    calib_audit = recalibrate_batchnorm(model, loader, device)

    after = make_checked_validation_report(
        model,
        val_cases,
        train_cases,
        args.slices,
        device,
        predict_volume,
        label=f"{source_name}.after",
    )
    paired = paired_patient_table(before["patients"], after["patients"])
    mean_dice_delta = float(np.mean([r["dice_delta"] for r in paired]))
    assert_finite_number(mean_dice_delta, f"{source_name}.mean_patient_dice_delta")
    for row in paired:
        assert_finite_number(row["dice_delta"], f"{source_name}.{row['id']}.dice_delta")

    source_sha_after = file_sha256(checkpoint_path)
    if source_sha_before != source_sha_after:
        raise RuntimeError(f"source checkpoint mutated: {checkpoint_path}")

    ckpt_out = out_dir / f"{source_name}_bn_recalibrated.pt"
    atomic_torch_save(
        {
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "recalibrated_label": "train_only_batchnorm_running_stats",
            "source_name": source_name,
            "source_path": str(checkpoint_path),
            "source_sha256": source_sha_before,
            "source_epoch": load_meta_info.get("source_epoch"),
            "source_val_dice": load_meta_info.get("source_val_dice"),
            "baseline_val_dice_before": before_dice,
            "baseline_val_dice_after": after["summary"]["val_best/patient_dice"],
            "calibration": calib_audit,
            "variant": "standard",
            "n_slices": args.slices,
        },
        ckpt_out,
    )

    config = {
        "diagnostic": "train_only_bn_recalibration",
        "source_name": source_name,
        "source_path": str(checkpoint_path),
        "source_sha256": source_sha_before,
        "expected_baseline_dice": expected,
        "slices": args.slices,
        "batch_size": args.batch_size,
        "fold": 0,
        "n_train_patients": len(train_ids),
        "n_val_patients": len(val_ids),
        "n_test_patients_not_loaded": len(test_ids),
        "split_hash": sh,
        "folds_hash": folds_h,
        "dataset_hash": data_h,
        "source_commit": args.source_commit,
        "dirty_diff_hash": args.dirty_hash if args.dirty_hash is not None else dirty_diff_hash(),
        "training_commit": git_commit(),
        "calibration_note": CALIBRATION_NOTE,
        "run_type": "analysis",
    }

    wandb_meta = {"id": None, "url": None, "name": None, "project": None, "entity": None}
    run = maybe_wandb_analysis(args, source_name, config)
    try:
        if run is not None:
            wandb_meta = wandb_run_identity(run)
            log_wandb_analysis(
                run,
                source_name=source_name,
                before=before,
                after=after,
                paired=paired,
                mean_dice_delta=mean_dice_delta,
            )
            # Refresh URL after logging in case the backend fills it late.
            wandb_meta = wandb_run_identity(run)
    finally:
        if run is not None:
            run.finish()

    summary = {
        "source_name": source_name,
        "source_sha256": source_sha_before,
        "source_unchanged": True,
        "expected_baseline_dice": expected,
        "before": before["summary"],
        "after": after["summary"],
        "mean_patient_dice_delta": mean_dice_delta,
        "n_patients_dice_improved": int(sum(r["dice_delta"] > 0 for r in paired)),
        "n_patients_dice_tied": int(sum(r["dice_delta"] == 0 for r in paired)),
        "n_patients_dice_worsened": int(sum(r["dice_delta"] < 0 for r in paired)),
        "calibration": calib_audit,
        "config": config,
        "recalibrated_checkpoint": str(ckpt_out),
        "recalibrated_checkpoint_sha256": file_sha256(ckpt_out),
        "wandb": wandb_meta,
        "caution": (
            "Diagnostic only; validation-selected historical checkpoints; "
            "single fold/seed; not clinical evidence; training-only recalibration."
        ),
    }

    atomic_write_json(out_dir / "bn_recalibration_summary.json", summary)
    atomic_write_json(
        out_dir / "patient_diagnostics.json",
        {
            "before_patients": before["patients"],
            "after_patients": after["patients"],
            "paired": paired,
            "split": "validation",
            "calibration_split": "train_only",
        },
    )
    atomic_write_json(
        out_dir / "experiment_identity.json",
        {"config": config, "source_name": source_name, "wandb": wandb_meta},
    )

    print(
        f"{source_name}: before_dice={before_dice:.6f} after_dice="
        f"{after['summary']['val_best/patient_dice']:.6f} "
        f"mean_delta={mean_dice_delta:.6f} "
        f"calib_batches={calib_audit['n_batches']} last_bs={calib_audit['last_batch_size']}"
        + (f" wandb={wandb_meta.get('id')}" if wandb_meta.get("id") else ""),
        flush=True,
    )
    return summary


def resolve_sources(args) -> dict[str, Path]:
    if args.cloud_paths:
        mapping = dict(DEFAULT_CLOUD_SOURCES)
    else:
        mapping = {k: Path(v) for k, v in DEFAULT_LOCAL_SOURCES.items()}
    if args.w0:
        mapping["W0"] = Path(args.w0)
    if args.ckpt_a:
        mapping["A"] = Path(args.ckpt_a)
    if args.ckpt_b:
        mapping["B"] = Path(args.ckpt_b)
    if args.ckpt_c:
        mapping["C"] = Path(args.ckpt_c)
    wanted = args.sources if args.sources else list(EXPECTED_BASELINE_DICE)
    return {name: mapping[name] for name in wanted}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=Path("/data/cache256"))
    parser.add_argument("--out", type=Path, required=True, help="new unique output root; refuse overwrite")
    parser.add_argument("--slices", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sources", nargs="+", choices=list(EXPECTED_BASELINE_DICE), default=None)
    parser.add_argument("--cloud-paths", action="store_true", help="use /runs/... campaign checkpoint paths")
    parser.add_argument("--w0", type=Path)
    parser.add_argument("--ckpt-a", type=Path)
    parser.add_argument("--ckpt-b", type=Path)
    parser.add_argument("--ckpt-c", type=Path)
    parser.add_argument("--source-commit", default=SOURCE_COMMIT_DEFAULT)
    parser.add_argument("--dirty-hash", default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="umd-fibroid")
    parser.add_argument("--wandb-entity", default="elvayu-stanford-university")
    parser.add_argument("--wandb-base-url", default=FORGE_WANDB_BASE_URL)
    parser.add_argument("--wandb-group", default="elva_20261116_bn_recalibration")
    args = parser.parse_args(argv)

    if args.slices % 2 != 1:
        parser.error("--slices must be odd")
    if not args.source_commit or args.source_commit == "unknown":
        raise ValueError("verified source_commit is required")
    if args.dirty_hash is not None and args.dirty_hash == "unknown":
        raise ValueError("verified dirty_hash is required when provided")

    out_root = Path(args.out)
    if out_root.exists() and any(out_root.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing output root: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    if args.wandb:
        configure_wandb(args)

    device = pick_device()
    sources = resolve_sources(args)
    started = time.time()
    results = {}
    for name, path in sources.items():
        results[name] = run_source(
            source_name=name,
            checkpoint_path=path,
            cache=args.cache,
            out_root=out_root,
            device=device,
            args=args,
        )

    manifest = {
        "diagnostic": "train_only_bn_recalibration",
        "results": {
            k: {
                "before_dice": v["before"]["val_best/patient_dice"],
                "after_dice": v["after"]["val_best/patient_dice"],
                "mean_patient_dice_delta": v["mean_patient_dice_delta"],
                "source_sha256": v["source_sha256"],
                "wandb": v.get("wandb"),
            }
            for k, v in results.items()
        },
        "elapsed_s": time.time() - started,
        "calibration_note": CALIBRATION_NOTE,
        "source_commit": args.source_commit,
        "dirty_diff_hash": args.dirty_hash if args.dirty_hash is not None else dirty_diff_hash(),
    }
    atomic_write_json(out_root / "bn_recalibration_manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    main()

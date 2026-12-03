"""Stage-2 channel-RSC-inspired pilot trainer (opt-in; does not alter legacy train.py).

Locked protocol: campaigns/elva_20261116/STAGE2_PLAN.md
- Arms: control / random5 / rsc5 (suppressor mode none/random5/rsc5)
- Same immutable W0, lr=1e-4, 12 epochs, frozen W0 BN running buffers (eval-only)
- W0 eligible for best.pt; validation-only; no test loading
- Durable local saves before W&B; RNG preserved around logging; one prediction pass per checkpoint
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SliceDataset, augment, load_cases, load_meta, split_patients
from .experiment import (
    SOURCE_COMMIT_DEFAULT,
    atomic_torch_save,
    atomic_write_json,
    dataset_cache_fingerprint,
    dirty_diff_hash,
    experiment_id,
    file_sha256,
    folds_manifest_hash,
    git_commit,
    split_hash,
)
from .frozen_bn import FrozenBNRunningStats, assert_bn_running_buffers_equal
from .losses import DiceBCELoss
from .model import UNet
from .rsc_suppress import (
    BATCH_GATE_FRACTION,
    CHANNEL_DROP_RATIO,
    RSC_ARMS,
    ChannelRSCSuppressor,
    arm_to_suppressor_mode,
)
from .train import (
    FORGE_WANDB_BASE_URL,
    capture_rng,
    configure_wandb,
    evaluate_cases,
    load_warm_start,
    maybe_wandb,
    pick_device,
    predict_volume,
    restore_loader_generator,
    restore_rng,
    soft_batch_dice,
)
from .validation_report import patient_record, summarize_records, training_size_cutoff

W0_EXPECTED_VAL_DICE = 0.5170988943
W0_EXPECTED_SHA256 = "b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3"
EXPECTED_N_TRAIN = 204
EXPECTED_N_VAL = 36
EXPECTED_N_TEST = 60

RESUME_REQUIRED_FIELDS = (
    "model",
    "optimizer",
    "epoch",
    "best_dice",
    "best_epoch",
    "rng",
    "numpy_seed_state",
    "loader_generator",
    "mask_stream",
    "frozen_bn_snapshot",
    "stream_digests",
    "gate_hashes",
    "experiment_id",
    "config",
)


def assert_finite_metric(value, label: str) -> None:
    if value is None:
        return
    if isinstance(value, (int, float, np.integer, np.floating)) and not np.isfinite(value):
        raise RuntimeError(f"non-finite {label}: {value!r}")


def assert_finite_array(array, label: str) -> None:
    if not np.isfinite(array).all():
        raise RuntimeError(f"non-finite array {label}")


def assert_finite_parameters(model, label: str) -> None:
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise RuntimeError(f"non-finite parameter {label}:{name}")


def assert_finite_gradients(model, label: str) -> None:
    for name, param in model.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"non-finite gradient {label}:{name}")


def digest_tensor_batch(images: torch.Tensor, targets: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(images.detach().cpu().contiguous().numpy().tobytes())
    h.update(b"|")
    h.update(targets.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def capture_stream_rng(loader_generator):
    return {
        "rng": capture_rng(),
        "numpy": np.random.get_state(),
        "loader_generator": loader_generator.get_state(),
    }


def restore_stream_rng(state, loader_generator):
    restore_rng(state["rng"])
    np.random.set_state(state["numpy"])
    restore_loader_generator(loader_generator, state["loader_generator"])


def wandb_log_preserving_rng(run, payload, *, step, loader_generator):
    """Log to W&B only after local durability; restore RNG even if logging fails."""
    if run is None:
        return
    state = capture_stream_rng(loader_generator)
    try:
        run.log(payload, step=step)
    except Exception as exc:  # noqa: BLE001
        print(f"W&B log failed (local metrics preserved): {exc}", flush=True)
    finally:
        restore_stream_rng(state, loader_generator)


def remapped_summary(summary: dict, phase: str) -> dict:
    """Rewrite legacy val_best/* keys to explicit best/* or final/* names."""
    out = {}
    for key, value in summary.items():
        if key.startswith("val_best/"):
            out[f"{phase}/{key[len('val_best/'):]}"] = value
        elif key in ("threshold", "detection_rule", "caution", "small_voxel_cutoff_from_training_q25"):
            out[f"{phase}/{key}"] = value
        else:
            out[f"{phase}/{key}"] = value
    return out


def rsc5_experiment_config(args, *, fold: int, split_ids_hash: str, folds_h, data_h, w0_sha) -> dict:
    mode = arm_to_suppressor_mode(args.arm)
    return {
        "method": f"standard_{args.arm}",
        "arm": args.arm,
        "suppressor_mode": mode,
        "slices": args.slices,
        "fold": fold,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "suppress": args.arm,
        "suppress_ratio": CHANNEL_DROP_RATIO if args.arm != "control" else 0.0,
        "score_type": (
            "signed_correct_class_logit_mean_present_classes"
            if args.arm == "rsc5"
            else ("none" if args.arm == "control" else "random_per_example")
        ),
        "mask_granularity": "per_example" if args.arm != "control" else "none",
        "batch_gate": (
            f"floor({BATCH_GATE_FRACTION}*B)_shared_random_indices"
            if args.arm != "control"
            else "none"
        ),
        "batch_gate_fraction": BATCH_GATE_FRACTION if args.arm != "control" else 0.0,
        "paper_sample_gate": "omitted_probability_drop_gate_not_used",
        "adaptation_label": "channel_RSC_inspired_binary_segmentation_adaptation",
        "frozen_bn_running_stats": True,
        "bn_affine_trainable": True,
        "normalization_source_sha256": w0_sha,
        "warm_start": str(args.warm_start),
        "warm_start_sha256": w0_sha,
        "w0_eligible_for_best": True,
        "amp": False,
        "no_augment": False,
        "run_type": args.run_type,
        "split_hash": split_ids_hash,
        "folds_hash": folds_h,
        "dataset_hash": data_h,
        "dataset_hash_kind": "folds_sha256_plus_npz_size_mtime_fingerprint",
        "preprocessing_version": "umd-cache256-v1",
        "source_commit": args.source_commit,
        "training_commit": args.source_commit if args.dirty_hash else git_commit(),
        "dirty_diff_hash": args.dirty_hash if args.dirty_hash is not None else dirty_diff_hash(),
        "mask_seed": args.mask_seed if args.mask_seed is not None else args.seed,
        "pilot": "rsc5_frozenbn_v1",
    }


def save_weight_checkpoint(model, path, *, epoch, val_dice, val_loss, exp_id, arm, kind: str):
    atomic_torch_save(
        {
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "epoch": epoch,
            "val_dice": val_dice,
            "val_loss": val_loss,
            "variant": "standard",
            "arm": arm,
            "experiment_id": exp_id,
            "checkpoint_kind": kind,
            "w0_eligible": True,
            "frozen_bn_running_stats": True,
        },
        path,
    )


def predict_all_checked(model, cases, n_slices, device, label: str) -> list[np.ndarray]:
    """One finite-checked prediction pass; caller reuses probabilities."""
    probs = []
    for case in cases:
        prob = predict_volume(model, case, n_slices, device)
        assert_finite_array(prob, f"{label}.{case['id']}.prob")
        probs.append(prob)
    return probs


def build_report_from_probabilities(cases, probabilities, train_cases, *, phase: str) -> dict:
    """Build patient records/summary/overlays from cached probabilities (no re-inference)."""
    cutoff = training_size_cutoff(train_cases)
    records = []
    for case, prob in zip(cases, probabilities):
        truth = case["myoma"].numpy()
        record = patient_record(case["id"], prob, truth, cutoff)
        record["foreground_fraction_gt"] = float(truth.mean())
        record["foreground_fraction_pred"] = float((prob >= 0.5).mean())
        assert_finite_metric(record["dice"], f"{phase}.{case['id']}.dice")
        assert_finite_metric(record["foreground_fraction_pred"], f"{phase}.{case['id']}.fg_pred")
        records.append(record)
    raw_summary = summarize_records(records, cutoff)
    for key, value in raw_summary.items():
        if isinstance(value, (int, float)):
            assert_finite_metric(value, f"{phase}.{key}")
    mean_pred_fg = float(np.mean([r["foreground_fraction_pred"] for r in records]))
    mean_gt_fg = float(np.mean([r["foreground_fraction_gt"] for r in records]))
    raw_summary["val_best/mean_foreground_fraction_pred"] = mean_pred_fg
    raw_summary["val_best/mean_foreground_fraction_gt"] = mean_gt_fg
    phase_summary = remapped_summary(raw_summary, phase)
    overlays = same_patient_overlay_specs(cases, probabilities)
    return {
        "summary": phase_summary,
        "summary_legacy_val_best": raw_summary,
        "patients": records,
        "patient_ids": [r["id"] for r in records],
        "probabilities": probabilities,
        "overlays": overlays,
        "phase": phase,
        "split": "validation",
    }


def same_patient_overlay_specs(cases, probabilities, max_overlays: int = 3) -> list[dict]:
    specs = []
    for case, prob in zip(cases, probabilities):
        if len(specs) >= max_overlays:
            break
        truth = case["myoma"].numpy()
        specs.append({"id": case["id"], "prob": prob, "truth": truth, "image": case["image"]})
    return specs


def build_wandb_overlays(overlay_specs: list[dict]):
    import wandb

    overlays = []
    for spec in overlay_specs:
        truth = spec["truth"]
        prob = spec["prob"]
        z = int(truth.sum(axis=(1, 2)).argmax())
        image = spec["image"][z].float().numpy()
        image = (image - image.min()) / max(float(image.max() - image.min()), 1e-8)
        assert_finite_array(image, f"overlay.{spec['id']}")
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


def collect_checkpoint_report(model, val_cases, train_cases, n_slices, device, frozen_bn, phase: str):
    """Single prediction pass + cached reuse for records/foreground/overlays."""
    frozen_bn.enforce(model)
    frozen_bn.assert_unchanged(model, label=f"{phase}.pre_eval")
    probs = predict_all_checked(model, val_cases, n_slices, device, label=phase)
    report = build_report_from_probabilities(val_cases, probs, train_cases, phase=phase)
    frozen_bn.assert_unchanged(model, label=f"{phase}.post_eval")
    return report


def require_resume_fields(ckpt: dict) -> None:
    missing = [k for k in RESUME_REQUIRED_FIELDS if k not in ckpt or ckpt[k] is None]
    if missing:
        raise RuntimeError(f"resume missing essential fields: {missing}")


def assert_best_checkpoint_consistent_with_last(best_meta: dict, last_ckpt: dict) -> None:
    """Fail closed if best.pt epoch/dice disagree with last.pt best_* provenance."""
    best_epoch = int(best_meta.get("epoch", -999))
    last_best_epoch = int(last_ckpt["best_epoch"])
    if best_epoch != last_best_epoch:
        raise RuntimeError(
            f"best.pt epoch {best_epoch} != last.pt best_epoch {last_best_epoch}; refusing to resume"
        )
    if "val_dice" not in best_meta or best_meta["val_dice"] is None:
        raise RuntimeError("best.pt missing val_dice; refusing to resume")
    best_dice = float(best_meta["val_dice"])
    last_best_dice = float(last_ckpt["best_dice"])
    if not (math.isfinite(best_dice) and math.isfinite(last_best_dice)):
        raise RuntimeError("non-finite best dice provenance on resume")
    if abs(best_dice - last_best_dice) > 1e-9:
        raise RuntimeError(
            f"best.pt val_dice {best_dice} != last.pt best_dice {last_best_dice}; refusing to resume"
        )


def wandb_run_meta(run, init_status: dict | None = None) -> dict:
    if run is None:
        meta = {"id": None, "url": None, "name": None, "entity": None, "project": None}
    else:
        url = getattr(run, "url", None)
        meta = {
            "id": getattr(run, "id", None),
            "url": url,
            "name": getattr(run, "name", None),
            "entity": getattr(run, "entity", None),
            "project": getattr(run, "project", None),
        }
    if init_status is not None:
        meta["init"] = init_status
    return meta


def init_wandb_preserving_rng(args, fold, config, exp_id, loader_generator):
    """Optional W&B init: restore RNG even on failure; never abort local training.

    Legacy ``maybe_wandb`` is unchanged. Stage-2 wraps it so init errors or RNG
    consumption cannot skip W0 checkpoints or desynchronize streams.
    """
    status = {
        "requested": bool(getattr(args, "wandb", False)),
        "ok": False,
        "fallback": False,
        "error": None,
    }
    state = capture_stream_rng(loader_generator)
    run = None
    try:
        run = maybe_wandb(args, fold, config, exp_id)
        if status["requested"] and run is None:
            status["fallback"] = True
            status["error"] = "maybe_wandb returned None"
            status["ok"] = False
        else:
            status["ok"] = True
            status["fallback"] = False
            status["error"] = None
    except Exception as exc:  # noqa: BLE001 — remote init must not kill local durability
        print(f"W&B init failed (continuing without remote logging): {exc}", flush=True)
        run = None
        status["ok"] = False
        status["fallback"] = True
        status["error"] = str(exc)
    finally:
        restore_stream_rng(state, loader_generator)
    return run, status


def train_arm(args, device):
    meta = load_meta(args.cache)
    fold = args.fold
    train_ids, val_ids, test_ids = split_patients(meta, fold, exclude_irregular=False)
    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise RuntimeError("split overlap detected")
    n_test_not_loaded = len(test_ids)
    if not args.limit_patients:
        if len(train_ids) != EXPECTED_N_TRAIN or len(val_ids) != EXPECTED_N_VAL or n_test_not_loaded != EXPECTED_N_TEST:
            raise RuntimeError(
                f"unexpected split sizes train/val/test="
                f"{len(train_ids)}/{len(val_ids)}/{n_test_not_loaded}; "
                f"expected {EXPECTED_N_TRAIN}/{EXPECTED_N_VAL}/{EXPECTED_N_TEST}"
            )
    if args.limit_patients:
        train_ids = train_ids[: args.limit_patients]
        val_ids = val_ids[: args.limit_patients]

    sh = split_hash(train_ids, val_ids, test_ids)
    folds_h = folds_manifest_hash(args.cache)
    data_h = dataset_cache_fingerprint(args.cache, train_ids + val_ids)
    w0_sha = file_sha256(args.warm_start)
    if w0_sha != W0_EXPECTED_SHA256 and not args.allow_any_w0:
        raise RuntimeError(f"W0 SHA mismatch: {w0_sha} != {W0_EXPECTED_SHA256}")

    config = rsc5_experiment_config(
        args, fold=fold, split_ids_hash=sh, folds_h=folds_h, data_h=data_h, w0_sha=w0_sha
    )
    config["n_test_patients_not_loaded"] = n_test_not_loaded
    exp_id = experiment_id(config)
    out_dir = Path(args.out) / exp_id / f"fold{fold}" if args.hashed_out else Path(args.out) / f"fold{fold}"

    identity_path = out_dir / "experiment_identity.json"
    finished = out_dir / "val_summary.json"
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    incomplete_markers = [last_path, out_dir / "log.csv", identity_path]
    if finished.exists() and identity_path.exists():
        prev = json.loads(identity_path.read_text())
        if prev.get("experiment_id") == exp_id:
            print(f"fold {fold}: matching experiment_id finished, skipping {exp_id}")
            return exp_id
        raise RuntimeError(f"Finished output exists with different identity: {identity_path}")
    if any(p.exists() for p in incomplete_markers) and not finished.exists():
        if not args.resume:
            raise RuntimeError(f"Incomplete run at {out_dir}; pass --resume or choose a new path")
        if not identity_path.exists():
            raise RuntimeError(f"Incomplete run at {out_dir} lacks experiment_identity.json")
        prev = json.loads(identity_path.read_text())
        if prev.get("experiment_id") != exp_id:
            raise RuntimeError("Incomplete run identity mismatch")

    out_dir.mkdir(parents=True, exist_ok=True)
    if not identity_path.exists():
        atomic_write_json(identity_path, {"experiment_id": exp_id, "config": config})

    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)

    train_cases = load_cases(args.cache, train_ids)
    val_cases = load_cases(args.cache, val_ids)
    # Deliberately do not load test_cases.

    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed + fold)
    train_dataset = SliceDataset(train_cases, args.slices)

    def make_loader(generator):
        return DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            generator=generator,
        )

    loader = make_loader(loader_generator)
    model = UNet(args.slices, variant="standard").to(device)
    warm_meta = load_warm_start(model, args.warm_start, device)
    atomic_write_json(out_dir / "warm_start.json", warm_meta)
    frozen_bn = FrozenBNRunningStats(model)
    frozen_bn.enforce(model)

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mask_seed = args.mask_seed if args.mask_seed is not None else args.seed
    suppressor = ChannelRSCSuppressor.from_arm(args.arm, mask_seed=mask_seed)
    use_suppress = arm_to_suppressor_mode(args.arm) != "none"

    start_epoch = 1
    best_dice, best_epoch = -1.0, -1
    wandb_id = None
    stream_digests: dict[str, list[str]] = {}
    gate_hashes: dict[str, list[str]] = {}
    final_val_dice = None
    final_val_loss = None
    recovered_completed_training = False

    if last_path.exists() and args.resume:
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        require_resume_fields(ckpt)
        if ckpt.get("experiment_id") != exp_id:
            raise RuntimeError("last.pt experiment_id mismatch; refusing to resume")
        if not best_path.is_file():
            raise RuntimeError("resume requires existing best.pt provenance")
        best_meta = torch.load(best_path, map_location="cpu", weights_only=False)
        if best_meta.get("experiment_id") != exp_id:
            raise RuntimeError("best.pt experiment_id mismatch on resume")
        assert_best_checkpoint_consistent_with_last(best_meta, ckpt)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_dice = float(ckpt["best_dice"])
        best_epoch = int(ckpt["best_epoch"])
        wandb_id = ckpt.get("wandb_id")
        restore_rng(ckpt["rng"])
        np.random.set_state(ckpt["numpy_seed_state"])
        loader_generator = torch.Generator()
        restore_loader_generator(loader_generator, ckpt["loader_generator"])
        loader = make_loader(loader_generator)
        suppressor.load_state_dict(ckpt["mask_stream"])
        assert_bn_running_buffers_equal(model, ckpt["frozen_bn_snapshot"], label="resume_ckpt")
        frozen_bn.reject_mismatch_on_resume(model)
        # require_resume_fields already rejected missing/None provenance.
        stream_digests = ckpt["stream_digests"]
        gate_hashes = ckpt["gate_hashes"]
        # Recover final metrics if training already finished but summary missing.
        if ckpt.get("final_val_dice") is not None:
            final_val_dice = float(ckpt["final_val_dice"])
            final_val_loss = float(ckpt.get("final_val_loss")) if ckpt.get("final_val_loss") is not None else None
        if int(ckpt["epoch"]) >= args.epochs:
            recovered_completed_training = True
            # Re-evaluate restored final weights so final_val_dice cannot remain None.
            model.eval()
            frozen_bn.enforce(model)
            recovered = evaluate_cases(model, val_cases, args.slices, device, criterion=criterion)
            final_val_dice = recovered["val/dice"]
            final_val_loss = recovered["val/loss"]
            assert_finite_metric(final_val_dice, "resume_recovered.final_val_dice")
            print(
                f"resume: training already complete through epoch {ckpt['epoch']}; "
                f"reevaluated final val/dice={final_val_dice:.6f}",
                flush=True,
            )
        else:
            print(f"resumed from epoch {ckpt['epoch']}", flush=True)

    args.wandb_id = args.wandb_id or wandb_id
    run, wandb_init_status = init_wandb_preserving_rng(args, fold, config, exp_id, loader_generator)
    loader = make_loader(loader_generator)
    wandb_meta = wandb_run_meta(run, init_status=wandb_init_status)

    train_started = time.time()
    log_path = out_dir / "log.csv"
    log_mode = "a" if log_path.exists() and (start_epoch > 1 or recovered_completed_training) else "w"

    try:
        with open(log_path, log_mode, newline="") as log_file:
            log = csv.writer(log_file)
            if log_mode == "w":
                log.writerow(
                    [
                        "epoch",
                        "train_loss",
                        "train_dice",
                        "val_loss",
                        "val_dice",
                        "mask_example_frac",
                        "mask_channel_frac",
                        "stream_digest",
                        "seconds",
                    ]
                )

            if start_epoch == 1 and not args.skip_epoch_zero and not recovered_completed_training:
                model.eval()
                frozen_bn.enforce(model)
                z0 = evaluate_cases(model, val_cases, args.slices, device, criterion=criterion)
                assert_finite_metric(z0["val/dice"], "epoch0.val_dice")
                assert_finite_metric(z0["val/loss"], "epoch0.val_loss")
                print(
                    f"fold {fold} epoch   0  val/loss {z0['val/loss']:.4f}  val/dice {z0['val/dice']:.4f}  "
                    f"(W0 eligible; n_val={len(val_cases)})",
                    flush=True,
                )
                delta = abs(z0["val/dice"] - args.expected_w0_val_dice)
                if not math.isfinite(z0["val/dice"]) or delta > 1e-4:
                    raise RuntimeError(
                        f"W0 validation parity failed: measured={z0['val/dice']} "
                        f"expected={args.expected_w0_val_dice} delta={delta}"
                    )
                best_dice, best_epoch = z0["val/dice"], 0
                # Durable local saves BEFORE remote logging.
                atomic_write_json(
                    out_dir / "w0_epoch0_val.json",
                    {
                        "measured_val_dice": z0["val/dice"],
                        "expected_val_dice": args.expected_w0_val_dice,
                        "abs_delta": delta,
                        "n_val_patients": len(val_cases),
                        "w0_eligible_for_best": True,
                    },
                )
                save_weight_checkpoint(
                    model,
                    best_path,
                    epoch=0,
                    val_dice=best_dice,
                    val_loss=z0["val/loss"],
                    exp_id=exp_id,
                    arm=args.arm,
                    kind="best",
                )
                log.writerow([0, "", "", f"{z0['val/loss']:.4f}", f"{z0['val/dice']:.4f}", "", "", "", "0"])
                log_file.flush()
                wandb_log_preserving_rng(
                    run,
                    {
                        "epoch": 0,
                        "val/loss": z0["val/loss"],
                        "val/dice": z0["val/dice"],
                        "dice": z0["val/dice"],
                        "best/val_dice": z0["val/dice"],
                        "phase": "pre_optimization_w0_eval",
                    },
                    step=0,
                    loader_generator=loader_generator,
                )

            for epoch in range(start_epoch, args.epochs + 1):
                start = time.time()
                suppressor.set_epoch(epoch)
                model.train()
                frozen_bn.enforce(model)
                running_loss, running_dice, steps = 0.0, 0.0, 0
                mask_ex, mask_ch = [], []
                epoch_batch_digests = []
                epoch_gate_hashes = []
                for images, targets in loader:
                    images, targets = augment(images, targets)
                    batch_digest = digest_tensor_batch(images, targets)
                    epoch_batch_digests.append(batch_digest)
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    suppressor.set_target(targets)
                    optimizer.zero_grad(set_to_none=True)
                    frozen_bn.enforce(model)
                    frozen_bn.assert_unchanged(model, label=f"epoch{epoch}.pre_forward")
                    logits = model(images, suppress_fn=suppressor if use_suppress else None)
                    frozen_bn.assert_unchanged(model, label=f"epoch{epoch}.pre_backward")
                    if use_suppress and suppressor.last_gate_hash is not None:
                        epoch_gate_hashes.append(suppressor.last_gate_hash)
                    loss = criterion(logits, targets)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError("Non-finite training logits")
                    loss.backward()
                    assert_finite_gradients(model, f"epoch{epoch}")
                    optimizer.step()
                    assert_finite_parameters(model, f"epoch{epoch}")
                    frozen_bn.enforce(model)
                    frozen_bn.assert_unchanged(model, label=f"epoch{epoch}.post_step")
                    running_loss += loss.item()
                    running_dice += soft_batch_dice(logits.detach(), targets)
                    steps += 1
                    if use_suppress:
                        mask_ex.append(float(suppressor.last_stats.get("realized_example_fraction", 0.0)))
                        mask_ch.append(float(suppressor.last_stats.get("realized_channel_fraction", 0.0)))

                stream_key = str(epoch)
                stream_digests[stream_key] = epoch_batch_digests
                gate_hashes[stream_key] = epoch_gate_hashes
                epoch_stream_digest = hashlib.sha256("|".join(epoch_batch_digests).encode()).hexdigest()[:16]

                train_loss = running_loss / max(steps, 1)
                train_dice = running_dice / max(steps, 1)
                model.eval()
                frozen_bn.enforce(model)
                val = evaluate_cases(model, val_cases, args.slices, device, criterion=criterion)
                val_dice, val_loss = val["val/dice"], val["val/loss"]
                assert_finite_metric(val_dice, f"epoch{epoch}.val_dice")
                assert_finite_metric(val_loss, f"epoch{epoch}.val_loss")
                final_val_dice = val_dice
                final_val_loss = val_loss
                seconds = time.time() - start
                mean_ex = float(np.mean(mask_ex)) if mask_ex else 0.0
                mean_ch = float(np.mean(mask_ch)) if mask_ch else 0.0

                improved = val_dice > best_dice
                if improved:
                    best_dice, best_epoch = val_dice, epoch
                    save_weight_checkpoint(
                        model,
                        best_path,
                        epoch=epoch,
                        val_dice=val_dice,
                        val_loss=val_loss,
                        exp_id=exp_id,
                        arm=args.arm,
                        kind="best",
                    )
                atomic_torch_save(
                    {
                        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "epoch": epoch,
                        "best_dice": best_dice,
                        "best_epoch": best_epoch,
                        "final_val_dice": final_val_dice,
                        "final_val_loss": final_val_loss,
                        "rng": capture_rng(),
                        "numpy_seed_state": np.random.get_state(),
                        "loader_generator": loader_generator.get_state(),
                        "mask_stream": suppressor.state_dict(),
                        "frozen_bn_snapshot": frozen_bn.snapshot,
                        "stream_digests": stream_digests,
                        "gate_hashes": gate_hashes,
                        "experiment_id": exp_id,
                        "wandb_id": getattr(run, "id", None) if run is not None else None,
                        "config": config,
                    },
                    last_path,
                )
                log.writerow(
                    [
                        epoch,
                        f"{train_loss:.4f}",
                        f"{train_dice:.4f}",
                        f"{val_loss:.4f}",
                        f"{val_dice:.4f}",
                        f"{mean_ex:.4f}",
                        f"{mean_ch:.4f}",
                        epoch_stream_digest,
                        f"{seconds:.0f}",
                    ]
                )
                log_file.flush()
                print(
                    f"fold {fold} epoch {epoch:3d}  train/loss {train_loss:.4f}  train/dice {train_dice:.4f}  "
                    f"val/loss {val_loss:.4f}  val/dice {val_dice:.4f}  mask_ex {mean_ex:.3f}  "
                    f"stream {epoch_stream_digest}  {seconds:.0f}s",
                    flush=True,
                )
                # Remote logging only after durable local checkpoint/CSV writes.
                wandb_log_preserving_rng(
                    run,
                    {
                        "epoch": epoch,
                        "train/loss": train_loss,
                        "train/dice": train_dice,
                        "val/loss": val_loss,
                        "val/dice": val_dice,
                        "dice": val_dice,
                        "best/val_dice": best_dice,
                        "mask/realized_example_fraction": mean_ex,
                        "mask/realized_channel_fraction": mean_ch,
                        "stream/epoch_digest": epoch_stream_digest,
                        "time/epoch_seconds": seconds,
                        "time/elapsed_seconds": time.time() - train_started,
                        "suppress/mode": args.arm,
                    },
                    step=epoch,
                    loader_generator=loader_generator,
                )

        if final_val_dice is None:
            # Safety net: evaluate current (restored/final) weights.
            model.eval()
            frozen_bn.enforce(model)
            recovered = evaluate_cases(model, val_cases, args.slices, device, criterion=criterion)
            final_val_dice = recovered["val/dice"]
            final_val_loss = recovered["val/loss"]
            assert_finite_metric(final_val_dice, "safety_net.final_val_dice")

        save_weight_checkpoint(
            model,
            out_dir / "final.pt",
            epoch=args.epochs if not recovered_completed_training else max(args.epochs, start_epoch - 1),
            val_dice=final_val_dice,
            val_loss=final_val_loss,
            exp_id=exp_id,
            arm=args.arm,
            kind="final",
        )
        # Keep last.pt final metrics populated even on recovered-complete resume.
        if last_path.exists():
            last_blob = torch.load(last_path, map_location="cpu", weights_only=False)
            last_blob["final_val_dice"] = final_val_dice
            last_blob["final_val_loss"] = final_val_loss
            atomic_torch_save(last_blob, last_path)

        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"])
        model.eval()
        frozen_bn.enforce(model)
        best_report = collect_checkpoint_report(
            model, val_cases, train_cases, args.slices, device, frozen_bn, phase="best"
        )

        final_ckpt = torch.load(out_dir / "final.pt", map_location=device, weights_only=False)
        model.load_state_dict(final_ckpt["model"])
        model.eval()
        frozen_bn.enforce(model)
        final_report = collect_checkpoint_report(
            model, val_cases, train_cases, args.slices, device, frozen_bn, phase="final"
        )

        if best_report["patient_ids"] != final_report["patient_ids"]:
            raise RuntimeError("best/final patient ID lists diverge")
        if best_report["patient_ids"] != [c["id"] for c in val_cases]:
            raise RuntimeError("validation patient ID order mismatch")

        bn_audit = {
            "frozen_bn_unchanged_best": True,
            "frozen_bn_unchanged_final": True,
            "n_bn_buffers": len(frozen_bn.snapshot),
        }
        wandb_meta = wandb_run_meta(run, init_status=wandb_init_status)
        atomic_write_json(
            out_dir / "validation_diagnostics.json",
            {
                "best": {
                    "summary": best_report["summary"],
                    "patients": best_report["patients"],
                    "patient_ids": best_report["patient_ids"],
                    "overlay_patient_ids": [s["id"] for s in best_report["overlays"]],
                },
                "final": {
                    "summary": final_report["summary"],
                    "patients": final_report["patients"],
                    "patient_ids": final_report["patient_ids"],
                    "overlay_patient_ids": [s["id"] for s in final_report["overlays"]],
                },
                "bn_audit": bn_audit,
                "split": "validation",
                "n_test_patients_not_loaded": n_test_not_loaded,
                "wandb": wandb_meta,
            },
        )
        atomic_write_json(
            out_dir / "stream_parity.json",
            {
                "stream_digests": stream_digests,
                "gate_hashes": gate_hashes,
                "mask_stream_definition": suppressor.definition(),
            },
        )
        final_summary = {
            "experiment_id": exp_id,
            "fold": fold,
            "arm": args.arm,
            "suppressor_mode": arm_to_suppressor_mode(args.arm),
            "best_epoch": best_epoch,
            "best_val_dice": best_dice,
            "final_epoch": args.epochs,
            "final_val_dice": final_val_dice,
            "best_includes_w0": True,
            "best_diagnostics": best_report["summary"],
            "final_diagnostics": final_report["summary"],
            "patient_ids": best_report["patient_ids"],
            "bn_audit": bn_audit,
            "completion_status": "complete",
            "validation_only": True,
            "config": config,
            "warm_start": warm_meta,
            "adaptation_label": "channel_RSC_inspired_binary_segmentation_adaptation",
            "wandb": wandb_meta,
            "recovered_completed_training": recovered_completed_training,
        }
        atomic_write_json(out_dir / "val_summary.json", final_summary)

        if run is not None:
            state = capture_stream_rng(loader_generator)
            try:
                best_images = build_wandb_overlays(best_report["overlays"])
                final_images = build_wandb_overlays(final_report["overlays"])
                payload = {
                    "phase": "best_and_final_diagnostics",
                    "best/overlays": best_images,
                    "final/overlays": final_images,
                }
                for key, value in best_report["summary"].items():
                    if isinstance(value, (int, float)):
                        payload[key] = value
                for key, value in final_report["summary"].items():
                    if isinstance(value, (int, float)):
                        payload[key] = value
                run.log(payload, step=args.epochs + 1)
                run.summary["best_epoch"] = best_epoch
                run.summary["best_val_dice"] = best_dice
                run.summary["final_val_dice"] = final_val_dice
                run.summary["experiment_id"] = exp_id
                run.summary["completion_status"] = "complete"
                run.summary["adaptation_label"] = final_summary["adaptation_label"]
                run.summary["wandb_id"] = wandb_meta.get("id")
                for key, value in best_report["summary"].items():
                    if isinstance(value, (int, float)):
                        run.summary[key] = value
                for key, value in final_report["summary"].items():
                    if isinstance(value, (int, float)):
                        run.summary[key] = value
            except Exception as exc:  # noqa: BLE001 — metrics already on disk
                print(f"W&B media/logging failed after metrics persisted: {exc}", flush=True)
            finally:
                restore_stream_rng(state, loader_generator)
    finally:
        if run is not None:
            try:
                run.finish()
            except Exception as exc:  # noqa: BLE001
                print(f"W&B run.finish failed (metrics preserved): {exc}", flush=True)
    return exp_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=RSC_ARMS, required=True)
    parser.add_argument("--slices", type=int, default=1)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=Path("/data/cache256"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hashed-out", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mask-seed", type=int, default=None, help="dedicated mask RNG base seed")
    parser.add_argument("--warm-start", type=Path, required=True)
    parser.add_argument("--allow-any-w0", action="store_true", help="tests only; skip W0 SHA gate")
    parser.add_argument("--expected-w0-val-dice", type=float, default=W0_EXPECTED_VAL_DICE)
    parser.add_argument("--limit-patients", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-epoch-zero", action="store_true")
    parser.add_argument("--run-type", default="train", choices=["smoke_test", "train", "analysis"])
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="umd-fibroid")
    parser.add_argument("--wandb-entity", default="elvayu-stanford-university")
    parser.add_argument("--wandb-base-url", default=FORGE_WANDB_BASE_URL)
    parser.add_argument("--wandb-group", default="elva_20261116_rsc5_frozenbn_v1")
    parser.add_argument("--wandb-id", default=None)
    parser.add_argument("--source-commit", default=SOURCE_COMMIT_DEFAULT)
    parser.add_argument("--dirty-hash", default=None)
    args = parser.parse_args(argv)
    if args.slices % 2 != 1:
        parser.error("--slices must be odd")
    if args.wandb:
        configure_wandb(args)
    device = pick_device()
    print(
        f"device={device} arm={args.arm} mode={arm_to_suppressor_mode(args.arm)} "
        f"lr={args.lr} epochs={args.epochs} frozen_bn=eval_only out={args.out}",
        flush=True,
    )
    train_arm(args, device)


if __name__ == "__main__":
    main()

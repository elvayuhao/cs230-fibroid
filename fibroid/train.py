"""Train and evaluate U-Net baselines with optional Elva suppression pilots.

Baseline-compatible defaults match the published Kuba implementation.
Suppression (`--suppress`) and warm-start are opt-in Elva extensions.

    python -m fibroid.train --slices 1 --model standard --folds 0
    python -m fibroid.train --slices 1 --model standard --suppress random \\
        --warm-start path/to/w0.pt --additional-epochs 15 --validation-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SliceDataset, augment, context_indices, load_cases, load_meta, split_patients
from .experiment import (
    SOURCE_COMMIT_DEFAULT,
    atomic_torch_save,
    atomic_write_json,
    dataset_cache_fingerprint,
    experiment_config,
    experiment_id,
    file_sha256,
    folds_manifest_hash,
    split_hash,
)
from .losses import DiceBCELoss
from .metrics import THRESHOLDS, dice_score, false_positive_counts, lesion_scores
from .model import VARIANTS, UNet
from .suppress import SUPPRESS_MODES, BottleneckSuppressor
from .validation_report import make_validation_report

FORGE_WANDB_BASE_URL = "https://api.forge.coreweave.com"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def capture_rng():
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _as_cpu_byte_tensor(t):
    """RNG / generator state tensors must be CPU ByteTensors for set_*_state."""
    if t is None:
        return None
    if torch.is_tensor(t):
        return t.detach().to("cpu")
    return t


def restore_rng(state):
    torch.set_rng_state(_as_cpu_byte_tensor(state["torch"]))
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        cuda_states = state["cuda"]
        torch.cuda.set_rng_state_all([_as_cpu_byte_tensor(s) for s in cuda_states])


def restore_loader_generator(generator, state):
    generator.set_state(_as_cpu_byte_tensor(state))
    return generator


def configure_wandb(args):
    os.environ["WANDB_BASE_URL"] = args.wandb_base_url or FORGE_WANDB_BASE_URL
    if args.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)
    os.environ.setdefault("WANDB_PROJECT", args.wandb_project)


def maybe_wandb(args, fold, config, exp_id):
    if not args.wandb:
        return None
    import wandb

    configure_wandb(args)
    init_kwargs = {
        "project": args.wandb_project,
        "entity": args.wandb_entity,
        "name": f"{exp_id}",
        "group": args.wandb_group or f"elva_campaign_{config['method']}_s{args.slices}",
        "job_type": args.run_type,
        "config": config,
        "reinit": True,
        "resume": "allow" if args.wandb_id else None,
        "id": args.wandb_id,
    }
    try:
        init_kwargs["settings"] = wandb.Settings(base_url=os.environ.get("WANDB_BASE_URL"))
    except TypeError:
        pass
    run = wandb.init(**{k: v for k, v in init_kwargs.items() if v is not None})
    try:
        wandb.define_metric("epoch")
        wandb.define_metric("*", step_metric="epoch")
    except Exception:
        pass
    return run


def scheduled_keep_prob(epoch, epochs, final_keep_prob):
    if epochs <= 1:
        return final_keep_prob
    progress = (epoch - 1) / (epochs - 1)
    return 1.0 - progress * (1.0 - final_keep_prob)


@torch.no_grad()
def predict_volume(model, case, n_slices, device, batch_size=32):
    model.eval()
    context = context_indices(case["image"].shape[0], n_slices)
    probs = []
    for rows in context.split(batch_size):
        inputs = case["image"][rows].float().to(device)
        probs.append(torch.sigmoid(model(inputs))[:, 0].cpu())
    return torch.cat(probs).numpy()


@torch.no_grad()
def evaluate_cases(model, cases, n_slices, device, criterion=None, batch_size=32):
    """Single pass: mean patient Dice and optional mean val loss."""
    model.eval()
    dices = []
    total_loss, n = 0.0, 0
    center = n_slices // 2
    for case in cases:
        context = context_indices(case["image"].shape[0], n_slices)
        truth = case["myoma"].numpy()
        target_vol = case["myoma"].float()
        probs = []
        for rows in context.split(batch_size):
            images = case["image"][rows].float().to(device)
            logits = model(images)
            probs.append(torch.sigmoid(logits)[:, 0].cpu())
            if criterion is not None:
                targets = target_vol[rows[:, center]].unsqueeze(1).to(device)
                total_loss += criterion(logits, targets).item() * rows.shape[0]
                n += rows.shape[0]
        prob = torch.cat(probs).numpy()
        dices.append(dice_score(prob >= 0.5, truth))
    out = {"val/dice": float(np.mean(dices))}
    if criterion is not None:
        out["val/loss"] = total_loss / max(n, 1)
    return out


def test_metrics(model, cases, n_slices, device):
    patients, lesions = [], []
    for case in cases:
        prob = predict_volume(model, case, n_slices, device)
        truth = case["myoma"].numpy()
        patients.append(
            {
                "id": case["id"],
                "dice": dice_score(prob >= 0.5, truth),
                "false_positives": false_positive_counts(prob, truth),
            }
        )
        for voxels, score in lesion_scores(prob, truth):
            lesions.append({"patient": case["id"], "volume_ml": voxels * case["voxel_ml"], "score": score})
    return {"thresholds": THRESHOLDS.tolist(), "patients": patients, "lesions": lesions}


def build_model(args):
    return UNet(
        args.slices,
        variant=args.model,
        dropblock_keep_prob=args.dropblock_keep_prob,
        dropblock_size=args.dropblock_size,
        skip_drop_prob=args.skip_drop_prob,
        dropout_p=args.dropout_p,
    )


def soft_batch_dice(logits, targets, smooth=1.0):
    prob = torch.sigmoid(logits.float())
    target_f = targets.float()
    intersection = (prob * target_f).sum()
    return float(((2 * intersection + smooth) / (prob.sum() + target_f.sum() + smooth)).item())


def load_warm_start(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=True)
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "source_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "source_val_dice": ckpt.get("val_dice") if isinstance(ckpt, dict) else None,
        "load_mode": "warm_start_weights_only",
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def train_fold(args, fold, meta, device):
    train_ids, val_ids, test_ids = split_patients(meta, fold, exclude_irregular=args.exclude_irregular)
    if args.limit_patients:
        train_ids, val_ids, test_ids = [ids[: args.limit_patients] for ids in (train_ids, val_ids, test_ids)]
    sh = split_hash(train_ids, val_ids, test_ids)
    folds_h = folds_manifest_hash(args.cache)
    data_h = dataset_cache_fingerprint(args.cache, train_ids + val_ids + test_ids)
    w0_sha = file_sha256(args.warm_start) if args.warm_start else None

    method = f"{args.model}_{args.suppress}" if args.suppress != "none" else args.model
    total_epochs = args.additional_epochs if (args.warm_start and args.additional_epochs) else args.epochs
    config = experiment_config(
        method=method,
        slices=args.slices,
        fold=fold,
        seed=args.seed,
        epochs=total_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        suppress=args.suppress,
        suppress_ratio=args.suppress_ratio,
        suppress_schedule={"type": "constant", "ratio": args.suppress_ratio},
        warm_start=str(args.warm_start) if args.warm_start else None,
        warm_start_sha256=w0_sha,
        additional_epochs=args.additional_epochs,
        exclude_irregular=args.exclude_irregular,
        dropblock_keep_prob=args.dropblock_keep_prob,
        dropblock_size=args.dropblock_size,
        skip_drop_prob=args.skip_drop_prob,
        dropout_p=args.dropout_p,
        run_type=args.run_type,
        split_ids_hash=sh,
        folds_hash=folds_h,
        dataset_hash=data_h,
        amp=args.amp,
        no_augment=args.no_augment,
        source_commit=args.source_commit,
        training_commit=args.source_commit if args.dirty_hash else None,
        dirty_hash=args.dirty_hash,
    )
    exp_id = experiment_id(config)
    out_dir = Path(args.out) / exp_id / f"fold{fold}" if args.hashed_out else Path(args.out) / f"fold{fold}"

    identity_path = out_dir / "experiment_identity.json"
    finished = out_dir / "val_summary.json"
    incomplete_markers = [out_dir / "last.pt", out_dir / "log.csv", identity_path]

    # Identity / overwrite guards BEFORE creating or mutating outputs.
    if finished.exists() and identity_path.exists():
        prev = json.loads(identity_path.read_text())
        if prev.get("experiment_id") == exp_id:
            print(f"fold {fold}: matching experiment_id finished, skipping {exp_id}")
            return exp_id
        raise RuntimeError(f"Finished output exists with different identity: {identity_path}")

    if any(p.exists() for p in incomplete_markers) and not finished.exists():
        if not args.resume:
            raise RuntimeError(
                f"Incomplete run exists at {out_dir}. Pass --resume to continue, "
                "or choose a new hashed output path. Refusing to overwrite."
            )
        if identity_path.exists():
            prev = json.loads(identity_path.read_text())
            if prev.get("experiment_id") != exp_id:
                raise RuntimeError(
                    f"Incomplete run identity mismatch at {identity_path}: "
                    f"{prev.get('experiment_id')} != {exp_id}"
                )
        else:
            raise RuntimeError(f"Incomplete run at {out_dir} lacks experiment_identity.json")

    out_dir.mkdir(parents=True, exist_ok=True)
    if not identity_path.exists():
        atomic_write_json(identity_path, {"experiment_id": exp_id, "config": config})

    torch.manual_seed(args.seed + fold)
    np.random.seed(args.seed + fold)

    train_cases, val_cases, test_cases = (
        load_cases(args.cache, train_ids),
        load_cases(args.cache, val_ids),
        load_cases(args.cache, test_ids),
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed + fold)
    train_dataset = SliceDataset(train_cases, args.slices)

    def make_loader(generator):
        return DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            generator=generator,
        )

    loader = make_loader(loader_generator)
    print(
        f"fold {fold}: exp={exp_id} model={args.model} suppress={args.suppress}  "
        f"{len(train_cases)}/{len(val_cases)}/{len(test_cases)} patients",
        flush=True,
    )

    model = build_model(args).to(device)
    warm_meta = None
    if args.warm_start:
        warm_meta = load_warm_start(model, args.warm_start, device)
        atomic_write_json(out_dir / "warm_start.json", warm_meta)
        print(f"warm-start weights-only from {args.warm_start} sha256={w0_sha}", flush=True)

    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    suppressor = BottleneckSuppressor(args.suppress, args.suppress_ratio)
    use_suppress = args.suppress != "none"

    start_epoch = 1
    best_dice, best_epoch = -1.0, 0
    wandb_id = None
    last_path = out_dir / "last.pt"
    if last_path.exists() and args.resume:
        # Always load resume blobs on CPU so RNG/generator ByteTensors stay CPU.
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt.get("experiment_id") != exp_id:
            raise RuntimeError("last.pt experiment_id mismatch; refusing to resume")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") and args.amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_dice = ckpt["best_dice"]
        best_epoch = ckpt["best_epoch"]
        wandb_id = ckpt.get("wandb_id")
        restore_rng(ckpt["rng"])
        if "numpy_seed_state" in ckpt:
            np.random.set_state(ckpt["numpy_seed_state"])
        if ckpt.get("loader_generator") is not None:
            loader_generator = torch.Generator()
            restore_loader_generator(loader_generator, ckpt["loader_generator"])
            loader = make_loader(loader_generator)
        print(f"resumed from epoch {ckpt['epoch']}", flush=True)

    args.wandb_id = args.wandb_id or wandb_id
    run = maybe_wandb(args, fold, config, exp_id)
    train_started = time.time()
    log_path = out_dir / "log.csv"
    log_mode = "a" if log_path.exists() and start_epoch > 1 else "w"

    try:
        with open(log_path, log_mode, newline="") as log_file:
            log = csv.writer(log_file)
            if log_mode == "w":
                log.writerow(
                    ["epoch", "train_loss", "train_dice", "val_loss", "val_dice", "keep_prob", "seconds"]
                )

            # Epoch 0: evaluate warm-start / initial weights on full validation set
            # BEFORE any optimizer step (selection uses validation only).
            if start_epoch == 1 and not args.skip_epoch_zero:
                model.eval()
                z0 = evaluate_cases(model, val_cases, args.slices, device, criterion=criterion)
                print(
                    f"fold {fold} epoch   0  val/loss {z0['val/loss']:.4f}  val/dice {z0['val/dice']:.4f}  "
                    f"(pre-optimization; n_val={len(val_cases)})",
                    flush=True,
                )
                log.writerow([0, "", "", f"{z0['val/loss']:.4f}", f"{z0['val/dice']:.4f}", "", "0"])
                log_file.flush()
                if run is not None:
                    run.log(
                        {
                            "epoch": 0,
                            "val/loss": z0["val/loss"],
                            "val/dice": z0["val/dice"],
                            "dice": z0["val/dice"],
                            "phase": "pre_optimization_w0_eval",
                            "n_val_patients": len(val_cases),
                        },
                        step=0,
                    )
                if args.expected_w0_val_dice is not None:
                    delta = abs(z0["val/dice"] - args.expected_w0_val_dice)
                    atomic_write_json(
                        out_dir / "w0_epoch0_val.json",
                        {
                            "measured_val_dice": z0["val/dice"],
                            "expected_val_dice": args.expected_w0_val_dice,
                            "abs_delta": delta,
                            "n_val_patients": len(val_cases),
                        },
                    )
                    print(
                        f"W0 epoch-0 val/dice={z0['val/dice']:.10f} expected={args.expected_w0_val_dice:.10f} "
                        f"abs_delta={delta:.6g}",
                        flush=True,
                    )
                    if delta > 1e-4:
                        raise RuntimeError("W0 validation parity failed; investigate before optimizing")

            for epoch in range(start_epoch, total_epochs + 1):
                start = time.time()
                keep_prob = scheduled_keep_prob(epoch, max(args.epochs, total_epochs), args.dropblock_keep_prob)
                model.set_keep_prob(keep_prob)
                model.train()
                running_loss, running_dice, steps = 0.0, 0.0, 0
                for images, targets in loader:
                    if not args.no_augment:
                        images, targets = augment(images, targets)
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    suppressor.set_target(targets)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                        logits = model(images, suppress_fn=suppressor if use_suppress else None)
                        loss = criterion(logits, targets)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss; stopping this run")
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    running_loss += loss.item()
                    running_dice += soft_batch_dice(logits.detach(), targets)
                    steps += 1

                train_loss = running_loss / max(steps, 1)
                train_dice = running_dice / max(steps, 1)
                val = evaluate_cases(model, val_cases, args.slices, device, criterion=criterion)
                val_dice, val_loss = val["val/dice"], val["val/loss"]
                seconds = time.time() - start
                elapsed = time.time() - train_started
                log.writerow(
                    [
                        epoch,
                        f"{train_loss:.4f}",
                        f"{train_dice:.4f}",
                        f"{val_loss:.4f}",
                        f"{val_dice:.4f}",
                        f"{keep_prob:.4f}",
                        f"{seconds:.0f}",
                    ]
                )
                log_file.flush()
                print(
                    f"fold {fold} epoch {epoch:3d}  train/loss {train_loss:.4f}  train/dice {train_dice:.4f}  "
                    f"val/loss {val_loss:.4f}  val/dice {val_dice:.4f}  {seconds:.0f}s",
                    flush=True,
                )
                if run is not None:
                    payload = {
                        "epoch": epoch,
                        "train/loss": train_loss,
                        "train/dice": train_dice,
                        "val/loss": val_loss,
                        "val/dice": val_dice,
                        "dice": val_dice,
                        "best/val_dice": max(best_dice, val_dice),
                        "train/keep_prob": keep_prob,
                        "time/epoch_seconds": seconds,
                        "time/elapsed_seconds": elapsed,
                        "suppress/mode": args.suppress,
                        "suppress/ratio": args.suppress_ratio,
                        "suppress/dropped": suppressor.last_stats.get("dropped", 0),
                    }
                    run.log(payload, step=epoch)

                improved = val_dice > best_dice
                if improved:
                    best_dice, best_epoch = val_dice, epoch
                    atomic_torch_save(
                        {
                            "model": model.state_dict(),
                            "epoch": epoch,
                            "val_dice": val_dice,
                            "val_loss": val_loss,
                            "variant": args.model,
                            "experiment_id": exp_id,
                        },
                        out_dir / "best.pt",
                    )
                atomic_torch_save(
                    {
                        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict() if args.amp else None,
                        "epoch": epoch,
                        "best_dice": best_dice,
                        "best_epoch": best_epoch,
                        "rng": capture_rng(),
                        "numpy_seed_state": np.random.get_state(),
                        "loader_generator": loader_generator.get_state(),
                        "experiment_id": exp_id,
                        "wandb_id": getattr(run, "id", None) if run is not None else None,
                        "config": config,
                    },
                    last_path,
                )
                if (not improved) and epoch - best_epoch >= args.patience:
                    print(f"fold {fold}: early stop after {args.patience} epochs without val improvement")
                    break

        checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        diagnostics = make_validation_report(
            model, val_cases, train_cases, args.slices, device, predict_volume, run
        )
        atomic_write_json(out_dir / "validation_diagnostics.json", diagnostics)
        # Validation-only summary for selection; outer test is optional and labeled.
        val_summary = {
            "experiment_id": exp_id,
            "fold": fold,
            "best_epoch": best_epoch,
            "best_val_dice": best_dice,
            "completion_status": "complete",
            "validation_only": True,
            "config": config,
            "warm_start": warm_meta,
            "validation_diagnostics": diagnostics["summary"],
        }
        atomic_write_json(out_dir / "val_summary.json", val_summary)

        if not args.validation_only:
            checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            results = test_metrics(model, test_cases, args.slices, device)
            results.update(
                fold=fold,
                model=args.model,
                n_slices=args.slices,
                experiment_id=exp_id,
                best_epoch=best_epoch,
                best_val_dice=best_dice,
                evaluation_label="exploratory_outer_test_already_viewed_protocol",
            )
            (out_dir / "test.json").write_text(json.dumps(results))
            test_dice = float(np.mean([p["dice"] for p in results["patients"]]))
            print(f"fold {fold}: best_val_dice {best_dice:.4f} exploratory_test_dice {test_dice:.4f}")
            if run is not None:
                run.summary["test_dice_exploratory"] = test_dice

        if run is not None:
            run.summary["best_epoch"] = best_epoch
            run.summary["best_val_dice"] = best_dice
            run.summary["experiment_id"] = exp_id
            run.summary["completion_status"] = "complete"
    finally:
        if run is not None:
            run.finish()
    return exp_id


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slices", type=int, required=True, help="adjacent input channels (odd); center-slice target")
    parser.add_argument("--model", choices=VARIANTS, default="standard")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("data/umd/cache256"))
    parser.add_argument("--out", type=Path, help="output root")
    parser.add_argument("--hashed-out", action="store_true", help="nest outputs under config-hash experiment id")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--additional-epochs", type=int, help="epochs after warm-start (matched A/B/C budget)")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--amp", action="store_true", help="optional mixed precision (off by default)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--exclude-irregular", action="store_true")
    parser.add_argument("--limit-patients", type=int)
    parser.add_argument("--dropblock-keep-prob", type=float, default=0.9)
    parser.add_argument("--dropblock-size", type=int, default=7)
    parser.add_argument("--skip-drop-prob", type=float, default=0.25)
    parser.add_argument("--dropout-p", type=float, default=0.1)
    parser.add_argument("--suppress", choices=SUPPRESS_MODES, default="none")
    parser.add_argument("--suppress-ratio", type=float, default=0.25)
    parser.add_argument("--warm-start", type=Path, help="immutable W0 weights (weights-only load)")
    parser.add_argument("--resume", action="store_true", help="full resume from last.pt when identity matches")
    parser.add_argument("--validation-only", action="store_true", help="do not score outer test during tuning")
    parser.add_argument("--skip-epoch-zero", action="store_true", help="skip pre-optimization validation log")
    parser.add_argument(
        "--expected-w0-val-dice",
        type=float,
        default=None,
        help="if set, compare epoch-0 val Dice to this recorded value",
    )
    parser.add_argument("--run-type", default="train", choices=["smoke_test", "train", "evaluation", "analysis"])
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="umd-fibroid")
    parser.add_argument("--wandb-entity", default="elvayu-stanford-university")
    parser.add_argument("--wandb-base-url", default=FORGE_WANDB_BASE_URL)
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-id", default=None)
    parser.add_argument("--source-commit", default=SOURCE_COMMIT_DEFAULT)
    parser.add_argument(
        "--dirty-hash",
        default=None,
        help="precomputed dirty_diff_hash from the launch machine (required on Modal; no .git there)",
    )
    args = parser.parse_args()
    if args.slices % 2 != 1:
        parser.error("--slices must be odd")
    args.out = args.out or Path(f"runs/{args.model}_s{args.slices}")
    if args.hashed_out is False and (args.suppress != "none" or args.warm_start):
        args.hashed_out = True
    # Equal-budget pilots: never early-stop before the matched additional epoch budget.
    if args.warm_start and args.additional_epochs is not None:
        if args.patience < args.additional_epochs:
            print(
                f"raising patience {args.patience} -> {args.additional_epochs} to match additional-epochs budget",
                flush=True,
            )
            args.patience = args.additional_epochs
    if args.wandb:
        configure_wandb(args)

    meta = load_meta(args.cache)
    device = pick_device()
    print(f"device={device} model={args.model} slices={args.slices} suppress={args.suppress} out={args.out}")
    for fold in args.folds if args.folds is not None else range(meta["n_folds"]):
        train_fold(args, fold, meta, device)


if __name__ == "__main__":
    main()

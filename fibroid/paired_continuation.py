"""Isolated v2 runner: fail closed on batch pairing before optimizer updates.

No launch/budget logic here, no implicit resume, no writes to input data. Tiny
CPU tests exercise the same train_arm loop; production entry enforces the fixed
protocol separately. Legacy continuation/augmentation defaults are unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .continuation import (AnatomySlices, AnatomyUNet, load_w0, evaluate,
    export_qualitative, numeric_summary, serial_report, suppressed, ENTITY, PROJECT, BASE)
from .data import load_meta, split_patients
from .experiment import atomic_write_json, file_sha256, split_hash
from .frozen_bn import FrozenBNRunningStats
from .losses import DiceBCELoss
from .paired_augmentation import (VERSION, MATCHED_KEYS, paired_augment,
    assert_matched_center, numerical_environment, require_pinned_remote_cpu)
from .rsc_suppress import ChannelRSCSuppressor, select_gated_indices, gate_indices_hash
from .train import capture_rng, restore_rng
from .train_rsc5 import (W0_EXPECTED_SHA256, W0_EXPECTED_VAL_DICE,
    assert_finite_gradients, assert_finite_parameters)

ARMS = ("control", "anatomy", "context3", "rsc_continuous", "rsc_schedule")
PILOT = "paired_repair_v2"


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def source_digest():
    h = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


@contextmanager
def isolated_rng():
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def validate_split(split, expected_counts=None):
    if set(split) != {"train", "validation", "test_not_loaded"}:
        raise ValueError("Explicit training/validation/unopened-test split required")
    groups = [split[k] for k in ("train", "validation", "test_not_loaded")]
    if expected_counts is not None and tuple(map(len, groups)) != tuple(expected_counts):
        raise ValueError("Unexpected split sizes")
    flat = sum(groups, [])
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in flat):
        raise ValueError("Unsafe patient identity")
    if len(set(flat)) != len(flat) or any(not group for group in groups):
        raise ValueError("Duplicate/overlapping/empty patient split")
    return split_hash(*groups)


def load_verified_data(cache, split, expected_train_files=None):
    """Hash-before/load/hash-after only train/val; test paths are never opened."""
    validate_split(split)
    expected = None
    if expected_train_files is not None:
        expected = {r["patient"]: r["sha256"] for r in expected_train_files}
        if set(expected) != set(split["train"]) or len(expected) != len(expected_train_files):
            raise RuntimeError("Expected training inventory does not match split")
    groups, inventory = {}, []
    for group in ("train", "validation"):
        cases = []
        for pid in split[group]:
            path = Path(cache) / f"{pid}.npz"
            before = file_sha256(path)
            if group == "train" and expected is not None and before != expected[pid]:
                raise RuntimeError(f"Training cache changed since reviewed preflight: {pid}")
            with np.load(path, allow_pickle=False) as values:
                image, mask = values["image"].copy(), values["mask"].copy()
                voxel_ml = float(values["voxel_ml"])
            if before != file_sha256(path):
                raise RuntimeError("Cache changed during load")
            if (image.ndim != 3 or image.shape != mask.shape or min(image.shape) < 1
                    or image.dtype not in (np.float16, np.float32)
                    or not np.isfinite(image).all() or not np.isfinite(mask).all()
                    or not np.isfinite(voxel_ml) or voxel_ml <= 0
                    or not set(np.unique(mask)).issubset(range(5))):
                raise ValueError(f"Invalid cache values/geometry: {pid}")
            cases.append({"id": pid, "image": torch.from_numpy(image),
                          "labels": torch.from_numpy(mask), "myoma": torch.from_numpy(mask == 3),
                          "voxel_ml": voxel_ml})
            inventory.append({"patient": pid, "split": group, "sha256": before,
                              "shape": list(image.shape), "bytes": path.stat().st_size})
        groups[group] = cases
    proof = {"files": inventory, "test_pixels_loaded": 0,
             "split_hash": validate_split(split)}
    proof["inventory_sha256"] = json_sha(inventory)
    return groups["train"], groups["validation"], proof


def verify_inventory_unchanged(cache, proof):
    for row in proof["files"]:
        if file_sha256(Path(cache) / f"{row['patient']}.npz") != row["sha256"]:
            raise RuntimeError("Cache no longer matches loaded inventory")


def batches(cases, channels, batch_size, epoch, seed, steps):
    dataset = AnatomySlices(cases, channels)
    generator = torch.Generator().manual_seed(seed * 100000 + epoch)
    weights = torch.ones(len(dataset), dtype=torch.float64) / len(dataset)
    indices = list(WeightedRandomSampler(weights, steps * batch_size, True, generator=generator))
    loader = DataLoader(dataset, batch_size=batch_size, sampler=indices, num_workers=0,
                        generator=torch.Generator().manual_seed(91200 + epoch))
    for step, (images, targets) in enumerate(loader):
        batch_indices = indices[step * batch_size:(step + 1) * batch_size]
        identities = [[cases[dataset.index[i][0]]["id"], dataset.index[i][1]] for i in batch_indices]
        images, targets, record = paired_augment(images, targets, seed * 1000000 + epoch * 10000 + step)
        gate = select_gated_indices(batch_size, base_seed=seed, epoch=epoch, batch_idx=step)
        record.update(step=step, epoch=epoch, indices=batch_indices, identities=identities,
                      indices_sha256=json_sha(batch_indices), gate_hash=gate_indices_hash(gate))
        yield images, targets, record


def assert_batch_match(reference, actual):
    assert_matched_center(reference, actual)
    for key in ("step", "epoch", "indices", "identities", "indices_sha256", "gate_hash"):
        if key not in reference or key not in actual or reference[key] != actual[key]:
            raise AssertionError(f"Batch pairing mismatch: {key}")


def cpu_stream_gate(train_cases, batch_size, steps, seed=0):
    """Full epoch before model/optimizer construction; no validation/test inputs."""
    rows = []
    left = batches(train_cases, 1, batch_size, 1, seed, steps)
    right = batches(train_cases, 3, batch_size, 1, seed, steps)
    for a, b in zip(left, right):
        assert_batch_match(a[2], b[2])
        rows.append(a[2])
    if len(rows) != steps:
        raise RuntimeError("Incomplete CPU stream gate")
    return {"status": "passed", "rows": rows, "batches": steps,
            "sampled_examples": steps * batch_size, "environment": numerical_environment(),
            "channels": [1, 3], "test_pixels_loaded": 0, "validation_pixels_loaded": 0}


def make_config(arm, split, proof, w0, *, epochs=12, batch_size=16, steps=291,
                seed=0, channels=(32, 64, 128, 256), source_commit):
    if arm not in ARMS or min(epochs, batch_size, steps) < 1:
        raise ValueError("Invalid arm or training budget")
    return {"pilot": PILOT, "augmentation": VERSION, "arm": arm, "fold": 0, "seed": seed,
            "slices": 3 if arm == "context3" else 1, "model_channels": list(channels),
            "additional_epochs": epochs, "batch_size": batch_size, "steps_per_epoch": steps,
            "lr": 1e-4, "weight_decay": 1e-4, "auxiliary_weight": .2 if arm == "anatomy" else 0.,
            "threshold": .5, "frozen_bn_running_stats": True, "bn_affine_trainable": True,
            "sampling": "slice_uniform_replacement", "test_pixels_loaded": 0,
            "split_hash": validate_split(split), "cache_inventory_sha256": proof["inventory_sha256"],
            "w0_sha256": file_sha256(w0), "source_commit": source_commit,
            "source_sha256": source_digest(), "environment": numerical_environment(),
            "compute": {"cudnn_deterministic": torch.backends.cudnn.deterministic,
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
            "selection_limit": "One fold/seed repeatedly selected validation; no clinical/generalization claim"}


def checkpoint(path, model, optimizer, suppressor, config, epoch, best_epoch, best_dice, stream):
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "rng": capture_rng(), "mask_stream": suppressor.state_dict(), "config": config,
               "epoch": epoch, "next_epoch": epoch + 1, "best_epoch": best_epoch, "best_dice": best_dice,
               "data_stream": {"mode": "keyed_epoch_batch", "next_epoch": epoch + 1,
                               "completed_epoch_stream_sha256": json_sha(stream)},
               "frozen_bn": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                             if "running_" in k or "num_batches_tracked" in k}}
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def restore_checkpoint(path, model, optimizer, suppressor, bn, config):
    """Explicit epoch-boundary restore for tests/future reviewed resume; no CLI resume."""
    ckpt = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    if ckpt["config"] != config or ckpt["next_epoch"] != ckpt["epoch"] + 1:
        raise RuntimeError("Resume provenance mismatch")
    if set(ckpt["frozen_bn"]) != set(bn.snapshot):
        raise RuntimeError("Resume frozen BN inventory mismatch")
    for key, value in bn.snapshot.items():
        if (not torch.equal(value, ckpt["frozen_bn"][key].cpu())
                or not torch.equal(value, ckpt["model"][key].cpu())):
            raise RuntimeError("Resume frozen BN drift")
    if ckpt["data_stream"]["next_epoch"] != ckpt["next_epoch"]:
        raise RuntimeError("Resume data cursor mismatch")
    stream = ([] if ckpt["epoch"] == 0 else json.loads(
        (Path(path).parent / "streams" / f"epoch_{ckpt['epoch']:02d}.json").read_text()))
    if ckpt["data_stream"]["completed_epoch_stream_sha256"] != json_sha(stream):
        raise RuntimeError("Resume saved stream mismatch")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    suppressor.load_state_dict(ckpt["mask_stream"])
    bn.reject_mismatch_on_resume(model)
    restore_rng(ckpt["rng"])
    return ckpt


class WandbSink:
    """No credentials in artifacts. All calls are RNG-isolated by train_arm."""
    def __init__(self, out, config):
        import wandb
        self.wandb = wandb
        self.run = wandb.init(entity=ENTITY, project=PROJECT, group=f"elva_20261127_{PILOT}",
            name=config["arm"], config=config, dir=str(out), job_type="paired_repair_train",
            settings=wandb.Settings(base_url=BASE))
        self.run.define_metric("epoch")
        for prefix in ("val/*", "train/*", "best/*"):
            self.run.define_metric(prefix, step_metric="epoch")
        atomic_write_json(out / "wandb.json", {"id": self.run.id, "entity": ENTITY, "project": PROJECT,
            "url": f"https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{self.run.id}"})

    def log(self, row):
        self.run.log(row)

    def finish(self, out, summary, best, rows):
        table = self.wandb.Table(columns=["patient", "slice", "slice_dice", "TP", "FN", "FP", "input_GT_prediction_errors"])
        for row in rows:
            table.add_data(row["patient"], row["slice"], row["slice_dice"], row["tp"], row["fn"], row["fp"],
                self.wandb.Image(str(out / row["image"]), caption="Validation only: input | GT | prediction | TP/FN/FP"))
        self.run.log({"qualitative/all_validation_slices": table, **numeric_summary(best)})
        self.run.summary.update({**summary, **numeric_summary(best)})
        artifact = self.wandb.Artifact(f"paired-v2-{self.run.id}", type="validation-evidence")
        for path in sorted(out.glob("*.json")):
            artifact.add_file(str(path))
        for path in sorted((out / "streams").glob("*.json")):
            artifact.add_file(str(path), name=f"streams/{path.name}")
        self.run.log_artifact(artifact)
        self.run.finish()

    def fail(self):
        self.run.finish(exit_code=1)


def train_arm(train_cases, val_cases, split, proof, w0, out, config, gate, *,
              device="cuda", reference=None, expected_w0_dice=W0_EXPECTED_VAL_DICE,
              sink_factory=WandbSink):
    """Actual optimization loop shared by production and real CPU integration tests."""
    out = Path(out)
    if out.exists():
        raise RuntimeError("Existing arm output; no overwrite/implicit resume")
    if (config["source_sha256"] != source_digest() or config["w0_sha256"] != file_sha256(w0)
            or config["cache_inventory_sha256"] != json_sha(proof["files"])
            or config["split_hash"] != validate_split(split)
            or config["environment"] != numerical_environment()):
        raise RuntimeError("Source/W0/cache/split/environment provenance mismatch")
    if ([c["id"] for c in train_cases] != split["train"]
            or [c["id"] for c in val_cases] != split["validation"]):
        raise RuntimeError("Loaded data membership/order mismatch")
    if gate.get("status") != "passed" or gate.get("environment") != config["environment"]:
        raise RuntimeError("Same-environment CPU stream gate required")
    if len(gate["rows"]) != config["steps_per_epoch"]:
        raise RuntimeError("Incomplete preflight rows")
    if config["arm"] != "control" and reference is None:
        raise RuntimeError("Non-control arm needs same-pilot matched control")
    if reference is not None:
        refconfig = json.loads((Path(reference) / "config.json").read_text())
        allowed_differences = {"arm", "slices", "auxiliary_weight"}
        if (refconfig["arm"] != "control" or not (Path(reference) / "COMPLETE.json").is_file()
                or {k: v for k, v in config.items() if k not in allowed_differences}
                != {k: v for k, v in refconfig.items() if k not in allowed_differences}):
            raise RuntimeError("Matched control provenance/completion mismatch")
    out.mkdir(parents=True, exist_ok=False)
    (out / "streams").mkdir()
    atomic_write_json(out / "config.json", config)
    atomic_write_json(out / "split_ids.json", split)
    atomic_write_json(out / "cache_inventory.json", proof)
    atomic_write_json(out / "preflight_binding.json", {"gate_sha256": json_sha(gate), "status": "passed"})
    seed = config["seed"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    device = torch.device(device)
    model = AnatomyUNet(config["slices"], channels=tuple(config["model_channels"])).to(device)
    load_w0(model, w0, config["slices"])
    bn = FrozenBNRunningStats(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    suppressor = ChannelRSCSuppressor.from_arm("rsc5", mask_seed=seed)
    criterion = DiceBCELoss()
    history, sink = [], None
    try:
        initial = evaluate(model, val_cases, train_cases, config["slices"], device, bn, criterion, "val")
        best_dice = initial_dice = float(np.mean([p["dice"] for p in initial["patients"]]))
        if abs(initial_dice - expected_w0_dice) > 1e-4:
            raise RuntimeError(f"W0 parity failed: {initial_dice}")
        best_epoch = 0
        atomic_write_json(out / "epoch_zero.json", serial_report(initial))
        checkpoint(out / "best.pt", model, optimizer, suppressor, config, 0, 0, best_dice, [])
        with isolated_rng():
            sink = sink_factory(out, config)
            sink.log({"epoch": 0, "val/dice": initial_dice, **numeric_summary(initial)})
        for epoch in range(1, config["additional_epochs"] + 1):
            start = time.monotonic()
            refrows = (json.loads((Path(reference) / "streams" / f"epoch_{epoch:02d}.json").read_text())
                       if reference is not None else None)
            if refrows is not None and len(refrows) != config["steps_per_epoch"]:
                raise RuntimeError("Incomplete control stream evidence")
            model.train(); bn.enforce(model); suppressor.set_epoch(epoch)
            rows, loss_total, aux_total = [], 0., 0.
            for step, (images, targets, record) in enumerate(batches(train_cases, config["slices"],
                    config["batch_size"], epoch, seed, config["steps_per_epoch"])):
                if epoch == 1:
                    assert_batch_match(gate["rows"][step], record)
                if refrows is not None:
                    assert_batch_match(refrows[step], record)
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                suppressor.set_target(targets[:, :1]); suppressor.batch_idx = step
                active = suppressed(config["arm"], epoch)
                logits = model(images, suppress_fn=suppressor if active else None)
                if active and suppressor.last_gate_hash != record["gate_hash"]:
                    raise RuntimeError("RSC batch gate changed")
                loss = criterion(logits, targets[:, :1])
                aux = (F.binary_cross_entropy_with_logits(model.aux_logits, targets[:, 1:])
                       if config["arm"] == "anatomy" else loss.new_zeros(()))
                loss = loss + config["auxiliary_weight"] * aux
                if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite forward")
                loss.backward(); assert_finite_gradients(model, f"epoch{epoch}")
                optimizer.step(); assert_finite_parameters(model, f"epoch{epoch}")
                bn.assert_unchanged(model, label=f"epoch{epoch}")
                record["suppression_active"] = active
                record["suppression_stats"] = dict(suppressor.last_stats) if active else {"mode": "none"}
                rows.append(record)
                loss_total += float(loss.detach()); aux_total += float(aux.detach())
            if len(rows) != config["steps_per_epoch"]:
                raise RuntimeError("Incorrect optimizer update count")
            atomic_write_json(out / "streams" / f"epoch_{epoch:02d}.json", rows)
            report = evaluate(model, val_cases, train_cases, config["slices"], device, bn, criterion, "val")
            dice = float(np.mean([p["dice"] for p in report["patients"]]))
            if dice > best_dice:
                best_dice, best_epoch = dice, epoch
                checkpoint(out / "best.pt", model, optimizer, suppressor, config, epoch, best_epoch, best_dice, rows)
            checkpoint(out / "last.pt", model, optimizer, suppressor, config, epoch, best_epoch, best_dice, rows)
            row = {"epoch": epoch, "train/loss": loss_total / len(rows), "train/aux_loss": aux_total / len(rows),
                   "val/dice": dice, "best/val_dice": best_dice, "best/epoch": best_epoch,
                   "steps": len(rows), "seconds": time.monotonic() - start,
                   "center_stream_sha256": json_sha([{k: r[k] for k in MATCHED_KEYS} for r in rows]),
                   "index_stream_sha256": json_sha([r["indices"] for r in rows]),
                   "suppressed_batches": sum(r["suppression_active"] for r in rows), **numeric_summary(report)}
            history.append(row)
            atomic_write_json(out / "history.json", history)
            atomic_write_json(out / f"epoch_{epoch:02d}.json", serial_report(report))
            with isolated_rng():
                sink.log(row)
            print(json.dumps(row), flush=True)
        atomic_write_json(out / "final_metrics.json", serial_report(report))
        export_qualitative(out, val_cases, report, "final")
        model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["model"])
        best = evaluate(model, val_cases, train_cases, config["slices"], device, bn, criterion, "best")
        atomic_write_json(out / "best_metrics.json", serial_report(best))
        rows = export_qualitative(out, val_cases, best, "best")
        summary = {"status": "complete", "completed_epochs": len(history), "best_epoch": best_epoch,
                   "best_dice": best_dice, "final_dice": dice, "w0_parity_dice": initial_dice,
                   "qualitative_slices": len(rows), "test_pixels_loaded": 0,
                   "source_sha256": config["source_sha256"], "config_sha256": json_sha(config),
                   "comparison_status": "pending independent full-pilot audit"}
        # Preserve scientific output even if uploading fails; never pretend W&B succeeded.
        atomic_write_json(out / "TRAINING_COMPLETE.json", summary)
        with isolated_rng():
            sink.finish(out, summary, best, rows)
        atomic_write_json(out / "COMPLETE.json", summary)
        return summary
    except BaseException as exc:
        atomic_write_json(out / "FAILED.json", {"error": type(exc).__name__ + ": " + str(exc),
                                               "history_epochs": len(history)})
        if sink is not None:
            try:
                with isolated_rng():
                    sink.fail()
            except Exception:
                pass
        raise


def production_main(args):
    torch.set_num_threads(4)
    require_pinned_remote_cpu()
    if not torch.cuda.is_available():
        raise RuntimeError("Production CUDA required; CPU fixtures use train_arm directly")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if (not re.fullmatch("[0-9a-f]{40}", args.source_commit)
            or source_digest() != args.source_sha256 or file_sha256(args.w0) != W0_EXPECTED_SHA256):
        raise RuntimeError("Launch source/immutable W0 mismatch")
    train, val, test = split_patients(load_meta(args.cache), 0)
    split = {"train": train, "validation": val, "test_not_loaded": test}
    validate_split(split, (204, 36, 60))
    expected = json.loads(Path(args.expected_train_manifest).read_text())
    tr, va, proof = load_verified_data(args.cache, split, expected["files"])
    if len(AnatomySlices(tr, 1)) // 16 != 291 or any(c["image"].shape[1:] != (256, 256) for c in tr + va):
        raise RuntimeError("Reviewed production geometry/step budget changed")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    atomic_write_json(out / "cache_inventory.json", proof)
    atomic_write_json(out / "split_ids.json", split)
    start = time.monotonic()
    gate = cpu_stream_gate(tr, 16, 291)
    gate["seconds"] = time.monotonic() - start
    atomic_write_json(out / "CPU_STREAM_GATE.json", gate)
    # No model or optimizer exists until the full gate above passes.
    for arm in ARMS:
        verify_inventory_unchanged(args.cache, proof)
        config = make_config(arm, split, proof, args.w0, source_commit=args.source_commit)
        train_arm(tr, va, split, proof, args.w0, out / arm, config, gate,
                  reference=None if arm == "control" else out / "control")
    verify_inventory_unchanged(args.cache, proof)
    atomic_write_json(out / "PILOT_COMPLETE.json", {"status": "complete", "arms": ARMS,
        "test_pixels_loaded": 0, "comparison_status": "pending independent full-pilot audit"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache", "w0", "out", "source-commit", "source-sha256", "expected-train-manifest"):
        parser.add_argument("--" + name, required=True)
    production_main(parser.parse_args())

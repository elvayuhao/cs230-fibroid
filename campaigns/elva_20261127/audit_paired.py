"""Post-run v2 acceptance. Recompute metrics; never rehabilitate blocked v1."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from fibroid.experiment import file_sha256, atomic_write_json
from fibroid.continuation import load_labeled_cases
from fibroid.paired_continuation import ARMS, PILOT, json_sha, assert_batch_match
from fibroid.paired_augmentation import MATCHED_KEYS
from fibroid.validation_report import patient_record, training_size_cutoff
from campaigns.elva_20261127.audit_pilot import (check, read, check_slice_coverage,
    metric_prefix, check_aggregate, paired_dice_summary)

OUT = Path(__file__).resolve().parent / "run_outputs"


def check_inventory_coverage(proof, split):
    expected = {(name, patient) for name in ("train", "validation")
                for patient in split[name]}
    actual = [(row["split"], row["patient"]) for row in proof["files"]]
    check(len(actual) == len(expected) and set(actual) == expected,
          "cache inventory must cover train/validation exactly once")


def check_arm_protocol(cfg, arm):
    check(arm in ARMS, "unknown paired arm")
    required = {"pilot": PILOT, "arm": arm, "fold": 0, "seed": 0,
                "slices": 3 if arm == "context3" else 1,
                "auxiliary_weight": .2 if arm == "anatomy" else 0.,
                "lr": 1e-4, "weight_decay": 1e-4,
                "additional_epochs": 12, "steps_per_epoch": 291,
                "batch_size": 16, "threshold": .5,
                "frozen_bn_running_stats": True, "bn_affine_trainable": True,
                "sampling": "slice_uniform_replacement", "test_pixels_loaded": 0}
    for key, value in required.items():
        check(key in cfg and cfg[key] == value, f"{arm}: pre-specified protocol {key}")
    check(cfg["compute"]["cudnn_deterministic"] is True and
          cfg["compute"]["cudnn_benchmark"] is False, f"{arm}: deterministic compute flags")


def audit():
    """Full acceptance only: all pre-specified arms and pilot completion required."""
    return _audit(ARMS, require_pilot_complete=True)


def inspect_completed_arm(arm):
    """Read-only single-arm artifact inspection; never a whole-pilot pass."""
    check(arm in ARMS, "unknown paired arm")
    return _audit((arm,), require_pilot_complete=False)


def _audit(arms, *, require_pilot_complete, recovery_root=None):
    # Only the explicit recovery inspector can route two unfinished RSC arms.
    # Full parent acceptance still requires its original five-arm completion.
    if recovery_root is not None:
        check(not require_pilot_complete and tuple(arms) == ("rsc_continuous", "rsc_schedule"),
              "recovery routing is only for two-arm partial inspection")
        check(Path(recovery_root).resolve() == (OUT / "remote/rsc_recovery_v2/results").resolve(),
              "unexpected recovery root")
    root = Path(recovery_root) if recovery_root is not None else OUT / "remote" / PILOT / "results"
    control_root = OUT / "remote" / PILOT / "results/control" if recovery_root is not None else root / "control"
    launch = read(OUT / f"{PILOT}_launch.json")
    if require_pilot_complete:
        check(tuple(arms) == tuple(ARMS), "full audit requires all pre-specified arms")
        check(read(root / "PILOT_COMPLETE.json")["status"] == "complete", "pilot incomplete")
    gate = read(root / "CPU_STREAM_GATE.json")
    check(gate["status"] == "passed" and gate["batches"] == 291 and len(gate["rows"]) == 291, "CPU gate incomplete")
    check(gate["environment"]["capability_override"] == "default" and
          gate["environment"]["cpu_capability"] == "NO AVX" and gate["environment"]["machine"] == "x86_64", "CPU dispatch contract")
    split = read(root / "split_ids.json")
    check([len(split[k]) for k in ["train", "validation", "test_not_loaded"]] == [204, 36, 60], "split counts")
    check(len(set(sum(split.values(), []))) == 300, "split overlap")
    proof = read(root / "cache_inventory.json")
    check(proof["inventory_sha256"] == json_sha(proof["files"]), "cache inventory digest")
    check_inventory_coverage(proof, split)
    train_cache = OUT / "paired_preflight/train_cache"
    val_cache = REPO / "campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache"
    for row in proof["files"]:
        check(row["split"] in ("train", "validation"), "unexpected cache inventory split")
        cache = train_cache if row["split"] == "train" else val_cache
        check(file_sha256(cache / f"{row['patient']}.npz") == row["sha256"], "audited local cache differs from training")
    tr = load_labeled_cases(train_cache, split["train"])
    cases = load_labeled_cases(val_cache, split["validation"])
    cutoff = training_size_cutoff(tr)
    w0path = REPO / "artifacts/w0_best.pt"
    check(file_sha256(w0path) == "b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3", "W0 file")
    w0 = torch.load(w0path, map_location="cpu", weights_only=False)["model"]
    baseconfig = read(control_root / "config.json")
    excluded = {"arm", "slices", "auxiliary_weight"}
    controls = [read(control_root / "streams" / f"epoch_{e:02d}.json") for e in range(1, 13)]
    summaries = []
    for arm in arms:
        folder = root / arm
        cfg, done = read(folder / "config.json"), read(folder / "COMPLETE.json")
        history = read(folder / "history.json")
        check_arm_protocol(cfg, arm)
        check(cfg["arm"] == arm and done["status"] == "complete", f"{arm}: identity")
        check(read(folder / "split_ids.json") == split and read(folder / "cache_inventory.json") == proof, f"{arm}: data provenance")
        check(cfg["cache_inventory_sha256"] == proof["inventory_sha256"], f"{arm}: inventory binding")
        check(cfg["environment"] == gate["environment"], f"{arm}: CPU environment changed")
        check(read(folder / "preflight_binding.json")["gate_sha256"] == json_sha(gate), f"{arm}: preflight binding")
        check({k:v for k,v in cfg.items() if k not in excluded} ==
              {k:v for k,v in baseconfig.items() if k not in excluded}, f"{arm}: matched config")
        for key in ("source_sha256", "source_commit"):
            check(cfg[key] == launch[key], f"{arm}: source binding")
        check(done["config_sha256"] == json_sha(cfg), f"{arm}: config hash")
        check(cfg["w0_sha256"] == file_sha256(w0path) and cfg["threshold"] == .5, f"{arm}: W0/threshold")
        check(cfg["steps_per_epoch"] == 291 and cfg["batch_size"] == 16 and cfg["additional_epochs"] == 12, f"{arm}: update budget")
        check(done["completed_epochs"] == 12 and done["test_pixels_loaded"] == 0, f"{arm}: completion/test")
        check([r["epoch"] for r in history] == list(range(1,13)), f"{arm}: epoch history")
        check(abs(done["w0_parity_dice"] - .5170988943) < 1e-4, f"{arm}: W0 parity")
        check(all(np.isfinite(v) for r in history for v in r.values() if isinstance(v,(int,float))), f"{arm}: finite history")
        for epoch, hist in enumerate(history, 1):
            rows = read(folder / "streams" / f"epoch_{epoch:02d}.json")
            check(len(rows) == hist["steps"] == 291, f"{arm}: steps")
            check(hist["center_stream_sha256"] == json_sha([{k:r[k] for k in MATCHED_KEYS} for r in rows]), f"{arm}: center digest")
            check(hist["index_stream_sha256"] == json_sha([r["indices"] for r in rows]), f"{arm}: index digest")
            active = arm == "rsc_continuous" or (arm == "rsc_schedule" and 4 <= epoch <= 9)
            for step, row in enumerate(rows):
                assert_batch_match(controls[epoch-1][step], row)
                if epoch == 1:
                    assert_batch_match(gate["rows"][step], row)
                check(len(row["identities"]) == 16 and all(pid in split["train"] for pid, _ in row["identities"]), f"{arm}: train-only batch")
                check(row["suppression_active"] is active, f"{arm}: schedule")
                if active:
                    stats = row["suppression_stats"]
                    check(stats["n_gated"] == 8 and stats["dropped"] == 13 and stats["gate_hash"] == row["gate_hash"], f"{arm}: mask gate")
        check(abs(max([done["w0_parity_dice"]]+[h["val/dice"] for h in history])-done["best_dice"]) < 1e-9, f"{arm}: W0 eligible best")
        for name in ("best", "last"):
            ckpt = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=False)
            check(ckpt["config"] == cfg, f"{arm}: checkpoint config")
            check({"optimizer","rng","mask_stream","data_stream","frozen_bn","next_epoch"} <= ckpt.keys(), f"{arm}: resume state")
            check(all(torch.isfinite(t).all() for t in ckpt["model"].values()), f"{arm}: finite weights")
            check(ckpt["epoch"] == (done["best_epoch"] if name == "best" else 12), f"{arm}: checkpoint epoch")
            check(ckpt["next_epoch"] == ckpt["epoch"] + 1, f"{arm}: next epoch")
            stream = [] if ckpt["epoch"] == 0 else read(folder / "streams" / f"epoch_{ckpt['epoch']:02d}.json")
            check(ckpt["data_stream"]["completed_epoch_stream_sha256"] == json_sha(stream), f"{arm}: resume stream hash")
            for key, value in w0.items():
                if "running_" in key or "num_batches_tracked" in key:
                    check(torch.equal(ckpt["model"][key], value) and torch.equal(ckpt["frozen_bn"][key], value), f"{arm}: BN drift")
        results = {}
        for phase in ("best", "final"):
            metrics, qual = read(folder / f"{phase}_metrics.json"), read(folder / f"qualitative_{phase}.json")
            check(metrics["patient_ids"] == split["validation"] and [r["id"] for r in metrics["patients"]] == split["validation"], f"{arm}: evaluation coverage")
            check_slice_coverage(qual, cases, folder)
            prefix = metric_prefix(metrics["summary"], phase)
            check(metrics["summary"][f"{prefix}/small_voxel_cutoff_from_training_q25"] == cutoff, f"{arm}: training-only cutoff")
            recomputed = []
            qrows = {(r["patient"], r["slice"]):r for r in qual["rows"]}
            for case, saved in zip(cases, metrics["patients"]):
                with np.load(folder / "qualitative" / phase / f"{case['id']}.npz", allow_pickle=False) as data:
                    prob = data["probability"]
                gt = case["myoma"].numpy(); labels = case["labels"].numpy(); pred = prob >= .5
                check(prob.shape == gt.shape and np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1, f"{arm}: probabilities")
                actual = patient_record(case["id"], prob, gt, cutoff)
                check(abs(actual["dice"]-saved["dice"]) < 1e-9 and actual["lesions"] == saved["lesions"] and actual["false_positives"] == saved["false_positives"], f"{arm}: recomputed components")
                check(abs(saved["foreground_fraction_gt"]-gt.mean()) < 1e-9 and abs(saved["foreground_fraction_pred"]-pred.mean()) < 1e-9, f"{arm}: foreground")
                for z in range(len(gt)):
                    row = qrows[(case["id"], z)]
                    counts = {"tp":int((gt[z]&pred[z]).sum()), "fn":int((gt[z]&~pred[z]).sum()), "fp":int((~gt[z]&pred[z]).sum()),
                              "fp_wall":int((pred[z]&~gt[z]&(labels[z]==1)).sum()), "fp_background":int((pred[z]&~gt[z]&(labels[z]==0)).sum())}
                    check(all(row[k] == v for k,v in counts.items()), f"{arm}: qualitative pixel counts")
                recomputed.append(actual["dice"])
            check_aggregate(metrics["summary"], metrics["patients"], cutoff, phase)
            mean = float(np.mean(recomputed))
            check(abs(mean-done[f'{phase}_dice']) < 1e-8, f"{arm}: completed metric mismatch")
            results[phase] = {"patient_dice":mean, "patients":metrics["patients"], "summary":metrics["summary"]}
        check(abs(done["final_dice"]-history[-1]["val/dice"]) < 1e-9, f"{arm}: final history")
        summaries.append({"arm":arm, "complete":done, "results":results, "wandb":read(folder / "wandb.json")})
    if not require_pilot_complete:
        return {"status":"single-arm artifact checks passed; full-pilot audit pending",
                "pilot":PILOT, "arms":summaries, "paired":[], "test_pixels_loaded":0,
                "limitations":["Not a full-pilot acceptance marker", "No method comparison",
                               "One development fold/seed", "Repeated validation selection"]}
    pairs = [paired_dice_summary(summaries[0], other, phase) for other in summaries[1:] for phase in ("best","final")]
    pairs += [paired_dice_summary(summaries[3], summaries[4], phase) for phase in ("best","final")]
    return {"status":"passed", "pilot":PILOT, "arms":summaries, "paired":pairs,
            "test_pixels_loaded":0, "prior_v1_comparison":"BLOCKED, unchanged",
            "limitations":["One development fold/seed", "Repeated validation selection", "Small voxel proxy is not clinical size"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--upload-marker", action="store_true")
    args = parser.parse_args()
    result = audit()  # No marker if any guard fails.
    dest = OUT / "remote" / PILOT / "AUDIT_PASSED.json"
    if dest.exists():
        raise RuntimeError("Audit marker already exists; inspect rather than overwrite")
    atomic_write_json(dest, result)
    if args.upload_marker:
        import modal
        volume = modal.Volume.from_name("umd-fibroid-elva-runs")
        with volume.batch_upload(force=False) as batch:
            batch.put_file(dest, f"/elva_campaign_20261127/{PILOT}/AUDIT_PASSED.json")
    print(json.dumps({"status": "passed", "paired": result["paired"]}, indent=2))

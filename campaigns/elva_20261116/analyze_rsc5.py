"""Independent, local-only checkpoint audit; optional own-W&B evidence publishing.

No training, test data loading, Modal calls, or changes to training runs.
Run from the repository root with .conda-env/bin/python.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent / "run_outputs"
DATA = ROOT / "stage2_downloads"
OUT = ROOT / "stage2_verified"
ARMS = ("control", "random5", "rsc5")
ENTITY = "elvayu-stanford-university"
PROJECT = "umd-fibroid"
GROUP = "elva_20261116_rsc5_frozenbn_v1"
W0_SHA = "b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3"
DIRTY = "30c326e1a8fe7472"
METRICS = ("patient_dice", "lesion_recall", "small_voxel_proxy_recall",
           "false_positives_per_patient", "mean_foreground_fraction_pred")


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_finite(obj):
    if isinstance(obj, torch.Tensor):
        assert torch.isfinite(obj).all()
    elif isinstance(obj, (float, np.floating)):
        assert math.isfinite(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            check_finite(value)
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            check_finite(value)


def audit():
    w0path = ROOT / "elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
    assert hashlib.sha256(w0path.read_bytes()).hexdigest() == W0_SHA
    w0 = torch.load(w0path, map_location="cpu", weights_only=False)["model"]
    bn = [k for k in w0 if k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    summaries, diagnostics, streams, logs, evidence = {}, {}, {}, {}, {}
    for arm in ARMS:
        roots = list((DATA / arm).glob("*/fold0"))
        assert len(roots) == 1, (arm, roots)
        root = roots[0]
        s, d, p, z = [read(root / n) for n in (
            "val_summary.json", "validation_diagnostics.json", "stream_parity.json", "w0_epoch0_val.json")]
        c = s["config"]
        assert s["completion_status"] == "complete" and s["final_epoch"] == 12
        assert s["validation_only"] and s["best_includes_w0"]
        assert c["warm_start_sha256"] == W0_SHA and c["dirty_diff_hash"] == DIRTY
        assert c["source_commit"] == "5fa7f8f888c9cc51bee53bf05db074dfe2749a4e"
        assert c["split_hash"] == "2c2fbd385c44bd6b"
        assert c["n_test_patients_not_loaded"] == 60
        assert c["epochs"] == 12 and c["lr"] == 1e-4 and c["batch_size"] == 16
        assert c["fold"] == 0 and c["seed"] == 0 and c["slices"] == 1
        assert c["frozen_bn_running_stats"] and c["bn_affine_trainable"]
        assert abs(z["measured_val_dice"] - .5170988943) < 1e-4
        assert len(s["patient_ids"]) == len(set(s["patient_ids"])) == 36
        assert set(p["stream_digests"]) == {str(i) for i in range(1, 13)}
        assert all(len(v) == 291 for v in p["stream_digests"].values())
        hashes = {}
        for name in ("best", "final", "last"):
            path = root / f"{name}.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False)
            check_finite(ck)
            assert all(torch.equal(ck["model"][k], w0[k]) for k in bn)
            assert ck["experiment_id"] == s["experiment_id"]
            if name == "last":
                assert ck["epoch"] == 12 and ck["best_epoch"] == s["best_epoch"]
                assert ck["stream_digests"] == p["stream_digests"]
                assert ck["gate_hashes"] == p["gate_hashes"]
                assert ck["wandb_id"] == s["wandb"]["id"]
                for key in ("optimizer", "rng", "numpy_seed_state", "loader_generator", "mask_stream"):
                    assert key in ck and ck[key] is not None
            elif name == "best":
                assert ck["epoch"] == s["best_epoch"] and ck["val_dice"] == s["best_val_dice"]
            else:
                assert ck["epoch"] == 12 and ck["val_dice"] == s["final_val_dice"]
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = list(csv.DictReader((root / "log.csv").open()))
        assert [int(r["epoch"]) for r in rows] == list(range(13))
        for row in rows[1:]:
            assert abs(float(row['mask_example_frac']) - (0 if arm == 'control' else .5)) < 1e-8
            assert abs(float(row['mask_channel_frac']) - (0 if arm == 'control' else 13/256)) < 1e-4
        for phase in ("best", "final"):
            records = d[phase]["patients"]
            assert d[phase]["patient_ids"] == s["patient_ids"] == [r["id"] for r in records]
            sm = s[f"{phase}_diagnostics"]
            assert sm == d[phase]["summary"]
            lesions = [l for r in records for l in r["lesions"]]
            small = [l for l in lesions if l["small_voxel_proxy"]]
            assert len(lesions) == 176 and len(small) == 38
            recomputed = {
                "patient_dice": np.mean([r["dice"] for r in records]),
                "lesion_recall": np.mean([l["detected"] for l in lesions]),
                "small_voxel_proxy_recall": np.mean([l["detected"] for l in small]),
                "false_positives_per_patient": np.mean([r["false_positives"] for r in records]),
                "mean_foreground_fraction_pred": np.mean([r["foreground_fraction_pred"] for r in records]),
            }
            for key, value in recomputed.items():
                assert abs(value - sm[f"{phase}/{key}"]) < 1e-10, (arm, phase, key)
            assert abs(sm[f"{phase}/patient_dice"] - s[f"{phase}_val_dice"]) < 1e-10
        check_finite(s); check_finite(d)
        summaries[arm], diagnostics[arm], streams[arm], logs[arm] = s, d, p, rows
        evidence[arm] = {"checkpoint_sha256": hashes, "w0_epoch0_dice": z["measured_val_dice"],
                         "bn_buffer_count": len(bn), "wandb_id": s["wandb"]["id"],
                         "best_epoch": s["best_epoch"], "best": s["best_diagnostics"],
                         "final": s["final_diagnostics"]}
    for arm in ARMS[1:]:
        assert streams[arm]["stream_digests"] == streams["control"]["stream_digests"]
        assert summaries[arm]["patient_ids"] == summaries["control"]["patient_ids"]
        for key in ("dataset_hash", "folds_hash", "split_hash"):
            assert summaries[arm]["config"][key] == summaries["control"]["config"][key]
        for phase in ("best", "final"):
            assert diagnostics[arm][phase]["overlay_patient_ids"] == diagnostics["control"][phase]["overlay_patient_ids"]
            for a, b in zip(diagnostics[arm][phase]['patients'], diagnostics['control'][phase]['patients']):
                assert a['foreground_fraction_gt'] == b['foreground_fraction_gt']
                assert [(l['voxels'], l['small_voxel_proxy']) for l in a['lesions']] == [(l['voxels'], l['small_voxel_proxy']) for l in b['lesions']]
        assert abs(evidence[arm]['w0_epoch0_dice'] - evidence['control']['w0_epoch0_dice']) < 1e-12
    assert streams["random5"]["gate_hashes"] == streams["rsc5"]["gate_hashes"]
    assert all(len(v) == 291 for v in streams["rsc5"]["gate_hashes"].values())
    paired = {}
    for phase in ("best", "final"):
        control = diagnostics["control"][phase]["patients"]
        for arm in ARMS[1:]:
            delta = np.array([b["dice"] - a["dice"] for a, b in zip(control, diagnostics[arm][phase]["patients"])])
            rng = np.random.default_rng(20261116)
            boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
            paired[f"{phase}/{arm}_minus_control"] = {
                "mean_dice_delta": float(delta.mean()), "median_dice_delta": float(np.median(delta)),
                "patients_higher": int((delta > 1e-10).sum()), "patients_lower": int((delta < -1e-10).sum()),
                "patients_tied": int((abs(delta) <= 1e-10).sum()),
                "exploratory_patient_bootstrap_95pct": np.quantile(boot, [.025, .975]).tolist(),
            }
    result = {"audit": "passed", "arms": evidence, "paired": paired,
              "checks": "same W0/splits/augmented streams/gates; 12 epochs; finite checkpoints/optimizer/metrics; frozen BN; recomputed patient metrics",
              "caveat": "Single fold/seed; best checkpoints selected on these same validation patients. Bootstrap is conditional/exploratory, not independent confirmation or clinical evidence."}
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "verified_comparison.json", result)
    return result, summaries, diagnostics, logs


def figures(summaries, diagnostics, logs):
    colors = {"control": "#334155", "random5": "#db8b23", "rsc5": "#6d52b5"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for arm in ARMS:
        rows = logs[arm]
        ax[0].plot([int(r["epoch"]) for r in rows], [float(r["val_dice"]) for r in rows], label=arm, color=colors[arm])
        ax[1].plot([int(r["epoch"]) for r in rows[1:]], [float(r["train_loss"]) for r in rows[1:]], label=arm, color=colors[arm])
    ax[0].axhline(.5170988943, ls="--", lw=1, color="gray", label="raw W0")
    for a, title in zip(ax, ("Validation Dice (patient mean)", "Training loss")):
        a.set(title=title, xlabel="Additional epoch"); a.grid(alpha=.2); a.legend(fontsize=8)
    fig.suptitle("Matched frozen-BN pilot | one fold, one seed | no test data")
    fig.tight_layout(); fig.savefig(OUT / "learning_curves.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for row, phase in enumerate(("best", "final")):
        control = diagnostics["control"][phase]["patients"]
        for col, arm in enumerate(ARMS[1:]):
            a = axes[row, col]
            a.scatter([p["dice"] for p in control], [p["dice"] for p in diagnostics[arm][phase]["patients"]], c=colors[arm], alpha=.75)
            a.plot([0, 1], [0, 1], "--", c="gray", lw=1)
            a.set(title=f"{phase}: {arm} vs control", xlabel="Control patient Dice", ylabel=f"{arm} patient Dice", xlim=(-.03, 1.03), ylim=(-.03, 1.03))
            a.grid(alpha=.2)
    fig.suptitle("Paired validation patients (n=36); best-on-validation is exploratory")
    fig.tight_layout(); fig.savefig(OUT / "paired_patient_dice.png", dpi=180); plt.close(fig)


def media_and_publish(result, summaries, publish=False):
    import wandb
    from PIL import Image
    api = wandb.Api(overrides={"base_url": "https://api.forge.coreweave.com"}, timeout=30)
    loaded = {}
    for arm in ARMS:
        run = api.run(f"{ENTITY}/{PROJECT}/{summaries[arm]['wandb']['id']}")
        assert run.state == "finished" and run.group == GROUP
        rows = list(run.scan_history(keys=["best/overlays", "final/overlays"]))
        assert len(rows) == 1
        loaded[arm] = {}
        for phase in ("best", "final"):
            meta = rows[0][f"{phase}/overlays"]
            assert meta["count"] == 3
            items = []
            for i, filename in enumerate(meta["filenames"]):
                paths = [filename, meta["all_masks"][i]["ground_truth"]["path"], meta["all_masks"][i]["prediction"]["path"]]
                arrays = []
                for path in paths:
                    dest = OUT / "wandb_media" / arm
                    local = dest / path
                    if not local.exists():
                        run.file(path).download(root=str(dest), replace=False)
                    arrays.append(np.asarray(Image.open(local)))
                items.append((meta["captions"][i], *arrays))
            loaded[arm][phase] = items
    for phase in ("best", "final"):
        fig, axes = plt.subplots(3, 3, figsize=(11, 10))
        for col, arm in enumerate(ARMS):
            for row, (caption, image, truth, pred) in enumerate(loaded[arm][phase]):
                ref = loaded["control"][phase][row]
                assert caption == ref[0] and np.array_equal(image, ref[1]) and np.array_equal(truth, ref[2])
                ax = axes[row, col]; ax.imshow(image, cmap="gray")
                if np.any(truth): ax.contour(truth > 0, levels=[.5], colors=["#00ff8c"], linewidths=1)
                if np.any(pred): ax.contour(pred > 0, levels=[.5], colors=["#ff44c8"], linewidths=1)
                ax.set_title(f"{arm}: {caption.split(';')[0]}", fontsize=9); ax.axis("off")
        fig.suptitle(f"{phase} checkpoints | green=reference, magenta=prediction\nFirst three validation patients; largest-GT slice each (not representative of all small lesions)")
        fig.tight_layout(); fig.savefig(OUT / f"{phase}_matched_overlays.png", dpi=180); plt.close(fig)
    dump(OUT / "overlay_audit.json", {"same_images_truth_captions": True, "patients": [x[0] for x in loaded['control']['best']], "phases": ["best", "final"]})
    if publish:
        receipt = OUT / "wandb_publish_receipt.json"
        assert not receipt.exists(), "Comparison already published; do not duplicate."
        run = wandb.init(entity=ENTITY, project=PROJECT, group=GROUP, job_type="analysis",
                         name="independently_verified_rsc5_comparison", settings=wandb.Settings(base_url="https://api.forge.coreweave.com"),
                         config={"source_runs": {a: summaries[a]['wandb']['id'] for a in ARMS}, "audit": "passed", "training": False})
        dump(receipt, {"run_id": run.id, "state": "publishing"})
        columns = ["arm", "checkpoint", "epoch", *METRICS]
        table = wandb.Table(columns=columns)
        for arm in ARMS:
            for phase in ("best", "final"):
                s = summaries[arm]
                table.add_data(arm, phase, s['best_epoch'] if phase=='best' else 12, *[s[f'{phase}_diagnostics'][f'{phase}/{m}'] for m in METRICS])
        run.log({"verified/metrics": table, **{p.stem: wandb.Image(str(p)) for p in OUT.glob('*.png')}})
        run.summary['audit'] = 'passed'
        run.summary['caveat'] = result['caveat']
        for key, values in result['paired'].items():
            run.summary[key + '/mean_dice_delta'] = values['mean_dice_delta']
        run.finish()
        dump(receipt, {"run_id": run.id, "state": "finished", "url": f"https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{run.id}"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    result, summaries, diagnostics, logs = audit()
    figures(summaries, diagnostics, logs)
    if args.media or args.publish:
        media_and_publish(result, summaries, publish=args.publish)
    print(json.dumps(result, indent=2))

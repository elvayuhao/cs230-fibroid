"""Read-only analysis of downloaded pilot outputs; derived files stay ignored.

Run from the repo root with .conda-env/bin/python campaigns/elva_20261116/analyze_pilot.py.
No cloud calls, training, test evaluation, or modification of source checkpoints.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent / "run_outputs" / "elva_campaign_20261116"
ARM_NAMES = {"A_standard": "Baseline continuation", "B_random": "Random suppression", "C_importance": "Importance suppression"}
RUN_IDS = {"A_standard": "40vxu4f2", "B_random": "tbiqu9kt", "C_importance": "32vbm2nf"}
SHARED = ["warm_start_sha256", "split_hash", "folds_hash", "dataset_hash", "source_commit", "dirty_diff_hash", "seed", "fold", "slices", "epochs", "batch_size", "lr", "weight_decay", "amp", "no_augment"]
records, logs, diagnostics, configs = {}, {}, {}, []
for arm in ARM_NAMES:
    paths = list((ROOT / "pilot_abc" / arm).glob("*/fold0/val_summary.json"))
    assert len(paths) == 1, (arm, paths)
    folder = paths[0].parent
    summary = json.loads(paths[0].read_text())
    config = summary["config"]
    assert summary["completion_status"] == "complete" and summary["validation_only"]
    parity = json.loads((folder / "w0_epoch0_val.json").read_text())
    assert parity["abs_delta"] < 1e-4 and parity["n_val_patients"] == 36
    log = list(csv.DictReader((folder / "log.csv").open()))
    assert [int(r["epoch"]) for r in log] == list(range(13))
    assert all(np.isfinite(float(r["val_dice"])) for r in log)
    for row in log[1:]:
        assert all(np.isfinite(float(row[key])) for key in ["train_loss", "train_dice", "val_loss", "seconds"])
    last = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    assert last["epoch"] == 12 and last["experiment_id"] == summary["experiment_id"]
    assert best["epoch"] == summary["best_epoch"] and abs(best["val_dice"] - summary["best_val_dice"]) < 1e-10
    for checkpoint in (last, best):
        assert all(torch.isfinite(v).all().item() for v in checkpoint["model"].values())
    diag = json.loads((folder / "validation_diagnostics.json").read_text())
    assert diag["split"] == "validation" and len(diag["patients"]) == 36
    assert abs(np.mean([p["dice"] for p in diag["patients"]]) - summary["best_val_dice"]) < 1e-10
    assert not (folder / "test.json").exists()
    d = diag["summary"]
    records[arm] = {
        "run_id": RUN_IDS[arm], "best_epoch": summary["best_epoch"],
        "best_val_dice": summary["best_val_dice"],
        "final_val_dice_csv_rounded": float(log[-1]["val_dice"]),
        "initial_val_dice": parity["measured_val_dice"],
        "lesion_recall": d["val_best/lesion_recall"],
        "small_voxel_proxy_recall": d["val_best/small_voxel_proxy_recall"],
        "false_positives_per_patient": d["val_best/false_positives_per_patient"],
        "n_lesions": d["val_best/n_lesions"],
        "n_small_voxel_proxy": d["val_best/n_small_voxel_proxy"],
        "w0_parity_delta": parity["abs_delta"],
        "checkpoint_epoch_verified": int(last["epoch"]),
    }
    diagnostics[arm] = diag
    configs.append(config)
    logs[arm] = log
for key in SHARED:
    assert len({json.dumps(c[key], sort_keys=True) for c in configs}) == 1, key
reference_patients = diagnostics["A_standard"]["patients"]
reference_ids = [p["id"] for p in reference_patients]
for arm, diag in diagnostics.items():
    assert [p["id"] for p in diag["patients"]] == reference_ids
    assert [[l["voxels"] for l in p["lesions"]] for p in diag["patients"]] == [[l["voxels"] for l in p["lesions"]] for p in reference_patients]
    records[arm]["delta_dice_vs_W0"] = records[arm]["best_val_dice"] - records[arm]["initial_val_dice"]

# Patient-paired descriptive bootstrap. Checkpoints were selected on these same
# patients, so these intervals are not confirmatory generalization claims.
rng = np.random.default_rng(0)
indices = rng.integers(0, 36, size=(10000, 36))
for arm in ("B_random", "C_importance"):
    delta = np.array([p["dice"] for p in diagnostics[arm]["patients"]]) - np.array([p["dice"] for p in reference_patients])
    records[arm]["delta_dice_vs_A"] = float(delta.mean())
    records[arm]["descriptive_paired_bootstrap_95pct"] = np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()
    records[arm]["patients_better_tied_worse_than_A"] = [int((delta > 1e-10).sum()), int((abs(delta) <= 1e-10).sum()), int((delta < -1e-10).sum())]

ledger = json.loads((ROOT / "BUDGET_LEDGER_runtime.json").read_text())
manifest = json.loads((ROOT / "pilot_abc_manifest.json").read_text())
assert manifest["ledger"]["status"] == "ok" and len(manifest["results"]) == 3
assert ledger["reserved_usd"] == 0
for result in manifest["results"]:
    records[result["arm"]]["wall_seconds_including_loading_and_diagnostics"] = result["elapsed_s"]
report = {"verification": "PASS", "shared_config_fields_verified": SHARED, "arms": records,
          "budget": ledger, "warning": "Single-fold/seed validation-selected pilot; not clinical or independent test evidence. No new paid jobs launched."}
(ROOT / "analysis_summary.json").write_text(json.dumps(report, indent=2) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
colors = {"A_standard": "#1976b8", "B_random": "#d98618", "C_importance": "#bc3455"}
for arm, log in logs.items():
    axes[0].plot([int(r["epoch"]) for r in log], [float(r["val_dice"]) for r in log], marker="o", markersize=3, color=colors[arm], label=ARM_NAMES[arm])
    rec = records[arm]
    axes[1].scatter(rec["false_positives_per_patient"], rec["lesion_recall"], color=colors[arm], s=60)
    axes[1].annotate(arm[0], (rec["false_positives_per_patient"], rec["lesion_recall"]), xytext=(6,-13), textcoords="offset points", fontsize=12)
axes[0].axhline(records["A_standard"]["initial_val_dice"], ls="--", lw=1, color="gray", label="Original W0")
axes[0].set(xlabel="Additional epoch (0 = identical W0)", ylabel="Validation patient Dice", title="Importance suppression degraded overlap", ylim=(0, .6))
axes[0].legend(fontsize=8, loc="lower left")
axes[1].set(xlabel="False-positive components / patient", ylabel="Lesion recall", title="Higher recall came with more false alarms", xlim=(0, 130), ylim=(.4, .75))
for ax in axes:
    ax.grid(alpha=.2)
fig.suptitle("Fold 0 pilot • 36 validation patients • best post-update checkpoints for A/B/C", fontsize=11)
fig.savefig(ROOT / "pilot_comparison.png", dpi=170)
print(json.dumps(report, indent=2))

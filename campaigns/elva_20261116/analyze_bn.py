"""Audit downloaded BN diagnostic outputs and optionally publish comparison figure."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fibroid.bn_recalibrate import DEFAULT_LOCAL_SOURCES, is_bn_running_buffer
from fibroid.experiment import atomic_write_json, file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    rows = []
    names = ["W0", "A", "B", "C"]
    metrics = ["patient_dice", "lesion_recall", "small_voxel_proxy_recall", "false_positives_per_patient"]
    splits, patients, counts = set(), [], set()
    for name in names:
        folder = args.root / name
        summary = json.loads((folder / "bn_recalibration_summary.json").read_text())
        diagnostics = json.loads((folder / "patient_diagnostics.json").read_text())
        source = DEFAULT_LOCAL_SOURCES[name]
        assert file_sha256(source) == summary["source_sha256"]
        old = torch.load(source, map_location="cpu", weights_only=False)["model"]
        new_path = folder / f"{name}_bn_recalibrated.pt"
        assert file_sha256(new_path) == summary["recalibrated_checkpoint_sha256"]
        new = torch.load(new_path, map_location="cpu", weights_only=False)["model"]
        assert old.keys() == new.keys()
        changed = []
        for key in old:
            assert torch.isfinite(new[key]).all(), (name, key)
            if not torch.equal(old[key], new[key]):
                assert is_bn_running_buffer(key), (name, key)
                changed.append(key)
        assert changed, name
        assert summary["source_unchanged"]
        assert summary["calibration"]["parameter_equality"]
        assert summary["calibration"]["non_bn_buffer_equality"]
        assert not any(summary["calibration"]["modules_training_after"].values())
        splits.add(summary["config"]["split_hash"])
        counts.add((summary["calibration"]["n_slices_seen"], summary["calibration"]["n_batches"]))
        before_ids = [p["id"] for p in diagnostics["before_patients"]]
        assert before_ids == [p["id"] for p in diagnostics["after_patients"]]
        assert len(before_ids) == 36
        patients.append(before_ids)
        for phase in ["before", "after"]:
            values = [summary[phase]["val_best/" + metric] for metric in metrics]
            assert np.isfinite(values).all()
            rows.append([name, phase, *values, summary["wandb"]["id"]])
    assert len(splits) == len(counts) == 1
    assert all(p == patients[0] for p in patients)
    titles = ["Validation patient Dice", "Lesion recall", "Small-voxel-proxy recall", "False positives / patient"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    positions = np.arange(4)
    for metric_idx, ax in enumerate(axes):
        before = [r[2 + metric_idx] for r in rows if r[1] == "before"]
        after = [r[2 + metric_idx] for r in rows if r[1] == "after"]
        ax.bar(positions - .18, before, .36, label="Before", color="#708090")
        ax.bar(positions + .18, after, .36, label="Train-only BN recalibration", color="#167D8D")
        ax.set_xticks(positions, names)
        ax.set_title(titles[metric_idx], fontsize=10)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        if metric_idx < 3:
            ax.set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Same learned weights; only BatchNorm buffers changed — single-fold validation diagnostic", fontsize=12)
    fig.tight_layout(rect=(0, .1, 1, .93))
    figure = args.root / "bn_comparison.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    report = {"audit": "PASS", "columns": ["source", "phase", *metrics, "wandb_id"], "rows": rows,
              "split_hash": next(iter(splits)), "calibration_counts": list(next(iter(counts))),
              "caution": "Single-fold validation diagnostic; not proof of generalization or clinical benefit."}
    if args.wandb:
        import wandb
        os.environ["WANDB_BASE_URL"] = "https://api.forge.coreweave.com"
        with wandb.init(entity="elvayu-stanford-university", project="umd-fibroid",
                        group="elva_20261116_bn_recalibration", job_type="analysis",
                        name="bn_recalibration_comparison", config={"audit": "PASS", "training": False}) as run:
            run.log({"comparison/figure": wandb.Image(str(figure)),
                     "comparison/paired_metrics": wandb.Table(columns=report["columns"], data=rows)})
            report["comparison_wandb_id"] = run.id
    atomic_write_json(args.root / "verified_bn_comparison.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

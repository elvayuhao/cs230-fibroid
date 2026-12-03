"""Render existing W&B validation media; no inference, training or remote writes.

Mapping verified by a read-only scan of run koxi39er's best/overlays on
2026-11-23. Display PNGs are not raw quantitative MRI volumes.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent / "run_outputs"
MEDIA = ROOT / "stage2_verified/wandb_media/control/media/images"
OUT = ROOT / "qualitative_review_20261123"
CASES = [
    ("UMD_221129_001", 4, "6f805fc115e220ea05c8", "f8783a5aa9e8f36059c3", "9e9b6f1c5de9f82951e5"),
    ("UMD_221129_008", 11, "02e946b78cbd05412c38", "3c11497aef886ff3b1cd", "39962cd5bc9f4f044634"),
    ("UMD_221129_023", 12, "610f84db2679cb84a3c0", "059fdb0a2ec0457e3aec", "5ef66f3e737d57c8d252"),
]


def load(short_hash, mask=False):
    path = MEDIA / ("mask/best" if mask else "best") / (
        f"overlays_12_{short_hash}.mask.png" if mask else f"overlays_12_{short_hash}.png")
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(short_hash)
    arr = np.asarray(Image.open(path))
    if mask:
        assert arr.ndim == 2 and set(np.unique(arr)).issubset({0, 1})
    return arr, str(path)


def tint(ax, mask, rgb, alpha=.48):
    color = np.zeros((*mask.shape, 4))
    color[..., :3] = rgb
    color[..., 3] = mask * alpha
    ax.imshow(color, interpolation="nearest")


def main():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(14, 11.7), facecolor="#f5f7fa")
    records = []
    colors = {"TP": (0.05, .95, .42), "FN": (0.0, .82, 1.0), "FP": (1.0, .23, .62)}
    for row, (patient, sl, image_hash, gt_hash, pred_hash) in enumerate(CASES):
        image, image_path = load(image_hash)
        gt_raw, gt_path = load(gt_hash, mask=True)
        pred_raw, pred_path = load(pred_hash, mask=True)
        gt, pred = gt_raw > 0, pred_raw > 0
        assert image.shape[:2] == gt.shape == pred.shape == (256, 256)
        tp, fn, fp = gt & pred, gt & ~pred, pred & ~gt
        denom = int(gt.sum() + pred.sum())
        dice = 2 * int(tp.sum()) / denom if denom else 1.
        for ax in axes[row]:
            ax.imshow(image, cmap="gray", interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f"{patient}\nslice {sl}", fontsize=10, labelpad=9)
        tint(axes[row, 1], gt, (.0, .82, 1.))
        if gt.any():
            axes[row, 1].contour(gt, levels=[.5], colors=["#00d1ff"], linewidths=.6)
        tint(axes[row, 2], pred, (1., .75, .05))
        if pred.any():
            axes[row, 2].contour(pred, levels=[.5], colors=["#ffbf0d"], linewidths=.6)
        else:
            axes[row, 2].text(.5, .04, "No predicted fibroid pixels", color="white",
                              fontsize=9, ha="center", transform=axes[row, 2].transAxes,
                              bbox={"facecolor":"black", "alpha":.65, "edgecolor":"none"})
        for mask, key in [(tp, "TP"), (fn, "FN"), (fp, "FP")]:
            tint(axes[row, 3], mask, colors[key], alpha=.7)
        axes[row, 3].set_xlabel(f"Slice Dice {dice:.3f} | TP {int(tp.sum())} / FN {int(fn.sum())} / FP {int(fp.sum())}", fontsize=8)
        records.append({"patient":patient, "slice":sl, "slice_dice":dice,
                        "tp_pixels":int(tp.sum()), "fn_pixels":int(fn.sum()),
                        "fp_pixels":int(fp.sum()), "input_display_png":image_path,
                        "ground_truth_png":gt_path, "prediction_png":pred_path})
    for ax, title in zip(axes[0], ["1. Input MRI", "2. Ground truth (reference)", "3. Model prediction", "4. Error map"]):
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    fig.suptitle("What does the model actually segment?", fontsize=19, fontweight="bold", y=.98)
    fig.text(.5, .946, "Held-out UMD validation | control best checkpoint, epoch 8 | threshold 0.5 | NOT external zero-shot", ha="center", fontsize=10)
    fig.legend(handles=[Patch(color=colors["TP"], label="Green: correctly segmented"),
                        Patch(color=colors["FN"], label="Cyan: reference pixels missed"),
                        Patch(color=colors["FP"], label="Pink: extra predicted pixels")],
               loc="lower center", bbox_to_anchor=(.5, .038), ncol=3, frameon=False, fontsize=10)
    fig.text(.5, .026, "First 3 validation patients in fixed order; largest-reference slice per patient. Not representative of all lesions.", ha="center", fontsize=9)
    fig.text(.5, .011, "Displayed slice scores are not patient Dice. Whole validation patient-mean Dice: 0.53246 (36 patients). Research visualization only.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.09, right=.99, bottom=.10, top=.90, hspace=.17, wspace=.06)
    fig.savefig(OUT / "input_reference_prediction_errors.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    manifest = {"source_run":"https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/koxi39er",
                "checkpoint":"best, epoch 8", "selection":"first three validation patients, largest-GT slice each",
                "new_inference":False, "external_zero_shot":False,
                "display_source":"8-bit display-rendered preprocessed MRI from saved W&B media, not raw NIfTI",
                "cases":records}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output":str(OUT / "input_reference_prediction_errors.png"),
                      "cases":[{k:v for k,v in c.items() if not k.endswith("png")} for c in records]}, indent=2))


if __name__ == "__main__":
    main()

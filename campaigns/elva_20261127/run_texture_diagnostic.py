"""Bounded local 12-TRAIN-case diagnostic. NO optimizer, cloud job or uploads."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from campaigns.elva_20261127.counterfactual_texture import texture_transplant, IneligibleTextureEdit
from fibroid.experiment import file_sha256, atomic_write_json
from fibroid.model import UNet
from fibroid.qc_energy_audit import (DEFAULT_STAGE3A_AUDIT, DEFAULT_HASHES, DEFAULT_W0,
    FIXED_PATIENT_IDS, verify_stage3a_provenance, load_stage3a_case)
from fibroid.qc_energy_match import DOSES, ROLE_NAMES, verify_perturbation_bundle, match_bundle_at_dose
from fibroid.qc_features import encode_unet

SOURCE_HASH_LIST = "61f4f83751fa30408d72f41729dfcd206c60f78c896cb599089e1c00e2f7bf9e"
OUTPUT = ROOT / "campaigns/elva_20261127/run_outputs/counterfactual_texture_v1"


def preflight():
    source, hashes, w0 = ROOT/DEFAULT_STAGE3A_AUDIT, ROOT/DEFAULT_HASHES, ROOT/DEFAULT_W0
    if file_sha256(hashes) != SOURCE_HASH_LIST:
        raise RuntimeError("source hash inventory changed")
    expected = json.loads(hashes.read_text())
    for rel, sha in expected.items():
        path = source/rel
        if path.resolve().is_relative_to(source.resolve()) is False or file_sha256(path) != sha:
            raise RuntimeError(f"Stage3A source changed: {rel}")
    verify_stage3a_provenance(source, expected, warm_start=w0, allow_any_w0=False)
    return source, expected, w0


def panel(original, edits, masks, destination, patient):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 3, figsize=(9, 10), constrained_layout=True)
    low, high = np.percentile(original, [1, 99])
    delta_max = max(float(np.abs(edits[r]-original).max()) for r in ROLE_NAMES)
    for i, role in enumerate(ROLE_NAMES):
        yy, xx = np.where(masks[role]); margin = 8
        region = (slice(max(0, yy.min()-margin), min(original.shape[0], yy.max()+margin+1)),
                  slice(max(0, xx.min()-margin), min(original.shape[1], xx.max()+margin+1)))
        for j, values in enumerate((original, edits[role], edits[role]-original)):
            ax = axes[i, j]
            ax.imshow(values[region], cmap="gray" if j < 2 else "coolwarm",
                      vmin=low if j < 2 else -delta_max, vmax=high if j < 2 else delta_max)
            ax.contour(masks[role][region], levels=[.5], colors=["#00b8b0"], linewidths=.7)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(("Original input", "Energy-matched edit", "Edit minus original")[j])
            if j == 0: ax.set_ylabel(role)
    fig.suptitle(f"{patient} | TRAIN only | dose 1\nTexture transplant, NOT verified healthy tissue; NOT model segmentation", fontsize=11)
    fig.savefig(destination, dpi=120); plt.close(fig)


def run():
    if OUTPUT.exists():
        raise RuntimeError("Existing diagnostic identity; no overwrite/retry")
    source, hashes, w0 = preflight()
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]):
        model = UNet(1).eval()
    model.load_state_dict(torch.load(w0, map_location="cpu", weights_only=False)["model"])
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    calls, rows, cases = 0, [], []
    started = time.monotonic()
    OUTPUT.mkdir()
    binding = {"source_inventory_sha256": SOURCE_HASH_LIST, "w0_sha256": file_sha256(w0),
               "source_sha256": {name: file_sha256(Path(__file__).parent/name) for name in
                                 ("run_texture_diagnostic.py", "counterfactual_texture.py")},
               "patients": list(FIXED_PATIENT_IDS), "validation_pixels_loaded": 0, "test_pixels_loaded": 0,
               "optimizer_updates": 0, "device": "cpu", "torch": torch.__version__,
               "status": "started_diagnostic_only", "protected_training_allowed": False}
    atomic_write_json(OUTPUT/"RUN_START.json", binding)

    def encode(image):
        nonlocal calls
        with torch.inference_mode():
            feature, _ = encode_unet(model, torch.from_numpy(image)[None, None])
        calls += 1
        if not torch.isfinite(feature).all(): raise RuntimeError("nonfinite feature")
        return feature.numpy().copy()

    try:
        for pid in FIXED_PATIENT_IDS:
            source_reads = {}
            case = load_stage3a_case(source, pid, hashes, source_reads)
            original, labels = case["original"], case["labels"]
            masks = {"lesion": case["edit_roi"], **{f"sham{i}": m for i, m in enumerate(case["sham_masks"])}}
            edits, decisions = {}, {}
            for role in ROLE_NAMES:
                try:
                    edits[role], decisions[role] = texture_transplant(original, labels, masks[role])
                except IneligibleTextureEdit as error:
                    decisions[role] = {"ineligible": str(error)}
            out = OUTPUT/pid; out.mkdir()
            record = {"patient": pid, "source_reads": source_reads, "decisions": decisions}
            if len(edits) != 4:
                record["status"] = "ineligible_no_fallback"
                atomic_write_json(out/"record.json", record); cases.append(record)
                print(pid, record["status"], flush=True); continue
            bundle = verify_perturbation_bundle(original, edits, masks)
            if bundle["uninformative"]:
                record["status"] = "uninformative_zero_energy"
                atomic_write_json(out/"record.json", record); cases.append(record); continue
            record.update(status="diagnostic_complete_not_validated", e_star=bundle["e_star"], energies=bundle["energies"])
            clean = encode(original)
            if not np.array_equal(clean, encode(original)): raise RuntimeError("clean repeat changed")
            denominator = np.mean(np.abs(clean), axis=(0, 2, 3)) + 1e-6
            np.savez_compressed(out/"source.npz", image=original, labels=labels, clean_features=clean, **masks)
            for dose in DOSES:
                matched = match_bundle_at_dose(original, bundle["deltas"], masks, bundle["energies"], bundle["e_star"], dose)
                vectors, normalized, stats = [], [], {}
                for role in ROLE_NAMES:
                    edited = matched["edited"][role]
                    vector = np.mean(np.abs(encode(edited)-clean), axis=(0, 2, 3))
                    norm = vector/denominator
                    np.savez_compressed(out/f"{role}_dose_{dose:g}.npz", edited=edited,
                                        transplant=edits[role], support=masks[role], feature_delta=vector, normalized=norm)
                    vectors.append(vector); normalized.append(norm)
                    stats[role] = matched["stats"][role]
                contrast = vectors[0] - np.median(np.stack(vectors[1:]), axis=0)
                normalized_contrast = normalized[0] - np.median(np.stack(normalized[1:]), axis=0)
                rows.append({"patient": pid, "dose": dose, "mean_raw_contrast": float(contrast.mean()),
                             "mean_normalized_contrast": float(normalized_contrast.mean()), "stats": stats})
                if dose == 1: panel(original, matched["edited"], masks, out/"panel.png", pid)
            atomic_write_json(out/"record.json", record); cases.append(record)
            print(pid, record["status"], flush=True)
        if not all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items()):
            raise RuntimeError("model or BN changed")
        if any(p.grad is not None for p in model.parameters()): raise RuntimeError("parameter gradient produced")
        preflight()
        aggregates = []
        for dose in DOSES:
            rr = [r for r in rows if r["dose"] == dose]
            aggregates.append({"dose": dose, "n": len(rr), "positive": sum(r["mean_raw_contrast"] > 0 for r in rr),
                               "median_raw_contrast": float(np.median([r["mean_raw_contrast"] for r in rr])) if rr else None,
                               "median_normalized_contrast": float(np.median([r["mean_normalized_contrast"] for r in rr])) if rr else None})
        result = {**binding, "status": "diagnostic_complete_pending_independent_audit",
                  "cases": cases, "rows": rows, "aggregates": aggregates, "encoder_calls": calls,
                  "elapsed_seconds": time.monotonic()-started, "model_and_bn_unchanged": True,
                  "caveat": "Selected TRAIN cases, reused diagnostic cohort, texture transplant is not verified healthy tissue. Positive contrast alone cannot authorize protected training."}
        atomic_write_json(OUTPUT/"summary.json", result)
        inventory = {str(p.relative_to(OUTPUT)): file_sha256(p) for p in sorted(OUTPUT.rglob("*")) if p.is_file()}
        atomic_write_json(OUTPUT/"output_hashes.json", inventory)
        print(json.dumps({"status": result["status"], "aggregates": aggregates, "seconds": result["elapsed_seconds"]}))
        return result
    except BaseException as error:
        atomic_write_json(OUTPUT/"FAILED.json", {"error": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    run()

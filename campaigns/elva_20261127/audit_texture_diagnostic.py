"""Separate read-only artifact/model audit; acceptance is diagnostic only."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from campaigns.elva_20261127.run_texture_diagnostic import OUTPUT, preflight
from campaigns.elva_20261127.counterfactual_texture import texture_transplant, IneligibleTextureEdit
from fibroid.model import UNet
from fibroid.experiment import file_sha256, atomic_write_json
from fibroid.qc_edits import binary_disk
from fibroid.qc_energy_audit import FIXED_PATIENT_IDS

ROLES = ("lesion", "sham0", "sham1", "sham2")
DOSES = (.25, .5, 1.)


def verify_edit(original, labels, mask, transplant, edited, decision, target_rms):
    """Independently reconstruct translated pixels and bounded RMS scaling."""
    yy, xx = np.where(mask)
    dy, dx = decision["dy"], decision["dx"]
    if (not np.isfinite(edited).all() or edited.dtype != np.float32
            or np.any(yy+dy < 0) or np.any(xx+dx < 0)
            or np.any(yy+dy >= len(original)) or np.any(xx+dx >= original.shape[1])):
        raise RuntimeError("invalid edited pixels/donor geometry")
    donor_y, donor_x = yy+dy, xx+dx
    forbidden = ndimage.binary_dilation(labels == 3, structure=binary_disk(3))
    if not (labels[donor_y, donor_x] == 1).all() or forbidden[donor_y, donor_x].any() or mask[donor_y, donor_x].any():
        raise RuntimeError("invalid donor labels/clearance/overlap")
    expected = original.copy(); expected[mask] = original[donor_y, donor_x]
    np.testing.assert_array_equal(transplant, expected)
    delta = transplant.astype(np.float64)-original
    energy = float(np.sqrt(np.mean(delta[mask]**2)))
    if not np.isfinite(target_rms) or not 0 < target_rms <= energy:
        raise RuntimeError("invalid/amplifying dose")
    expected = (original.astype(np.float64)+delta*(target_rms/energy)).astype(np.float32)
    np.testing.assert_array_equal(edited, expected)
    np.testing.assert_array_equal(edited[~mask], original[~mask])
    measured = float(np.sqrt(np.mean((edited.astype(np.float64)[mask]-original[mask])**2)))
    if abs(measured-target_rms) > 1e-7+1e-4*target_rms:
        raise RuntimeError("RMS mismatch")
    return measured


def audit():
    if (OUTPUT/"AUDIT.json").exists(): raise RuntimeError("Existing audit; no overwrite")
    source, source_hashes, w0 = preflight()
    manifest = json.loads((OUTPUT/"output_hashes.json").read_text())
    observed = {str(p.relative_to(OUTPUT)) for p in OUTPUT.rglob("*") if p.is_file()}
    if observed != set(manifest) | {"output_hashes.json"}: raise RuntimeError("extra/missing artifacts")
    for rel, expected in manifest.items():
        path = OUTPUT/rel
        if not path.resolve().is_relative_to(OUTPUT.resolve()) or file_sha256(path) != expected:
            raise RuntimeError("artifact hash mismatch")
    summary = json.loads((OUTPUT/"summary.json").read_text())
    if (summary["patients"] != list(FIXED_PATIENT_IDS) or summary["protected_training_allowed"]
            or summary["optimizer_updates"] or summary["validation_pixels_loaded"] or summary["test_pixels_loaded"]):
        raise RuntimeError("protocol/split mismatch")
    for name, expected in summary["source_sha256"].items():
        if file_sha256(Path(__file__).parent/name) != expected: raise RuntimeError("execution source changed")
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]): model = UNet(1).eval()
    model.load_state_dict(torch.load(w0, map_location="cpu", weights_only=False)["model"])
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    box, calls, rows, eligible, excluded = {}, 0, [], [], []
    def hook(_module, _inputs, feature): box["feature"] = feature.detach().numpy().copy()
    handle = model.encoders[-1].register_forward_hook(hook)
    def forward(image):
        nonlocal calls
        with torch.inference_mode(): logits = model(torch.from_numpy(image)[None, None])
        calls += 1
        if not torch.isfinite(logits).all() or not np.isfinite(box["feature"]).all(): raise RuntimeError("nonfinite model output")
        return box["feature"].copy()
    try:
        for pid in FIXED_PATIENT_IDS:
            with np.load(source/"cases"/pid/"original.npz", allow_pickle=False) as z:
                original, labels = z["image"], z["labels"]
                masks = {"lesion": z["edit_roi"].astype(bool), **{f"sham{i}": z[f"sham{i}"].astype(bool) for i in range(3)}}
            record = json.loads((OUTPUT/pid/"record.json").read_text())
            assert record == next(c for c in summary["cases"] if c["patient"] == pid)
            assert record["source_reads"][f"cases/{pid}/original.npz"] == source_hashes[f"cases/{pid}/original.npz"]
            successful = 0
            for role in ROLES:
                try:
                    _, decision = texture_transplant(original, labels, masks[role]); successful += 1
                    assert decision == record["decisions"][role]
                except IneligibleTextureEdit as error:
                    assert record["decisions"][role] == {"ineligible": str(error)}
            if successful < 4:
                assert record["status"] == "ineligible_no_fallback"
                assert set(p.name for p in (OUTPUT/pid).iterdir()) == {"record.json"}
                excluded.append(pid); continue
            if record["status"] != "diagnostic_complete_not_validated": raise RuntimeError("unexpected informative status")
            eligible.append(pid); clean = forward(original)
            np.testing.assert_array_equal(clean, forward(original))
            with np.load(OUTPUT/pid/"source.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["image"], original); np.testing.assert_array_equal(z["labels"], labels)
                np.testing.assert_array_equal(z["clean_features"], clean)
                for role in ROLES: np.testing.assert_array_equal(z[role], masks[role])
            denominator = np.mean(np.abs(clean), axis=(0, 2, 3))+1e-6
            energies = []
            for dose in DOSES:
                raw, norms, measured = [], [], []
                recorded = next(r for r in summary["rows"] if r["patient"] == pid and r["dose"] == dose)
                for role in ROLES:
                    with np.load(OUTPUT/pid/f"{role}_dose_{dose:g}.npz", allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["support"], masks[role])
                        measured.append(verify_edit(original, labels, masks[role], z["transplant"], z["edited"], record["decisions"][role], dose*record["e_star"]))
                        energy = float(np.sqrt(np.mean((z["transplant"].astype(float)[masks[role]]-original[masks[role]])**2)))
                        assert abs(energy-record["energies"][role]) < 1e-12
                        if dose == 1: energies.append(energy)
                        vec = np.mean(np.abs(forward(z["edited"])-clean), axis=(0, 2, 3))
                        np.testing.assert_array_equal(z["feature_delta"], vec)
                        np.testing.assert_array_equal(z["normalized"], vec/denominator)
                        assert abs(recorded["stats"][role]["measured_rms"]-measured[-1]) < 1e-12
                        raw.append(vec); norms.append(vec/denominator)
                assert max(measured)-min(measured) <= 1e-7+1e-4*dose*record["e_star"]
                raw_con = float((raw[0]-np.median(np.stack(raw[1:]), axis=0)).mean())
                norm_con = float((norms[0]-np.median(np.stack(norms[1:]), axis=0)).mean())
                assert raw_con == recorded["mean_raw_contrast"] and norm_con == recorded["mean_normalized_contrast"]
                rows.append(dict(patient=pid, dose=dose, raw=raw_con, normalized=norm_con))
            assert min(energies) == record["e_star"]
        for aggregate in summary["aggregates"]:
            rr = [r for r in rows if r["dose"] == aggregate["dose"]]
            assert aggregate["n"] == len(rr) and aggregate["positive"] == sum(r["raw"] > 0 for r in rr)
            assert aggregate["median_raw_contrast"] == float(np.median([r["raw"] for r in rr]))
            assert aggregate["median_normalized_contrast"] == float(np.median([r["normalized"] for r in rr]))
        assert len(rows) == len(summary["rows"]) == len(eligible)*3
        assert calls == summary["encoder_calls"] == len(eligible)*14
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items())
        assert all(p.grad is None for p in model.parameters())
    finally: handle.remove()
    result = {"status": "diagnostic_artifacts_verified_not_training_approval", "full_model_forwards": calls,
              "eligible_patients": eligible, "excluded_patients": excluded, "source_and_output_hashes_verified": True,
              "summary_sha256": file_sha256(OUTPUT/"summary.json"), "inventory_sha256": file_sha256(OUTPUT/"output_hashes.json"),
              "auditor_sha256": file_sha256(__file__), "protected_training_allowed": False,
              "independent_human_or_clinical_review": False, "aggregates": summary["aggregates"]}
    atomic_write_json(OUTPUT/"AUDIT.json", result)
    print(json.dumps(result))
    return result


if __name__ == "__main__": audit()

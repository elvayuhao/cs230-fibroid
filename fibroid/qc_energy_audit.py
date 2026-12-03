"""Stage-3B local amplitude-matched feature diagnostic runner.

Reads preserved Stage-3A audit artifacts (no overwrite). Writes only under
``run_outputs/stage3_qc_energy_matched_v1/``. No optimizer, Modal, or W&B.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import MYOMA
from .experiment import SOURCE_COMMIT_DEFAULT, dirty_diff_hash, file_sha256, git_commit
from .frozen_bn import FrozenBNRunningStats, snapshot_bn_running_buffers
from .model import UNet
from .qc_audit import refuse_existing_audit_root, write_json_strict
from .qc_edits import EDIT_METHODS
from .qc_energy_match import (
    DOSES,
    E_STAR_MIN,
    ROLE_NAMES,
    RMS_ATOL,
    RMS_RTOL,
    match_bundle_at_dose,
    verify_perturbation_bundle,
)
from .qc_features import (
    capture_numpy_rng,
    capture_torch_rng,
    channel_sensitivity,
    encode_unet,
    enrichment_vs_chance,
    lesion_minus_sham_contrast,
    overlap_fraction,
    restore_numpy_rng,
    restore_torch_rng,
    signed_rsc_channel_ranks,
    snapshot_param_grads,
    snapshot_param_values,
    stage2_rsc_drop_indices_parity,
)
from .rsc_suppress import CHANNEL_DROP_RATIO, n_drop_channels
from .train import load_warm_start

W0_EXPECTED_SHA256 = "b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3"
EXPECTED_SPLIT_HASH = "2c2fbd385c44bd6b"
EXPECTED_FOLDS_SHA256 = "c5d025bf53c2dec8f0af4ac7a29b568616f795310a4606f7d7b2e08b33961a4b"

DEFAULT_STAGE3A_AUDIT = Path("campaigns/elva_20261116/run_outputs/stage3_qc_v1/audit")
DEFAULT_HASHES = Path(
    "campaigns/elva_20261116/run_outputs/stage3_qc_v1/independent_analysis/source_output_hashes.json"
)
DEFAULT_OUT = Path("campaigns/elva_20261116/run_outputs/stage3_qc_energy_matched_v1")
DEFAULT_W0 = Path(
    "campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt"
)

FIXED_PATIENT_IDS = (
    "UMD_221129_003",
    "UMD_221129_004",
    "UMD_221129_005",
    "UMD_221129_006",
    "UMD_221129_007",
    "UMD_221129_010",
    "UMD_221129_012",
    "UMD_221129_013",
    "UMD_221129_017",
    "UMD_221129_018",
    "UMD_221129_020",
    "UMD_221129_021",
)


def _set_threads(n: int = 4) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    torch.set_num_threads(n)


def load_source_hashes(path: Path) -> dict[str, str]:
    return json.loads(Path(path).read_text())


def assert_source_file_hash(audit_root: Path, rel: str, expected: dict[str, str]) -> str:
    if rel not in expected:
        raise RuntimeError(f"missing expected hash entry for {rel}")
    got = file_sha256(audit_root / rel)
    if got != expected[rel]:
        raise RuntimeError(f"source hash mismatch for {rel}: {got} != {expected[rel]}")
    return got


def assert_known_patient_id(patient_id: str) -> None:
    """Reject unknown IDs before any patient array read."""
    if patient_id not in FIXED_PATIENT_IDS:
        raise RuntimeError(f"unknown/non-fixed patient ID refused before array read: {patient_id}")


def verify_stage3a_provenance(
    audit_root: Path,
    expected_hashes: dict[str, str],
    *,
    warm_start: Path,
    allow_any_w0: bool,
) -> dict[str, Any]:
    """Verify Stage3A identity fields against constants; return recorded source SHAs."""
    source_reads: dict[str, str] = {}
    for rel in ("summary.json", "config.json", "launch_identity.json", "selection_manifest.json"):
        source_reads[rel] = assert_source_file_hash(audit_root, rel, expected_hashes)

    config = json.loads((audit_root / "config.json").read_text())
    launch = json.loads((audit_root / "launch_identity.json").read_text())
    summary_a = json.loads((audit_root / "summary.json").read_text())
    selection = json.loads((audit_root / "selection_manifest.json").read_text())

    for label, got, exp in (
        ("config.folds_sha256", config.get("folds_sha256"), EXPECTED_FOLDS_SHA256),
        ("config.split_hash", config.get("split_hash"), EXPECTED_SPLIT_HASH),
        ("config.w0_sha256", config.get("w0_sha256"), W0_EXPECTED_SHA256),
        ("launch.folds_sha256", launch.get("folds_sha256"), EXPECTED_FOLDS_SHA256),
        ("launch.split_hash_expected", launch.get("split_hash_expected"), EXPECTED_SPLIT_HASH),
        ("launch.w0_sha256", launch.get("w0_sha256"), W0_EXPECTED_SHA256),
    ):
        if got != exp:
            raise RuntimeError(f"Stage3A {label} mismatch: {got!r} != {exp!r}")

    sel_split = selection.get("split_hash")
    if sel_split is not None and sel_split != EXPECTED_SPLIT_HASH:
        raise RuntimeError(f"selection_manifest.split_hash mismatch: {sel_split}")

    if summary_a.get("selected_ids") != list(FIXED_PATIENT_IDS):
        raise RuntimeError(
            f"Stage3A selected_ids mismatch:\n{summary_a.get('selected_ids')}\n!=\n{list(FIXED_PATIENT_IDS)}"
        )

    w0_sha = file_sha256(warm_start)
    source_reads["warm_start"] = w0_sha
    if w0_sha != W0_EXPECTED_SHA256 and not allow_any_w0:
        raise RuntimeError(f"W0 SHA mismatch: {w0_sha} != {W0_EXPECTED_SHA256}")
    if w0_sha != config.get("w0_sha256") and not allow_any_w0:
        raise RuntimeError("warm-start SHA disagrees with Stage3A config.w0_sha256")

    return {
        "summary": summary_a,
        "config": config,
        "launch": launch,
        "selection": selection,
        "w0_sha256": w0_sha,
        "source_reads": source_reads,
    }


def load_stage3a_case(
    audit_root: Path,
    patient_id: str,
    expected_hashes: dict[str, str],
    source_reads: dict[str, str],
) -> dict[str, Any]:
    """Load original + method edits/masks; assert provenance hashes for every file used."""
    assert_known_patient_id(patient_id)
    case_rel = f"cases/{patient_id}"
    original_rel = f"{case_rel}/original.npz"
    record_rel = f"{case_rel}/record.json"
    source_reads[original_rel] = assert_source_file_hash(audit_root, original_rel, expected_hashes)
    source_reads[record_rel] = assert_source_file_hash(audit_root, record_rel, expected_hashes)
    with np.load(audit_root / original_rel) as data:
        original = np.asarray(data["image"], dtype=np.float32)
        labels = np.asarray(data["labels"])
        edit_roi = np.asarray(data["edit_roi"], dtype=bool)
        full_myoma = np.asarray(data["full_myoma"], dtype=bool)
        sham_masks = [np.asarray(data[f"sham{i}"], dtype=bool) for i in range(3)]
    if not np.array_equal(full_myoma, labels == MYOMA):
        raise RuntimeError(f"{patient_id}: full_myoma != (labels==MYOMA)")
    # Strengthen: every ROI pixel must lie within full_myoma.
    if bool((edit_roi & ~full_myoma).any()):
        raise RuntimeError(f"{patient_id}: edit ROI not a subset of full_myoma")
    if not edit_roi.any():
        raise RuntimeError(f"{patient_id}: empty edit ROI")
    record = json.loads((audit_root / record_rel).read_text())
    methods = {}
    for method in EDIT_METHODS:
        edited = {}
        masks = {"lesion": edit_roi, "sham0": sham_masks[0], "sham1": sham_masks[1], "sham2": sham_masks[2]}
        for role, fname in (
            ("lesion", f"{method}_lesion.npz"),
            ("sham0", f"{method}_sham0.npz"),
            ("sham1", f"{method}_sham1.npz"),
            ("sham2", f"{method}_sham2.npz"),
        ):
            rel = f"{case_rel}/{fname}"
            source_reads[rel] = assert_source_file_hash(audit_root, rel, expected_hashes)
            with np.load(audit_root / rel) as blob:
                ed = np.asarray(blob["edited"], dtype=np.float32)
                mk = np.asarray(blob["mask"], dtype=bool)
            if not np.array_equal(mk, masks[role]):
                raise RuntimeError(f"{patient_id}/{method}/{role}: mask mismatch vs original.npz")
            edited[role] = ed
        methods[method] = {"edited": edited, "masks": masks}
    return {
        "id": patient_id,
        "original": original,
        "labels": labels,
        "edit_roi": edit_roi,
        "full_myoma": full_myoma,
        "sham_masks": sham_masks,
        "methods": methods,
        "stage3a_record": record,
    }


def _sensitivity_block(
    model: torch.nn.Module,
    bottleneck_clean: torch.Tensor,
    edited_by_role: dict[str, np.ndarray],
    *,
    device: torch.device,
    rsc_indices: list[int],
    forward_counter: dict[str, int],
) -> dict[str, Any]:
    """Sensitivity vs reused clean bottleneck (no re-encode of original)."""
    bn0 = bottleneck_clean.to(device)
    n_drop = len(rsc_indices)
    n_channels = int(bn0.shape[1])
    lesion_sens = None
    sham_raw, sham_norm = [], []
    role_out = {}
    for role in ROLE_NAMES:
        xt = torch.from_numpy(edited_by_role[role])[None, None].to(device)
        with torch.no_grad():
            bn_e, _ = encode_unet(model, xt)
            forward_counter["edited_encodes"] = forward_counter.get("edited_encodes", 0) + 1
        sens = channel_sensitivity(bn0, bn_e)
        role_out[role] = {
            "raw_abs_diff": sens["raw_abs_diff"].tolist(),
            "normalized": sens["normalized"].tolist(),
            "denom": sens["denom"].tolist(),
            "near_zero_denom": sens["near_zero_denom"].tolist(),
        }
        if role == "lesion":
            lesion_sens = sens
        else:
            sham_raw.append(sens["raw_abs_diff"])
            sham_norm.append(sens["normalized"])
    contrast_raw = lesion_minus_sham_contrast(lesion_sens["raw_abs_diff"], sham_raw)
    contrast_norm = lesion_minus_sham_contrast(lesion_sens["normalized"], sham_norm)
    top_raw = np.argsort(-contrast_raw)[:n_drop]
    top_norm = np.argsort(-contrast_norm)[:n_drop]
    rsc_set = set(int(i) for i in rsc_indices)
    top_raw_set = set(int(i) for i in top_raw.tolist())
    top_norm_set = set(int(i) for i in top_norm.tolist())
    return {
        "roles": role_out,
        "contrast_raw": contrast_raw.tolist(),
        "contrast_normalized": contrast_norm.tolist(),
        "top_contrast_raw_indices": top_raw.tolist(),
        "top_contrast_normalized_indices": top_norm.tolist(),
        "rsc_overlap_fraction_raw": overlap_fraction(rsc_set, top_raw_set, n_drop),
        "rsc_overlap_fraction_normalized": overlap_fraction(rsc_set, top_norm_set, n_drop),
        "rsc_enrichment_vs_chance_raw": enrichment_vs_chance(rsc_set, top_raw_set, n_drop, n_channels),
        "rsc_enrichment_vs_chance_normalized": enrichment_vs_chance(
            rsc_set, top_norm_set, n_drop, n_channels
        ),
        "mean_contrast_raw": float(np.mean(contrast_raw)),
        "mean_contrast_normalized": float(np.mean(contrast_norm)),
        "reused_clean_bottleneck": True,
    }


def _save_dose_panel(path: Path, original: np.ndarray, edited: dict[str, np.ndarray], title: str) -> None:
    """Common original-image scale + common symmetric Δ scale; all four roles once each."""
    path.parent.mkdir(parents=True, exist_ok=True)
    diffs = {role: edited[role].astype(np.float64) - original.astype(np.float64) for role in ROLE_NAMES}
    vmin = float(np.min(original))
    vmax = float(np.max(original))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = 0.0, 1.0
    dmax = max(float(np.max(np.abs(d))) for d in diffs.values())
    if not np.isfinite(dmax) or dmax == 0:
        dmax = 1e-6

    fig, axes = plt.subplots(2, 5, figsize=(14, 5.5))
    im0 = axes[0, 0].imshow(original, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("original")
    for ax, role in zip(axes[0, 1:], ROLE_NAMES):
        ax.imshow(edited[role], cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(role)
    axes[1, 0].axis("off")
    for ax, role in zip(axes[1, 1:], ROLE_NAMES):
        ax.imshow(diffs[role], cmap="gray", vmin=-dmax, vmax=dmax)
        ax.set_title(f"{role} Δ")
    for ax in axes.ravel():
        ax.axis("off")
    fig.colorbar(im0, ax=axes[0, :].ravel().tolist(), fraction=0.02, pad=0.02)
    fig.suptitle(title + "\n(not healthy reconstruction)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_patient_method(
    model: torch.nn.Module,
    case: dict[str, Any],
    method: str,
    out_dir: Path,
    *,
    device: torch.device,
    rsc_indices: list[int],
    bottleneck_clean: torch.Tensor,
    forward_counter: dict[str, int],
) -> dict[str, Any]:
    bundle = case["methods"][method]
    verified = verify_perturbation_bundle(case["original"], bundle["edited"], bundle["masks"])
    base = {
        "id": case["id"],
        "method": method,
        "energies": verified["energies"],
        "e_star": verified["e_star"],
        "areas": verified["areas"],
        "uninformative": verified["uninformative"],
        "e_star_min": E_STAR_MIN,
        "doses": list(DOSES),
        "label": "PARTIAL HYPOTHETICAL PERTURBATIONS",
    }
    s3a = case["stage3a_record"]["methods"].get(method, {})
    base["stage3a_comparison"] = {
        "lesion_rms": s3a.get("lesion_edit_stats", {}).get("rms_edit_energy"),
        "sham_rms": [s.get("rms_edit_energy") for s in s3a.get("sham_edit_stats", [])],
        "rsc_overlap_fraction_raw": s3a.get("rsc_overlap_fraction_raw"),
        "mean_note": "Stage3A unmatched energies; Stage3B matches to E_star",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    if verified["uninformative"]:
        write_json_strict(out_dir / "record.json", {**base, "status": "uninformative", "dose_results": {}})
        return {**base, "status": "uninformative", "dose_results": {}}

    dose_results = {}
    for dose in DOSES:
        matched = match_bundle_at_dose(
            case["original"],
            verified["deltas"],
            bundle["masks"],
            verified["energies"],
            verified["e_star"],
            dose,
        )
        dose_dir = out_dir / f"dose_{dose:g}"
        dose_dir.mkdir(parents=True, exist_ok=True)
        for role in ROLE_NAMES:
            np.savez_compressed(
                dose_dir / f"{role}.npz",
                edited=matched["edited"][role],
                delta_prime=matched["delta_primes"][role].astype(np.float32),
                rounded_diff=matched["rounded_diffs"][role].astype(np.float32),
                mask=bundle["masks"][role].astype(np.uint8),
            )
        _save_dose_panel(
            dose_dir / "panel.png",
            case["original"],
            matched["edited"],
            title=f"{case['id']} {method} a={dose} PARTIAL HYPOTHETICAL PERTURBATIONS",
        )
        sens = _sensitivity_block(
            model,
            bottleneck_clean,
            matched["edited"],
            device=device,
            rsc_indices=rsc_indices,
            forward_counter=forward_counter,
        )
        dose_results[str(dose)] = {
            "dose": dose,
            "matched_rms": matched["matched_rms"],
            "target_rms": matched["target_rms"],
            "measured_rms": matched["measured_rms"],
            "stats": matched["stats"],
            "sensitivity": sens,
            "rtol": RMS_RTOL,
            "atol": RMS_ATOL,
        }
    record = {**base, "status": "complete", "dose_results": dose_results}
    write_json_strict(out_dir / "record.json", record)
    return record


def _dose_response_plot(out_root: Path, patient_records: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, method in zip(axes, EDIT_METHODS):
        for rec in patient_records:
            mrec = rec["methods"].get(method)
            if not mrec or mrec.get("status") != "complete":
                continue
            xs, ys = [], []
            for dose in DOSES:
                d = mrec["dose_results"][str(dose)]
                xs.append(dose)
                ys.append(d["sensitivity"]["mean_contrast_raw"])
            ax.plot(xs, ys, marker="o", alpha=0.75, label=rec["id"].split("_")[-1])
        ax.set_title(method)
        ax.set_xlabel("dose a")
        ax.set_ylabel("mean raw lesion−median(sham) contrast")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2, loc="best")
    fig.suptitle("Stage3B dose-response (descriptive; not causal)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_root / "dose_response.png", dpi=120)
    plt.close(fig)


def _write_failure_summary(
    out_dir: Path,
    *,
    phase: str,
    error: str,
    extra: dict | None = None,
    owned_output_root: bool,
) -> dict[str, Any]:
    """Write failure summary only into a root this invocation created/owns."""
    summary = {
        "status": "failed",
        "failure_phase": phase,
        "error": error,
        "n_patients": len(FIXED_PATIENT_IDS),
        "n_complete_patients": 0,
        "n_failures": len(FIXED_PATIENT_IDS),
        "wandb": {"published": False},
    }
    if extra:
        summary.update(extra)
    if not owned_output_root:
        # Never create/overwrite an unowned (pre-existing) audit root.
        return summary
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_strict(out_dir / "summary.json", summary)
    return summary


def _forward_accounting(n_patients: int) -> dict[str, Any]:
    """Explicit bounded budget: 12 ranking + 12 parity + 288 edited encodes = 312."""
    ranking = n_patients
    parity = n_patients
    edited = n_patients * len(EDIT_METHODS) * len(DOSES) * len(ROLE_NAMES)
    total = ranking + parity + edited
    return {
        "n_patients": n_patients,
        "ranking_calls_budget": ranking,
        "parity_calls_budget": parity,
        "edited_encodes_budget": edited,
        "total_encoder_ranking_budget": total,
        "note": (
            f"explicit {total} encoder/ranking calls is the bounded Stage3B budget "
            "(refined from the earlier <=300 estimate; not an overnight sweep)"
        ),
    }


def run_energy_matched_audit(
    *,
    stage3a_audit: Path = DEFAULT_STAGE3A_AUDIT,
    hashes_path: Path = DEFAULT_HASHES,
    out_dir: Path = DEFAULT_OUT,
    warm_start: Path = DEFAULT_W0,
    allow_any_w0: bool = False,
    source_commit: str | None = None,
    dirty_hash: str | None = None,
) -> dict[str, Any]:
    _set_threads(4)
    stage3a_audit = Path(stage3a_audit)
    out_dir = Path(out_dir)
    hashes_path = Path(hashes_path)
    warm_start = Path(warm_start)

    # Overwrite refusal MUST stay outside any catch that writes into out_dir.
    refuse_existing_audit_root(out_dir)

    # Whole-run RNG fence (includes model construction / warm-start).
    rng_t0, rng_n0 = capture_torch_rng(), capture_numpy_rng()
    owned_output_root = False
    try:
        launch_source = source_commit or git_commit() or SOURCE_COMMIT_DEFAULT
        launch_dirty = dirty_hash if dirty_hash is not None else dirty_diff_hash()
        out_dir.mkdir(parents=True, exist_ok=True)
        owned_output_root = True

        hashes_manifest_sha = file_sha256(hashes_path)
        expected_hashes = load_source_hashes(hashes_path)
        try:
            provenance = verify_stage3a_provenance(
                stage3a_audit,
                expected_hashes,
                warm_start=warm_start,
                allow_any_w0=allow_any_w0,
            )
        except Exception as exc:
            return _write_failure_summary(
                out_dir,
                phase="preflight_provenance",
                error=str(exc),
                owned_output_root=owned_output_root,
            )
        w0_sha = provenance["w0_sha256"]
        source_reads = dict(provenance["source_reads"])
        source_reads["hashes_manifest"] = hashes_manifest_sha

        identity = {
            "stage": "stage3b_energy_matched_v1",
            "source_commit": launch_source,
            "dirty_hash": launch_dirty,
            "w0_sha256": w0_sha,
            "folds_sha256": EXPECTED_FOLDS_SHA256,
            "split_hash": EXPECTED_SPLIT_HASH,
            "stage3a_audit": str(stage3a_audit),
            "hashes_manifest": str(hashes_path),
            "hashes_manifest_sha256": hashes_manifest_sha,
            "fixed_patient_ids": list(FIXED_PATIENT_IDS),
            "doses": list(DOSES),
            "methods": list(EDIT_METHODS),
            "e_star_min": E_STAR_MIN,
            "rms_rtol": RMS_RTOL,
            "rms_atol": RMS_ATOL,
            "scientific_limits": [
                "amplitude matching addresses only one confound",
                "geometry/context/direction/texture remain unmatched",
                "PARTIAL HYPOTHETICAL PERTURBATIONS, not removed/healthy tissue",
                "not clinical/generalization/causal evidence",
                "no edited-image segmentation accuracy vs unchanged labels",
            ],
            "captured_before_processing": True,
            "source_reads": source_reads,
        }
        write_json_strict(out_dir / "launch_identity.json", identity)

        device = torch.device("cpu")
        model = UNet(1, variant="standard").to(device)
        warm_meta = load_warm_start(model, warm_start, device)
        model.eval()
        FrozenBNRunningStats(model).enforce(model)
        params_before = snapshot_param_values(model)
        grads_before = snapshot_param_grads(model)
        bn_before = snapshot_bn_running_buffers(model)
        write_json_strict(
            out_dir / "model_state_before.json",
            {
                "n_parameters": len(params_before),
                "n_bn_buffers": len(bn_before),
                "any_param_grad": any(g is not None for g in grads_before.values()),
                "w0_sha256": w0_sha,
            },
        )

        patient_records = []
        failures = []
        forward_counter = {
            "ranking_calls": 0,
            "parity_calls": 0,
            "edited_encodes": 0,
            "clean_bottleneck_reuses": 0,
        }

        for pid in FIXED_PATIENT_IDS:
            try:
                assert_known_patient_id(pid)
                case = load_stage3a_case(stage3a_audit, pid, expected_hashes, source_reads)
                x = torch.from_numpy(case["original"])[None, None].to(device)
                # Full-slice myoma target independent of edit ROI.
                y = torch.from_numpy(case["full_myoma"].astype(np.float32))[None, None].to(device)
                ranking = signed_rsc_channel_ranks(model, x, y)
                forward_counter["ranking_calls"] += 1
                parity = stage2_rsc_drop_indices_parity(model, x, y, mask_seed=0)
                forward_counter["parity_calls"] += 1
                if not torch.equal(ranking["drop_indices"][0], parity):
                    raise RuntimeError(f"{pid}: RSC ranking parity failed")
                rsc_indices = ranking["drop_indices"][0].tolist()
                bottleneck_clean = ranking["bottleneck"]
                forward_counter["clean_bottleneck_reuses"] += 1
                method_records = {}
                for method in EDIT_METHODS:
                    method_records[method] = run_patient_method(
                        model,
                        case,
                        method,
                        out_dir / "cases" / pid / method,
                        device=device,
                        rsc_indices=rsc_indices,
                        bottleneck_clean=bottleneck_clean,
                        forward_counter=forward_counter,
                    )
                prec = {
                    "id": pid,
                    "rsc_drop_indices": rsc_indices,
                    "full_myoma_area": int(case["full_myoma"].sum()),
                    "edit_roi_area": int(case["edit_roi"].sum()),
                    "target_definition": "all_myoma_pixels_on_slice",
                    "methods": method_records,
                    "status": "complete",
                }
                write_json_strict(out_dir / "cases" / pid / "patient_summary.json", prec)
                patient_records.append(prec)
            except Exception as exc:  # noqa: BLE001 — retain failure; do not swap patients
                failures.append({"id": pid, "error": str(exc)})
                (out_dir / "cases" / pid).mkdir(parents=True, exist_ok=True)
                write_json_strict(
                    out_dir / "cases" / pid / "patient_summary.json",
                    {"id": pid, "status": "failed", "error": str(exc)},
                )

        # Model state audit — fail closed; do not claim complete if corrupted.
        try:
            for name, p in model.named_parameters():
                if not torch.equal(params_before[name], p.detach().cpu()):
                    raise RuntimeError(f"parameter mutated: {name}")
            for p in model.parameters():
                prev = grads_before[id(p)]
                cur = p.grad
                if prev is None and cur is None:
                    continue
                if prev is None or cur is None or not torch.equal(prev, cur.detach().cpu()):
                    raise RuntimeError("parameter .grad mutated during Stage3B")
            bn_after = snapshot_bn_running_buffers(model)
            for name in bn_before:
                if not torch.equal(bn_before[name], bn_after[name]):
                    raise RuntimeError(f"BN buffer mutated: {name}")
        except Exception as exc:
            return _write_failure_summary(
                out_dir,
                phase="model_state_audit",
                error=str(exc),
                owned_output_root=owned_output_root,
                extra={
                    "n_complete_patients": len(patient_records),
                    "n_failures": len(failures) + 1,
                    "failures": failures,
                    "forward_counts": forward_counter,
                    "source_reads": source_reads,
                },
            )

        write_json_strict(
            out_dir / "model_state_after.json",
            {
                "params_unchanged": True,
                "bn_unchanged": True,
                "grads_unchanged": True,
                "n_failures": len(failures),
            },
        )
        write_json_strict(out_dir / "warm_start.json", warm_meta)
        # Update identity with full source_reads after patient loads.
        identity["source_reads"] = source_reads
        write_json_strict(out_dir / "launch_identity.json", identity)

        if patient_records:
            _dose_response_plot(out_dir, patient_records)

        distribution = []
        for prec in patient_records:
            for method in EDIT_METHODS:
                mrec = prec["methods"][method]
                if mrec.get("status") != "complete":
                    distribution.append(
                        {
                            "id": prec["id"],
                            "method": method,
                            "status": mrec.get("status"),
                            "e_star": mrec.get("e_star"),
                        }
                    )
                    continue
                for dose in DOSES:
                    d = mrec["dose_results"][str(dose)]
                    distribution.append(
                        {
                            "id": prec["id"],
                            "method": method,
                            "dose": dose,
                            "matched_rms": d["matched_rms"],
                            "mean_contrast_raw": d["sensitivity"]["mean_contrast_raw"],
                            "mean_contrast_normalized": d["sensitivity"]["mean_contrast_normalized"],
                            "rsc_overlap_fraction_raw": d["sensitivity"]["rsc_overlap_fraction_raw"],
                            "stage3a_rsc_overlap_fraction_raw": mrec["stage3a_comparison"].get(
                                "rsc_overlap_fraction_raw"
                            ),
                        }
                    )
        write_json_strict(out_dir / "per_patient_distribution.json", {"rows": distribution})

        # Bound: 12 ranking + 12 parity + 288 edited encodes = 312 (explicit; not <=300).
        accounting = _forward_accounting(len(FIXED_PATIENT_IDS))
        forward_counter["accounting"] = accounting
        forward_counter["expected_edited_encodes_if_all_informative"] = accounting["edited_encodes_budget"]
        forward_counter["within_edited_budget"] = (
            forward_counter["edited_encodes"] <= accounting["edited_encodes_budget"]
        )
        forward_counter["within_total_encoder_ranking_budget"] = (
            forward_counter["ranking_calls"]
            + forward_counter["parity_calls"]
            + forward_counter["edited_encodes"]
        ) <= accounting["total_encoder_ranking_budget"]
        write_json_strict(out_dir / "forward_counts.json", forward_counter)

        config = {
            **{k: v for k, v in identity.items() if k != "source_reads"},
            "channel_drop_ratio": CHANNEL_DROP_RATIO,
            "n_drop_channels_256": n_drop_channels(256),
            "out_dir": str(out_dir),
            "warm_start": str(warm_start),
            "forward_counts": forward_counter,
            "n_source_files_hashed": len(source_reads),
        }
        write_json_strict(out_dir / "config.json", config)

        complete = (
            len(failures) == 0
            and len(patient_records) == len(FIXED_PATIENT_IDS)
            and all(p.get("status") == "complete" for p in patient_records)
        )
        status = "complete" if complete else "incomplete"
        summary = {
            "status": status,
            "n_patients": len(FIXED_PATIENT_IDS),
            "n_complete_patients": len(patient_records),
            "n_failures": len(failures),
            "failures": failures,
            "fixed_patient_ids": list(FIXED_PATIENT_IDS),
            "doses": list(DOSES),
            "methods": list(EDIT_METHODS),
            "patient_ids_complete": [p["id"] for p in patient_records],
            "forward_counts": forward_counter,
            "hashes_manifest_sha256": hashes_manifest_sha,
            "n_source_files_hashed": len(source_reads),
            "wandb": {"published": False, "note": "publish only after supervisor review"},
            "config": config,
        }
        write_json_strict(out_dir / "summary.json", summary)
        return summary
    except Exception as exc:
        # Only write into a root this invocation owns; never after overwrite refusal.
        if owned_output_root:
            try:
                return _write_failure_summary(
                    out_dir,
                    phase="execution",
                    error=str(exc),
                    owned_output_root=True,
                )
            except Exception:
                return {"status": "failed", "failure_phase": "execution", "error": str(exc)}
        return {"status": "failed", "failure_phase": "execution", "error": str(exc)}
    finally:
        restore_torch_rng(rng_t0)
        restore_numpy_rng(rng_n0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage3a-audit", type=Path, default=DEFAULT_STAGE3A_AUDIT)
    parser.add_argument("--hashes", type=Path, default=DEFAULT_HASHES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_W0)
    parser.add_argument("--allow-any-w0", action="store_true")
    parser.add_argument("--source-commit", default=None)
    parser.add_argument("--dirty-hash", default=None)
    args = parser.parse_args(argv)
    summary = run_energy_matched_audit(
        stage3a_audit=args.stage3a_audit,
        hashes_path=args.hashes,
        out_dir=args.out_dir,
        warm_start=args.warm_start,
        allow_any_w0=args.allow_any_w0,
        source_commit=args.source_commit,
        dirty_hash=args.dirty_hash,
    )
    print(
        json.dumps(
            {
                "status": summary.get("status"),
                "n_complete_patients": summary.get("n_complete_patients"),
                "n_failures": summary.get("n_failures"),
                "failure_phase": summary.get("failure_phase"),
            },
            indent=2,
        )
    )
    incomplete = summary.get("status") != "complete"
    if incomplete:
        sys.exit(1)
    return summary


if __name__ == "__main__":
    main()

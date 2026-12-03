"""Stage-3B amplitude-matched perturbation tests (synthetic; no real-data run)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fibroid.data import MYOMA
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet
from fibroid.qc_audit import refuse_existing_audit_root
from fibroid.qc_edits import UTERINE_WALL
from fibroid.qc_energy_audit import (
    EXPECTED_FOLDS_SHA256,
    EXPECTED_SPLIT_HASH,
    FIXED_PATIENT_IDS,
    W0_EXPECTED_SHA256,
    assert_known_patient_id,
    load_stage3a_case,
    run_energy_matched_audit,
)
from fibroid.qc_energy_match import (
    DOSES,
    ROLE_NAMES,
    apply_scaled_perturbation,
    assert_matched_rms,
    match_bundle_at_dose,
    scale_factor,
    support_rms,
    verify_perturbation_bundle,
)
from fibroid.qc_features import capture_numpy_rng, capture_torch_rng
from fibroid.qc_selection import reject_non_train_ids
from fibroid.experiment import file_sha256


def _toy_unequal_bundle(h=32, w=32):
    original = np.zeros((h, w), dtype=np.float32)
    original[4:28, 4:28] = 0.3
    masks = {}
    edited = {}
    # Four equal-area supports with unequal energies.
    coords = [(8, 8), (8, 18), (18, 8), (18, 18)]
    amps = [1.0, 0.5, 0.25, 0.8]  # lesion strongest
    for role, (y0, x0), amp in zip(ROLE_NAMES, coords, amps):
        m = np.zeros((h, w), dtype=bool)
        m[y0 : y0 + 4, x0 : x0 + 4] = True
        masks[role] = m
        ed = original.copy()
        ed[m] = original[m] + np.float32(amp)
        edited[role] = ed
    return original, edited, masks


def test_support_rms_empty_and_nonfinite_refused():
    d = np.ones((4, 4))
    with pytest.raises(RuntimeError, match="empty"):
        support_rms(d, np.zeros((4, 4), dtype=bool))
    bad = d.copy()
    bad[0, 0] = np.nan
    m = np.zeros((4, 4), dtype=bool)
    m[0, 0] = True
    with pytest.raises(RuntimeError, match="non-finite"):
        support_rms(bad, m)


def test_verify_bundle_equal_area_exterior_and_energies():
    original, edited, masks = _toy_unequal_bundle()
    v = verify_perturbation_bundle(original, edited, masks)
    assert v["areas"]["lesion"] == 16
    assert all(v["areas"][r] == 16 for r in ROLE_NAMES)
    assert v["energies"]["lesion"] > v["energies"]["sham1"]
    assert v["e_star"] == pytest.approx(v["energies"]["sham1"])
    assert v["uninformative"] is False
    # Corrupt exterior
    bad = {k: edited[k].copy() for k in ROLE_NAMES}
    bad["lesion"][0, 0] = 9.0
    with pytest.raises(RuntimeError):
        verify_perturbation_bundle(original, bad, masks)


def test_dose_matching_no_amplification_and_rms_equality():
    original, edited, masks = _toy_unequal_bundle()
    v = verify_perturbation_bundle(original, edited, masks)
    for dose in DOSES:
        matched = match_bundle_at_dose(
            original, v["deltas"], masks, v["energies"], v["e_star"], dose
        )
        for role in ROLE_NAMES:
            assert matched["stats"][role]["scale"] <= 1.0 + 1e-15
        assert_matched_rms(matched["measured_rms"], target_rms=dose * v["e_star"])
        # Target ≈ dose * E_star within float32 rounding.
        for role in ROLE_NAMES:
            assert matched["measured_rms"][role] == pytest.approx(
                dose * v["e_star"], rel=1e-4, abs=1e-7
            )
        # Theoretical delta_prime and actual rounded_diff are both present and distinct keys.
        for role in ROLE_NAMES:
            assert matched["delta_primes"][role].shape == matched["rounded_diffs"][role].shape
            assert np.isfinite(matched["edited"][role]).all()
            assert matched["edited"][role].dtype == np.float32


def test_dose_zero_identity_helper():
    original, edited, masks = _toy_unequal_bundle()
    v = verify_perturbation_bundle(original, edited, masks)
    ed, dp, rd, st = apply_scaled_perturbation(
        original,
        v["deltas"]["lesion"],
        masks["lesion"],
        dose=0.0,
        e_star=v["e_star"],
        e_j=v["energies"]["lesion"],
    )
    assert st["identity"] is True
    assert np.array_equal(ed, original)
    assert np.all(dp == 0)
    assert np.all(rd == 0)


def test_scale_factor_rejects_nan_dose_bounds_and_e_star_gt_ej():
    with pytest.raises(RuntimeError, match="non-finite"):
        scale_factor(float("nan"), 1.0, 1.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        scale_factor(0.5, float("inf"), 1.0)
    with pytest.raises(RuntimeError, match="non-finite"):
        scale_factor(0.5, 1.0, float("nan"))
    with pytest.raises(RuntimeError, match="dose out of"):
        scale_factor(2.0, 1.0, 1.0)
    with pytest.raises(RuntimeError, match="dose out of"):
        scale_factor(-0.1, 1.0, 1.0)
    with pytest.raises(RuntimeError, match="E_star > E_j"):
        scale_factor(1.0, 2.0, 1.0)
    assert scale_factor(1.0, 0.5, 1.0) == pytest.approx(0.5)


def test_assert_matched_rms_pairwise_and_target():
    target = 1.0
    # Counterexample for mean-only checks: half-spread <= tol so each value is within
    # tol of the mean, but max-min = 1.5e-4 > rtol*target (1e-4).
    measured = {
        "lesion": 0.999925,
        "sham0": 0.999925,
        "sham1": 1.000075,
        "sham2": 1.000075,
    }
    mean = float(np.mean(list(measured.values())))
    half = abs(measured["lesion"] - mean)
    assert half <= 1e-4 + 1e-7  # would pass a mean-centered check
    assert (measured["sham1"] - measured["lesion"]) > 1e-4 + 1e-7
    with pytest.raises(RuntimeError, match="pairwise spread"):
        assert_matched_rms(measured, target_rms=target, rtol=1e-4, atol=1e-7)
    # All equal to target → ok
    ok = {r: target for r in ROLE_NAMES}
    assert assert_matched_rms(ok, target_rms=target) == pytest.approx(target)
    # Equal among selves but off target → fail
    off = {r: 1.001 for r in ROLE_NAMES}
    with pytest.raises(RuntimeError, match="dose\\*E_star"):
        assert_matched_rms(off, target_rms=target, rtol=1e-4, atol=1e-7)


def test_apply_rejects_shape_mismatch_and_nonfinite_output_path():
    original, edited, masks = _toy_unequal_bundle()
    v = verify_perturbation_bundle(original, edited, masks)
    with pytest.raises(ValueError, match="shape mismatch"):
        apply_scaled_perturbation(
            original,
            v["deltas"]["lesion"][:16, :16],
            masks["lesion"],
            dose=0.5,
            e_star=v["e_star"],
            e_j=v["energies"]["lesion"],
        )
    bad = original.copy()
    bad[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        apply_scaled_perturbation(
            bad,
            v["deltas"]["lesion"],
            masks["lesion"],
            dose=0.5,
            e_star=v["e_star"],
            e_j=v["energies"]["lesion"],
        )


def test_uninformative_e_star_marked():
    original = np.zeros((8, 8), dtype=np.float32)
    edited = {r: original.copy() for r in ROLE_NAMES}
    masks = {}
    for i, role in enumerate(ROLE_NAMES):
        m = np.zeros((8, 8), dtype=bool)
        m[1, 1 + i] = True
        masks[role] = m
        # tiny deltas → E_star ~ 0
        edited[role] = original.copy()
        edited[role][m] = np.float32(1e-12)
    v = verify_perturbation_bundle(original, edited, masks)
    assert v["uninformative"] is True


def test_fixed_patient_ids_are_exactly_twelve_stage3a():
    assert len(FIXED_PATIENT_IDS) == 12
    assert FIXED_PATIENT_IDS[0] == "UMD_221129_003"
    assert FIXED_PATIENT_IDS[-1] == "UMD_221129_021"


def test_no_val_test_reads_gate():
    with pytest.raises(RuntimeError, match="non-train"):
        reject_non_train_ids(["p_val"], ["p_train"], ["p_val"], ["p_test"])


def test_full_target_independent_of_edit_roi():
    labels = np.zeros((16, 16), dtype=np.uint8)
    labels[2:6, 2:6] = MYOMA
    labels[10:14, 10:14] = MYOMA
    edit = np.zeros_like(labels, dtype=bool)
    edit[2:6, 2:6] = True
    full = labels == MYOMA
    assert int(full.sum()) > int(edit.sum())
    y = full.astype(np.float32)
    assert y[10, 10] == 1.0
    assert edit[10, 10] == 0


def _numpy_rng_equal(a, b) -> bool:
    """Compare full NumPy RNG state tuple (algorithm, keys, pos, has_gauss, cached_gaussian)."""
    if len(a) != len(b):
        return False
    if a[0] != b[0]:
        return False
    if not np.array_equal(a[1], b[1]):
        return False
    return tuple(a[2:]) == tuple(b[2:])


def test_overwrite_refusal(tmp_path):
    root = tmp_path / "stage3_qc_energy_matched_v1"
    root.mkdir()
    (root / "x.txt").write_text("nope")
    with pytest.raises(RuntimeError, match="refuse overwrite"):
        refuse_existing_audit_root(root)


def test_unknown_patient_id_rejected_before_read():
    with pytest.raises(RuntimeError, match="unknown/non-fixed"):
        assert_known_patient_id("UMD_NOT_REAL_999")


def _write_stage3a_tree(tmp_path: Path, patient_ids: tuple[str, ...], *, corrupt_hash_for: str | None = None):
    """Forge a Stage3A audit tree with correct identity fields + hash manifest."""
    audit_root = tmp_path / "stage3a_audit"
    template = patient_ids[0]
    case_dir = audit_root / "cases" / template
    case_dir.mkdir(parents=True)
    h, w = 32, 32
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[4:28, 4:28] = UTERINE_WALL
    labels[8:12, 8:12] = MYOMA
    labels[20:24, 20:24] = MYOMA
    original = np.zeros((h, w), dtype=np.float32)
    original[labels == UTERINE_WALL] = 0.4
    original[labels == MYOMA] = 1.0
    edit_roi = np.zeros((h, w), dtype=bool)
    edit_roi[8:12, 8:12] = True
    shams = []
    for y0, x0 in ((8, 18), (18, 8), (18, 18)):
        s = np.zeros((h, w), dtype=bool)
        s[y0 : y0 + 4, x0 : x0 + 4] = True
        shams.append(s)
    np.savez_compressed(
        case_dir / "original.npz",
        image=original,
        labels=labels,
        edit_roi=edit_roi.astype(np.uint8),
        full_myoma=(labels == MYOMA).astype(np.uint8),
        sham0=shams[0].astype(np.uint8),
        sham1=shams[1].astype(np.uint8),
        sham2=shams[2].astype(np.uint8),
    )
    amps = {"lesion": 1.0, "sham0": 0.5, "sham1": 0.25, "sham2": 0.8}
    masks = {"lesion": edit_roi, "sham0": shams[0], "sham1": shams[1], "sham2": shams[2]}
    for method in ("ring_median", "harmonic"):
        for role, amp in amps.items():
            ed = original.copy()
            ed[masks[role]] = original[masks[role]] + np.float32(amp)
            fname = f"{method}_lesion.npz" if role == "lesion" else f"{method}_{role}.npz"
            np.savez_compressed(
                case_dir / fname,
                edited=ed,
                mask=masks[role].astype(np.uint8),
            )
    record = {
        "id": template,
        "methods": {
            m: {
                "lesion_edit_stats": {"rms_edit_energy": 1.0},
                "sham_edit_stats": [{"rms_edit_energy": 0.5}] * 3,
                "rsc_overlap_fraction_raw": 0.1,
            }
            for m in ("ring_median", "harmonic")
        },
    }
    (case_dir / "record.json").write_text(json.dumps(record))
    for pid in patient_ids[1:]:
        dst = audit_root / "cases" / pid
        dst.mkdir(parents=True)
        for src in case_dir.iterdir():
            (dst / src.name).write_bytes(src.read_bytes())

    selected = list(patient_ids)
    manifests = {
        "summary.json": {"selected_ids": selected, "status": "complete"},
        "config.json": {
            "folds_sha256": EXPECTED_FOLDS_SHA256,
            "split_hash": EXPECTED_SPLIT_HASH,
            "w0_sha256": W0_EXPECTED_SHA256,
        },
        "launch_identity.json": {
            "folds_sha256": EXPECTED_FOLDS_SHA256,
            "split_hash_expected": EXPECTED_SPLIT_HASH,
            "w0_sha256": W0_EXPECTED_SHA256,
        },
        "selection_manifest.json": {
            "selected_ids": selected,
            "split_hash": EXPECTED_SPLIT_HASH,
        },
    }
    for name, obj in manifests.items():
        (audit_root / name).write_text(json.dumps(obj))

    hashes = {}
    for path in audit_root.rglob("*"):
        if path.is_file():
            rel = str(path.relative_to(audit_root))
            hashes[rel] = file_sha256(path)
    if corrupt_hash_for is not None:
        hashes[corrupt_hash_for] = "0" * 64
    hashes_path = tmp_path / "source_output_hashes.json"
    hashes_path.write_text(json.dumps(hashes))

    w0 = tmp_path / "w0.pt"
    torch.manual_seed(0)
    model = UNet(1, variant="standard")
    torch.save({"model": model.state_dict(), "epoch": 0, "val_dice": 0.0}, w0)
    return audit_root, hashes_path, w0


def test_source_hash_mismatch_fails_preflight(tmp_path, monkeypatch):
    from fibroid import qc_energy_audit as audit

    monkeypatch.setattr(audit, "FIXED_PATIENT_IDS", FIXED_PATIENT_IDS[:1])
    audit_root, hashes_path, w0 = _write_stage3a_tree(
        tmp_path, FIXED_PATIENT_IDS[:1], corrupt_hash_for="config.json"
    )
    out = tmp_path / "out_mismatch"
    summary = run_energy_matched_audit(
        stage3a_audit=audit_root,
        hashes_path=hashes_path,
        out_dir=out,
        warm_start=w0,
        allow_any_w0=True,
        source_commit="0" * 40,
        dirty_hash="abcd" * 4,
    )
    assert summary["status"] == "failed"
    assert summary["failure_phase"] == "preflight_provenance"
    assert (out / "summary.json").is_file()


def test_roi_must_be_subset_of_full_myoma(tmp_path):
    audit_root, hashes_path, _w0 = _write_stage3a_tree(tmp_path, FIXED_PATIENT_IDS[:1])
    # Break ROI subset: mark a non-myoma pixel in edit_roi.
    orig_path = audit_root / "cases" / FIXED_PATIENT_IDS[0] / "original.npz"
    with np.load(orig_path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["edit_roi"] = arrays["edit_roi"].astype(bool)
    arrays["edit_roi"][0, 0] = True
    np.savez_compressed(orig_path, **{k: (v.astype(np.uint8) if k != "image" else v) for k, v in arrays.items()})
    # Refresh hash for original only — leave others; load should fail on subset check after hash update.
    hashes = json.loads(hashes_path.read_text())
    rel = f"cases/{FIXED_PATIENT_IDS[0]}/original.npz"
    hashes[rel] = file_sha256(orig_path)
    hashes_path.write_text(json.dumps(hashes))
    source_reads = {}
    with pytest.raises(RuntimeError, match="subset of full_myoma"):
        load_stage3a_case(audit_root, FIXED_PATIENT_IDS[0], hashes, source_reads)


def test_synthetic_runner_preserves_whole_run_rng_and_completes(tmp_path, monkeypatch):
    from fibroid import qc_energy_audit as audit

    ids = FIXED_PATIENT_IDS[:1]
    monkeypatch.setattr(audit, "FIXED_PATIENT_IDS", ids)
    audit_root, hashes_path, w0 = _write_stage3a_tree(tmp_path, ids)
    out = tmp_path / "out_ok"

    torch.manual_seed(123)
    np.random.seed(123)
    # Consume some RNG, then capture reference immediately before the whole run.
    _ = torch.randn(4)
    _ = np.random.rand(4)
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()

    summary = run_energy_matched_audit(
        stage3a_audit=audit_root,
        hashes_path=hashes_path,
        out_dir=out,
        warm_start=w0,
        allow_any_w0=True,
        source_commit="0" * 40,
        dirty_hash="abcd" * 4,
    )
    assert torch.equal(capture_torch_rng(), rng_t)
    assert _numpy_rng_equal(capture_numpy_rng(), rng_n)
    assert summary["status"] == "complete"
    assert summary["n_complete_patients"] == 1
    assert summary["forward_counts"]["edited_encodes"] == 1 * 2 * 3 * 4
    assert summary["forward_counts"]["clean_bottleneck_reuses"] == 1
    assert summary["forward_counts"]["accounting"]["total_encoder_ranking_budget"] == 1 * 2 + 1 * 2 * 3 * 4
    prec = json.loads((out / "cases" / ids[0] / "patient_summary.json").read_text())
    assert prec["target_definition"] == "all_myoma_pixels_on_slice"
    assert prec["full_myoma_area"] > prec["edit_roi_area"]
    assert "hashes_manifest_sha256" in summary
    assert summary["n_source_files_hashed"] >= 5
    # No val/test arrays: Stage3B only reads Stage3A audit files (gate covered separately).
    with pytest.raises(RuntimeError, match="non-train"):
        reject_non_train_ids(["p_val"], ["p_train"], ["p_val"], ["p_test"])

    # Duplicate invoke must refuse AND leave every pre-existing file byte-identical.
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert before
    with pytest.raises(RuntimeError, match="refuse overwrite"):
        run_energy_matched_audit(
            stage3a_audit=audit_root,
            hashes_path=hashes_path,
            out_dir=out,
            warm_start=w0,
            allow_any_w0=True,
        )
    after = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert set(after) == set(before)
    for path, blob in before.items():
        assert after[path] == blob, f"mutated on refused rerun: {path}"
    # Failure-summary path must not resurrect writes into a refused root either.
    from fibroid.qc_energy_audit import _write_failure_summary

    bounced = _write_failure_summary(
        out, phase="should_not_write", error="nope", owned_output_root=False
    )
    assert bounced["status"] == "failed"
    assert after == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_synthetic_twelve_case_outputs_and_nonzero_on_incomplete(tmp_path, monkeypatch):
    """All 12 fixed IDs present → complete; then corrupt one hash path → incomplete/nonzero."""
    from fibroid import qc_energy_audit as audit
    import fibroid.qc_energy_audit as audit_mod

    monkeypatch.setattr(audit, "FIXED_PATIENT_IDS", FIXED_PATIENT_IDS)
    audit_root, hashes_path, w0 = _write_stage3a_tree(tmp_path, FIXED_PATIENT_IDS)
    out = tmp_path / "out_12"
    summary = run_energy_matched_audit(
        stage3a_audit=audit_root,
        hashes_path=hashes_path,
        out_dir=out,
        warm_start=w0,
        allow_any_w0=True,
        source_commit="0" * 40,
        dirty_hash="abcd" * 4,
    )
    assert summary["status"] == "complete"
    assert summary["n_complete_patients"] == 12
    assert set(summary["patient_ids_complete"]) == set(FIXED_PATIENT_IDS)
    assert summary["forward_counts"]["accounting"]["total_encoder_ranking_budget"] == 312
    assert summary["forward_counts"]["accounting"]["edited_encodes_budget"] == 288
    assert "312" in summary["forward_counts"]["accounting"]["note"]
    for pid in FIXED_PATIENT_IDS:
        assert (out / "cases" / pid / "patient_summary.json").is_file()
        assert (out / "cases" / pid / "ring_median" / "record.json").is_file()

    # Incomplete path: missing patient artifact → failed patient → incomplete status.
    out2 = tmp_path / "out_incomplete"
    # Delete one case directory after hashing so load fails.
    import shutil

    shutil.rmtree(audit_root / "cases" / FIXED_PATIENT_IDS[-1])
    summary2 = run_energy_matched_audit(
        stage3a_audit=audit_root,
        hashes_path=hashes_path,
        out_dir=out2,
        warm_start=w0,
        allow_any_w0=True,
        source_commit="0" * 40,
        dirty_hash="abcd" * 4,
    )
    assert summary2["status"] == "incomplete"
    assert summary2["n_failures"] >= 1
    # CLI nonzero
    with pytest.raises(SystemExit) as ei:
        audit_mod.main(
            [
                "--stage3a-audit",
                str(audit_root),
                "--hashes",
                str(hashes_path),
                "--out-dir",
                str(tmp_path / "out_cli_fail"),
                "--warm-start",
                str(w0),
                "--allow-any-w0",
                "--source-commit",
                "0" * 40,
                "--dirty-hash",
                "abcd" * 4,
            ]
        )
    assert ei.value.code == 1

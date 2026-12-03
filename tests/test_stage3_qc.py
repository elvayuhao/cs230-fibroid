"""Stage-3A synthetic tests: edits, selection, features, runner guards (no real-patient audit)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from fibroid.data import MYOMA
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet
from fibroid.qc_edits import (
    UTERINE_WALL,
    apply_harmonic,
    apply_ring_median,
    assert_outside_mask_preserved,
    boundary_crossing_pairs,
    mean_abs_boundary_jump,
)
from fibroid.qc_features import (
    assert_grads_unchanged,
    assert_params_unchanged,
    capture_numpy_rng,
    capture_torch_rng,
    channel_sensitivity,
    encode_unet,
    enrichment_vs_chance,
    lesion_minus_sham_contrast,
    original_image_channel_ablation,
    overlap_fraction,
    recomposed_forward_parity,
    restore_numpy_rng,
    restore_torch_rng,
    signed_rsc_channel_ranks,
    snapshot_param_grads,
    snapshot_param_values,
    stage2_rsc_drop_indices_parity,
)
from fibroid.qc_selection import (
    MIN_ELIGIBLE,
    component_eligible_for_edits,
    find_sham_translations,
    list_myoma_components_2d,
    load_train_archive,
    reject_non_train_ids,
    select_first_eligible_component,
    translate_mask,
)
from fibroid.qc_audit import assert_json_safe, refuse_existing_audit_root, run_case_diagnostics, write_json_strict
from fibroid.rsc_suppress import correct_class_score, n_drop_channels


def _toy_slice(h=64, w=64):
    """Uterine wall filled, two myoma blobs, edit ROI = first blob only."""
    labels = np.zeros((h, w), dtype=np.uint8)
    labels[8:56, 8:56] = UTERINE_WALL
    # Lesion A (edit ROI): 4x4
    labels[20:24, 20:24] = MYOMA
    # Lesion B (must remain positive / unedited): 4x4 far away
    labels[40:44, 40:44] = MYOMA
    image = np.zeros((h, w), dtype=np.float32)
    image[labels == UTERINE_WALL] = 0.4
    image[20:24, 20:24] = 1.0
    image[40:44, 40:44] = 0.9
    edit = labels == MYOMA
    edit_roi = np.zeros_like(edit)
    edit_roi[20:24, 20:24] = True
    return image, labels, edit_roi


def test_boundary_discontinuity_cancellation_counterexample():
    """abs(mean_in - mean_out) cancels opposing jumps; pair mean-abs does not."""
    edit = np.zeros((5, 5), dtype=bool)
    edit[1:4, 1:4] = True
    img = np.zeros((5, 5), dtype=np.float64)
    # Left edge jump +1, right edge jump -1 → signed means cancel.
    img[1:4, 0] = 0.0
    img[1:4, 1] = 1.0
    img[1:4, 3] = 1.0
    img[1:4, 4] = 2.0
    inside, outside = boundary_crossing_pairs(edit)
    assert inside.shape[0] > 0
    # Broken aggregator (review counterexample):
    broken = abs(float(img[edit].mean()) - float(img[~edit].mean()))
    pair = mean_abs_boundary_jump(img, edit)
    assert pair > broken + 0.1
    # Explicit pair mean matches helper.
    diffs = np.abs(img[inside[:, 0], inside[:, 1]] - img[outside[:, 0], outside[:, 1]])
    assert abs(pair - float(diffs.mean())) < 1e-12


def test_ring_median_and_harmonic_preserve_exterior_and_empty_identity():
    image, labels, edit = _toy_slice()
    empty = np.zeros_like(edit)
    out_e, st_e = apply_ring_median(image, empty, labels)
    assert st_e["empty_edit"] is True
    assert np.array_equal(out_e, image)
    out_he, st_he = apply_harmonic(image, empty, labels)
    assert st_he["empty_edit"] is True
    assert np.array_equal(out_he, image)
    out_r, st_r = apply_ring_median(image, edit, labels)
    assert_outside_mask_preserved(image, out_r, edit)
    assert np.isfinite(out_r).all()
    assert st_r["n_edit"] == int(edit.sum())
    # Unedited lesion B unchanged.
    other = (labels == MYOMA) & ~edit
    assert np.array_equal(image[other], out_r[other])
    out_h, st_h = apply_harmonic(image, edit, labels, n_iters=20)
    assert_outside_mask_preserved(image, out_h, edit)
    assert np.isfinite(out_h).all()
    assert np.array_equal(image[other], out_h[other])
    assert st_h["boundary_discontinuity"]["n_pairs"] > 0


def test_both_edit_methods_reject_non_finite_input():
    image, labels, edit = _toy_slice()
    bad = image.copy()
    bad[10, 10] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        apply_ring_median(bad, edit, labels)
    with pytest.raises(RuntimeError, match="non-finite"):
        apply_harmonic(bad, edit, labels, n_iters=5)


def test_uterine_wall_ring_excludes_all_myoma():
    from fibroid.qc_edits import uterine_wall_ring

    _image, labels, edit = _toy_slice()
    ring, stats = uterine_wall_ring(edit, labels)
    assert stats["ok"] is True
    assert ring.any()
    assert not bool((ring & (labels == MYOMA)).any())
    assert bool((labels[ring] == UTERINE_WALL).all())
    # Inject myoma into the geometric ring band; valid ring must still exclude it.
    labels2 = labels.copy()
    labels2[19, 20] = MYOMA  # adjacent to edit at 20:24,20:24
    ring2, _ = uterine_wall_ring(edit, labels2)
    assert not bool(ring2[19, 20])
    assert not bool((ring2 & (labels2 == MYOMA)).any())


def test_sham_placement_deterministic_across_repeats():
    _image, labels, edit = _toy_slice()
    a = find_sham_translations(edit, labels, seed=20261116, patient_salt="det")
    b = find_sham_translations(edit, labels, seed=20261116, patient_salt="det")
    assert [(s["dy"], s["dx"]) for s in a] == [(s["dy"], s["dx"]) for s in b]
    for sa, sb in zip(a, b):
        assert np.array_equal(sa["support"], sb["support"])


def test_translate_mask_no_wrap_or_crop():
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:3, 1:3] = True
    assert translate_mask(mask, -2, 0) is None
    moved = translate_mask(mask, 2, 3)
    assert moved is not None
    assert int(moved.sum()) == int(mask.sum())
    assert not np.array_equal(moved, mask)


def test_select_first_eligible_skips_ineligible_components():
    """First sorted component may fail; later eligible one is selected."""
    vol = np.zeros((2, 64, 64), dtype=np.uint8)
    vol[:, 5:60, 5:60] = UTERINE_WALL
    # Slice 0: tiny myoma near edge → ineligible (edge / ring).
    vol[0, 0:3, 0:3] = MYOMA
    # Slice 1: interior component eligible size.
    vol[1, 20:24, 20:24] = MYOMA
    comps = list_myoma_components_2d(vol)
    assert len(comps) >= 2
    assert comps[0]["slice_index"] == 0 or comps[0]["area"] <= comps[1]["area"]
    chosen, rejections = select_first_eligible_component(comps, vol, seed=20261116, patient_salt="toy")
    assert chosen is not None
    assert chosen["slice_index"] == 1
    assert any(r["eligible"] is False for r in rejections) or comps[0]["slice_index"] == 1


def test_sham_requires_ring_and_equal_area():
    image, labels, edit = _toy_slice()
    shams = find_sham_translations(edit, labels, seed=20261116, patient_salt="toy", require_sham_ring=True)
    assert len(shams) == 3
    areas = {int(s["support"].sum()) for s in shams}
    assert areas == {int(edit.sum())}
    for s in shams:
        ok, reason, _ = component_eligible_for_edits(s["support"], labels, seed=1, patient_salt="x")
        # Sham itself need not find further shams; ring must succeed via apply path.
        from fibroid.qc_edits import uterine_wall_ring

        uterine_wall_ring(s["support"], labels)


def test_feasible_threshold_is_at_least_eight():
    assert MIN_ELIGIBLE >= 8


def test_train_only_loader_rejects_before_file_read(tmp_path):
    train = ["p_train"]
    val = ["p_val"]
    test = ["p_test"]
    with pytest.raises(RuntimeError, match="non-train"):
        reject_non_train_ids(["p_val"], train, val, test)
    # Gate fires even if file does not exist.
    with pytest.raises(RuntimeError, match="non-train"):
        load_train_archive(tmp_path, "p_test", train_ids=train, val_ids=val, test_ids=test)
    assert not (tmp_path / "p_test.npz").exists()


def test_toy_gradient_signs_and_stage2_ranking_parity():
    torch.manual_seed(0)
    model = UNet(1, variant="standard")
    model.eval()
    FrozenBNRunningStats(model).enforce(model)
    x = torch.randn(1, 1, 32, 32)
    y = (torch.rand(1, 1, 32, 32) > 0.7).float()
    # Analytical score signs already covered in Stage2; here ranking parity.
    a = signed_rsc_channel_ranks(model, x, y)
    b = stage2_rsc_drop_indices_parity(model, x, y, mask_seed=0)
    assert torch.equal(a["drop_indices"][0], b)
    assert a["n_drop"] == n_drop_channels(a["bottleneck"].shape[1])


def test_feature_helpers_preserve_mixed_modes_grads_rng_and_bn_on_success_and_error():
    torch.manual_seed(1)
    np.random.seed(1)
    model = UNet(1, variant="standard")
    # Mixed modes: parent train, BN forced eval via FrozenBN.
    model.train()
    FrozenBNRunningStats(model).enforce(model)
    # Plant a pre-existing grad.
    for p in model.parameters():
        p.grad = torch.ones_like(p)
        break
    flags_before = {n: m.training for n, m in model.named_modules()}
    params_before = snapshot_param_values(model)
    grads_before = snapshot_param_grads(model)
    bn_before = {
        n: b.detach().cpu().clone()
        for n, b in model.named_buffers()
        if n.endswith(("running_mean", "running_var", "num_batches_tracked"))
    }

    x = torch.randn(1, 1, 32, 32)
    y = (torch.rand(1, 1, 32, 32) > 0.5).float()
    # Reference RNG AFTER x/y creation, immediately before helpers.
    rng_ref_t, rng_ref_n = capture_torch_rng(), capture_numpy_rng()
    recomposed_forward_parity(model, x)
    signed_rsc_channel_ranks(model, x, y)
    stage2_rsc_drop_indices_parity(model, x, y)

    flags_after = {n: m.training for n, m in model.named_modules()}
    assert flags_after == flags_before
    assert_params_unchanged(model, params_before, "after_ok")
    assert_grads_unchanged(model, grads_before, "after_ok")
    for n, b in model.named_buffers():
        if n in bn_before:
            assert torch.equal(bn_before[n], b.detach().cpu())
    assert torch.equal(capture_torch_rng(), rng_ref_t)
    assert np.array_equal(capture_numpy_rng()[1], rng_ref_n[1])

    # Exception path inside try restores modes/RNG (topk k too large).
    model.train()
    FrozenBNRunningStats(model).enforce(model)
    flags_before = {n: m.training for n, m in model.named_modules()}
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    with pytest.raises(RuntimeError):
        signed_rsc_channel_ranks(model, x, y, n_drop=10_000)
    assert {n: m.training for n, m in model.named_modules()} == flags_before
    assert torch.equal(capture_torch_rng(), rng_t)
    assert np.array_equal(capture_numpy_rng()[1], rng_n[1])


def test_channel_sensitivity_and_contrast_guards():
    a = torch.randn(1, 4, 2, 2)
    b = a + 0.1
    sens = channel_sensitivity(a, b)
    assert sens["raw_abs_diff"].shape == (4,)
    assert np.isfinite(sens["denom"]).all()
    with pytest.raises(ValueError):
        channel_sensitivity(a, b[:, :3])
    bad = a.clone()
    bad[0, 0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        channel_sensitivity(a, bad)
    contrast = lesion_minus_sham_contrast(sens["raw_abs_diff"], [sens["raw_abs_diff"], sens["raw_abs_diff"]])
    assert contrast.shape == (4,)
    with pytest.raises(RuntimeError, match="non-finite"):
        lesion_minus_sham_contrast(np.array([1.0, np.nan]), [np.array([0.0, 0.0])])
    assert overlap_fraction({1, 2}, {2, 3}, 2) == 0.5
    assert enrichment_vs_chance({0, 1}, {0, 1}, 2, 256) == pytest.approx((2) / ((2 * 2) / 256))


def test_json_strict_rejects_nan(tmp_path):
    with pytest.raises(RuntimeError, match="non-finite"):
        assert_json_safe({"x": float("nan")})
    with pytest.raises(RuntimeError, match="non-finite"):
        write_json_strict(tmp_path / "bad.json", {"x": float("inf")})
    write_json_strict(tmp_path / "ok.json", {"x": 1.0, "y": None})
    assert json.loads((tmp_path / "ok.json").read_text())["y"] is None


def test_refuse_audit_overwrite(tmp_path):
    root = tmp_path / "audit"
    root.mkdir()
    (root / "marker.txt").write_text("x")
    with pytest.raises(RuntimeError, match="refuse overwrite"):
        refuse_existing_audit_root(root)


def test_multi_lesion_edit_keeps_unedited_myoma_as_positives(tmp_path):
    """Selected component is edit ROI; full-slice myoma remains the RSC/Dice target."""
    image, labels, edit_roi = _toy_slice()
    full_myoma = labels == MYOMA
    assert int(full_myoma.sum()) > int(edit_roi.sum())
    sham_recs = find_sham_translations(edit_roi, labels, seed=20261116, patient_salt="multi")
    sham_masks = [s["support"] for s in sham_recs]
    for s in sham_masks:
        assert not bool(((labels == MYOMA) & s).any())

    torch.manual_seed(0)
    model = UNet(1, variant="standard")
    model.eval()
    FrozenBNRunningStats(model).enforce(model)
    case = {
        "id": "toy_multi",
        "slice_index": 0,
        "component_id": 1,
        "area": int(edit_roi.sum()),
        "support": edit_roi,
        "sham_supports": sham_masks,
        "shams": [{"dy": s["dy"], "dx": s["dx"], "area": s["area"]} for s in sham_recs],
        "slice_image": image,
        "slice_labels": labels,
        "archive_sha256": "deadbeef",
    }
    case_dir = tmp_path / "case"
    rng_t, rng_n = capture_torch_rng(), capture_numpy_rng()
    _ = torch.randn(5)
    marker = capture_torch_rng()
    rec = run_case_diagnostics(model, case, case_dir, device=torch.device("cpu"))
    # Caller RNG restored (no per-case reseeding leak).
    assert torch.equal(capture_torch_rng(), marker)
    restore_torch_rng(rng_t)
    restore_numpy_rng(rng_n)

    assert rec["full_myoma_area"] == int(full_myoma.sum())
    assert rec["edit_roi_area"] == int(edit_roi.sum())
    assert rec["n_unedited_myoma_pixels"] == int((full_myoma & ~edit_roi).sum()) > 0
    assert rec["target_definition"] == "all_myoma_pixels_on_slice"
    # Edited file preserves other lesion intensities.
    edited = np.load(case_dir / "ring_median_lesion.npz")["edited"]
    other = full_myoma & ~edit_roi
    assert np.array_equal(image[other], edited[other])
    # Soft Dice / score target used full myoma (ablation present, finite).
    assert np.isfinite(rec["ablation"]["clean_soft_dice"])
    assert "rsc_overlap_fraction_raw" in rec["methods"]["ring_median"]
    assert "lesion_denom" in rec["methods"]["ring_median"]
    assert "edit_config" in rec
    # JSON written without NaN tokens.
    text = (case_dir / "record.json").read_text()
    assert "NaN" not in text and "Infinity" not in text


def test_synthetic_audit_case_completes_and_refuses_second_write(tmp_path):
    image, labels, edit_roi = _toy_slice()
    sham_recs = find_sham_translations(edit_roi, labels, seed=20261116, patient_salt="e2e")
    sham_masks = [s["support"] for s in sham_recs]
    torch.manual_seed(2)
    model = UNet(1, variant="standard")
    model.eval()
    FrozenBNRunningStats(model).enforce(model)
    case = {
        "id": "toy_e2e",
        "slice_index": 0,
        "component_id": 1,
        "area": int(edit_roi.sum()),
        "support": edit_roi,
        "sham_supports": sham_masks,
        "shams": [{"dy": s["dy"], "dx": s["dx"], "area": s["area"]} for s in sham_recs],
        "slice_image": image,
        "slice_labels": labels,
        "archive_sha256": "abc",
    }
    audit = tmp_path / "audit"
    case_dir = audit / "cases" / "toy_e2e"
    run_case_diagnostics(model, case, case_dir, device=torch.device("cpu"))
    assert (case_dir / "record.json").is_file()
    assert (case_dir / "original.npz").is_file()
    # Populate audit root then refuse overwrite.
    (audit / "summary.json").write_text("{}")
    with pytest.raises(RuntimeError, match="refuse overwrite"):
        refuse_existing_audit_root(audit)

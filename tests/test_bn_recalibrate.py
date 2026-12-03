"""Unit tests for training-only BatchNorm recalibration diagnostic."""

from __future__ import annotations

import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fibroid.bn_recalibrate import (
    assert_baseline_dice_parity,
    assert_finite_number,
    assert_split_disjoint,
    iter_batchnorm_modules,
    make_calibration_loader,
    recalibrate_batchnorm,
    reject_calibration_id_leak,
    snapshot_bn_running_buffers,
    snapshot_non_bn_buffers,
    snapshot_parameters,
)
from fibroid.metrics import dice_score
from fibroid.model import UNet
from fibroid import modal_bn_recalibrate as bn_modal


class FakeVolume:
    def commit(self):
        pass


def _tiny_loader(n_items=20, batch_size=8, channels=1, size=32):
    images = torch.randn(n_items, channels, size, size)
    targets = (torch.rand(n_items, 1, size, size) > 0.7).float()
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=False)


def test_finite_prediction_and_metrics_after_recalibration():
    model = UNet(1, variant="standard")
    model.eval()
    loader = _tiny_loader()
    recalibrate_batchnorm(model, loader, torch.device("cpu"))
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(prob).all()
    truth = (torch.rand(2, 1, 32, 32) > 0.5).numpy()
    pred = (prob.numpy() >= 0.5)
    score = dice_score(pred[0, 0], truth[0, 0])
    assert 0.0 <= score <= 1.0


def test_parameters_and_non_bn_buffers_immutable():
    model = UNet(1, variant="standard")
    params_before = snapshot_parameters(model)
    non_bn_before = snapshot_non_bn_buffers(model)
    recalibrate_batchnorm(model, _tiny_loader(), torch.device("cpu"))
    for key, tensor in snapshot_parameters(model).items():
        assert torch.equal(params_before[key], tensor), key
    for key, tensor in snapshot_non_bn_buffers(model).items():
        assert torch.equal(non_bn_before[key], tensor), key


def test_bn_running_buffers_only_update():
    model = UNet(1, variant="standard")
    bn_before = snapshot_bn_running_buffers(model)
    # Force non-zero initial stats so reset+pass is observable.
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith("running_mean"):
                buf.fill_(1.0)
            elif name.endswith("running_var"):
                buf.fill_(2.0)
    bn_before = snapshot_bn_running_buffers(model)
    audit = recalibrate_batchnorm(model, _tiny_loader(), torch.device("cpu"))
    bn_after = snapshot_bn_running_buffers(model)
    assert audit["bn_running_buffers_changed"] is True
    assert any(not torch.equal(bn_before[k], bn_after[k]) for k in bn_before)


def test_eval_mode_restored_after_recalibration():
    model = UNet(1, variant="standard")
    model.train()
    recalibrate_batchnorm(model, _tiny_loader(), torch.device("cpu"))
    assert model.training is False
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            assert module.training is False


def test_bn_momenta_and_eval_restored_on_forward_error():
    model = UNet(1, variant="standard")
    original = {id(m): m.momentum for m in iter_batchnorm_modules(model)}

    class BoomLoader:
        batch_size = 8

        def __iter__(self):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        recalibrate_batchnorm(model, BoomLoader(), torch.device("cpu"))
    assert model.training is False
    for module in iter_batchnorm_modules(model):
        assert module.training is False
        assert module.momentum == original[id(module)]


def test_nan_baseline_dice_rejected():
    with pytest.raises(RuntimeError, match="non-finite"):
        assert_baseline_dice_parity(float("nan"), 0.5170988943, "W0")
    with pytest.raises(RuntimeError, match="non-finite"):
        assert_finite_number(float("inf"), "metric")
    # Finite mismatch still fails parity.
    with pytest.raises(RuntimeError, match="parity failed"):
        assert_baseline_dice_parity(0.0, 0.5170988943, "W0")
    assert_baseline_dice_parity(0.5170988943, 0.5170988943, "W0")


def test_calibration_rejects_validation_and_test_ids():
    train = ["p1", "p2", "p3"]
    val = ["p4"]
    test = ["p5"]
    assert_split_disjoint(train, val, test)
    reject_calibration_id_leak(train, val, test)
    with pytest.raises(RuntimeError, match="validation/test"):
        reject_calibration_id_leak(["p1", "p4"], val, test)
    with pytest.raises(RuntimeError, match="validation/test"):
        reject_calibration_id_leak(["p1", "p5"], val, test)
    with pytest.raises(RuntimeError, match="overlap"):
        assert_split_disjoint(["p1", "p4"], val, test)


def test_source_checkpoint_file_unchanged(tmp_path):
    model = UNet(1, variant="standard")
    path = tmp_path / "source.pt"
    payload = {"model": model.state_dict(), "epoch": 1, "val_dice": 0.5}
    torch.save(payload, path)
    before = path.read_bytes()
    loaded = UNet(1, variant="standard")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    loaded.load_state_dict(ckpt["model"])
    recalibrate_batchnorm(loaded, _tiny_loader(), torch.device("cpu"))
    # Diagnostic mutates the in-memory copy only.
    assert path.read_bytes() == before
    torch.save({"model": loaded.state_dict(), "recalibrated_label": "train_only"}, tmp_path / "out.pt")
    assert path.read_bytes() == before


def test_deterministic_calibration_iterator():
    class FakeCase(dict):
        pass

    cases = []
    for i in range(3):
        cases.append(
            {
                "id": f"c{i}",
                "image": torch.randn(4, 16, 16),
                "myoma": torch.zeros(4, 16, 16, dtype=torch.bool),
                "voxel_ml": 1.0,
            }
        )
    loader_a = make_calibration_loader(cases, n_slices=1, batch_size=5)
    loader_b = make_calibration_loader(cases, n_slices=1, batch_size=5)
    batches_a = [tuple(t.shape) for t, _ in loader_a]
    batches_b = [tuple(t.shape) for t, _ in loader_b]
    assert batches_a == batches_b
    # 3 patients * 4 slices = 12; batch 5 => sizes 5,5,2 (smaller last batch).
    assert [b[0] for b in batches_a] == [5, 5, 2]

    model = UNet(1, variant="standard")
    model2 = UNet(1, variant="standard")
    model2.load_state_dict(copy.deepcopy(model.state_dict()))
    a1 = recalibrate_batchnorm(model, make_calibration_loader(cases, 1, 5), torch.device("cpu"))
    a2 = recalibrate_batchnorm(model2, make_calibration_loader(cases, 1, 5), torch.device("cpu"))
    assert a1["n_batches"] == a2["n_batches"] == 3
    assert a1["last_batch_size"] == a2["last_batch_size"] == 2
    assert a1["smaller_last_batch"] is True
    for (n1, t1), (n2, t2) in zip(model.named_buffers(), model2.named_buffers()):
        assert n1 == n2
        assert torch.allclose(t1, t2)


def _write_prior_ledger(path, *, spent=7.166666666666667, reservations=None, entries=None):
    payload = {
        "entries": entries
        if entries is not None
        else [{"job": "campaign", "estimated_usd": spent, "status": "ok"}],
        "reservations": reservations if reservations is not None else [],
        "estimated_spent_usd": spent,
        "reserved_usd": 0.0,
        "remaining_operating_usd": 40.0 - spent,
    }
    path.write_text(__import__("json").dumps(payload))
    return payload


def test_budget_and_identity_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(bn_modal, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(bn_modal, "out_vol", FakeVolume())
    _write_prior_ledger(tmp_path / "BUDGET_LEDGER_runtime.json")

    with pytest.raises(ValueError, match="40-hex"):
        bn_modal.require_identity("unknown", "deadbeefcafebabe")
    with pytest.raises(ValueError, match="16-hex"):
        bn_modal.require_identity("5fa7f8f888c9cc51bee53bf05db074dfe2749a4e", "unknown")
    with pytest.raises(ValueError, match="40-hex"):
        bn_modal.require_identity("5fa7f8f888c9cc51bee53bf05db074dfe2749a4", "deadbeefcafebabe")
    with pytest.raises(ValueError, match="16-hex"):
        bn_modal.require_identity("5fa7f8f888c9cc51bee53bf05db074dfe2749a4e", "deadbeefcafebab")
    bn_modal.require_identity("5fa7f8f888c9cc51bee53bf05db074dfe2749a4e", "deadbeefcafebabe")

    assert bn_modal.TIMEOUT_S == 1800
    assert bn_modal.STARTUP_S == 300
    assert bn_modal.RESERVE_S == 2100
    reserve = bn_modal._reserve(bn_modal.JOB_NAME, bn_modal.RESERVE_S)
    assert 1.16 < reserve["reserved_usd"] < 1.18
    ledger = bn_modal._load_ledger()
    assert ledger["reserved_usd"] == reserve["reserved_usd"]
    # Prior campaign charge preserved under the same $40 operating cap.
    assert abs(ledger["remaining_operating_usd"] - (40.0 - 7.166666666666667 - reserve["reserved_usd"])) < 1e-9
    # Crash path retains full reservation.
    bn_modal._settle(bn_modal.JOB_NAME, 3.0, "failed")
    ledger = bn_modal._load_ledger()
    assert ledger["reserved_usd"] == 0
    assert abs(ledger["estimated_spent_usd"] - (7.166666666666667 + reserve["reserved_usd"])) < 1e-9
    with pytest.raises(RuntimeError, match="budget gate"):
        bn_modal._reserve("too_expensive", 3600 * 50)


def test_continuation_refuses_missing_ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(bn_modal, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(bn_modal, "out_vol", FakeVolume())
    with pytest.raises(RuntimeError, match="missing existing runtime budget ledger"):
        bn_modal._load_ledger()
    with pytest.raises(RuntimeError, match="missing existing runtime budget ledger"):
        bn_modal.require_continuation_preflight(tmp_path / "bn_recalibration_v1")
    # Saving must also refuse to create a fresh ledger file.
    with pytest.raises(RuntimeError, match="refusing to create a new ledger"):
        bn_modal._save_ledger(
            {
                "entries": [],
                "reservations": [],
                "estimated_spent_usd": 0.0,
                "reserved_usd": 0.0,
            }
        )
    assert not (tmp_path / "BUDGET_LEDGER_runtime.json").exists()


def test_continuation_refuses_open_reservation(monkeypatch, tmp_path):
    monkeypatch.setattr(bn_modal, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(bn_modal, "out_vol", FakeVolume())
    _write_prior_ledger(
        tmp_path / "BUDGET_LEDGER_runtime.json",
        reservations=[
            {
                "job": "campaign",
                "reserved_usd": 1.0,
                "open": True,
            }
        ],
    )
    with pytest.raises(RuntimeError, match="open reservation"):
        bn_modal.require_continuation_preflight(tmp_path / "bn_recalibration_v1")


def test_continuation_refuses_duplicate_bn_job(monkeypatch, tmp_path):
    monkeypatch.setattr(bn_modal, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(bn_modal, "out_vol", FakeVolume())
    out_root = tmp_path / "bn_recalibration_v1"

    _write_prior_ledger(
        tmp_path / "BUDGET_LEDGER_runtime.json",
        reservations=[
            {
                "job": bn_modal.JOB_NAME,
                "reserved_usd": 1.166667,
                "open": False,
                "status": "ok",
            }
        ],
    )
    with pytest.raises(RuntimeError, match="already reserved"):
        bn_modal.require_continuation_preflight(out_root)

    _write_prior_ledger(
        tmp_path / "BUDGET_LEDGER_runtime.json",
        entries=[
            {"job": "campaign", "estimated_usd": 7.166666666666667, "status": "ok"},
            {"job": bn_modal.JOB_NAME, "estimated_usd": 1.166667, "status": "ok"},
        ],
        spent=8.333333666666667,
    )
    with pytest.raises(RuntimeError, match="already completed/settled"):
        bn_modal.require_continuation_preflight(out_root)


def test_continuation_checks_output_root_before_reserve(monkeypatch, tmp_path):
    monkeypatch.setattr(bn_modal, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(bn_modal, "OUT_ROOT", tmp_path / "bn_recalibration_v1")
    monkeypatch.setattr(bn_modal, "out_vol", FakeVolume())
    _write_prior_ledger(tmp_path / "BUDGET_LEDGER_runtime.json")

    out_root = tmp_path / "bn_recalibration_v1"
    # Empty existing directory still blocks before any reservation.
    out_root.mkdir()
    with pytest.raises(RuntimeError, match="output root already exists before reserve"):
        bn_modal.require_continuation_preflight(out_root)
    ledger = bn_modal._load_ledger()
    assert ledger["reservations"] == []
    assert abs(ledger["estimated_spent_usd"] - 7.166666666666667) < 1e-9

    # Happy path: preflight passes, then reserve keeps prior totals under $40 cap.
    out_root.rmdir()
    data = bn_modal.require_continuation_preflight(out_root)
    assert abs(data["estimated_spent_usd"] - 7.166666666666667) < 1e-9
    reserve = bn_modal._reserve(bn_modal.JOB_NAME, bn_modal.RESERVE_S)
    ledger = bn_modal._load_ledger()
    assert abs(ledger["estimated_spent_usd"] - 7.166666666666667) < 1e-9
    assert abs(ledger["remaining_operating_usd"] - (32.833333333333336 - reserve["reserved_usd"])) < 1e-9

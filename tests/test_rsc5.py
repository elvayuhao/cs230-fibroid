"""Stage-2 RSC5 frozen-BN pilot tests (synthetic; no paid GPU)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.losses import DiceBCELoss
from fibroid.model import UNet
from fibroid.rsc_suppress import (
    CHANNEL_DROP_RATIO,
    RSC_ARMS,
    ChannelRSCSuppressor,
    arm_to_suppressor_mode,
    correct_class_score,
    n_drop_channels,
    n_gated_examples,
    select_gated_indices,
)
from fibroid.train import capture_rng, restore_rng
from fibroid import modal_rsc5 as rsc_modal


class FakeVolume:
    def commit(self):
        pass


def test_control_arm_maps_to_none_mode():
    assert arm_to_suppressor_mode("control") == "none"
    assert arm_to_suppressor_mode("random5") == "random5"
    assert arm_to_suppressor_mode("rsc5") == "rsc5"
    assert RSC_ARMS == ("control", "random5", "rsc5")
    suppressor = ChannelRSCSuppressor.from_arm("control", mask_seed=0)
    assert suppressor.mode == "none"


def test_analytical_signed_score_gradients_all_bg_all_fg():
    # All foreground: S = mean(z)
    logits = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], requires_grad=True)
    targets = torch.ones_like(logits)
    s = correct_class_score(logits, targets)
    assert torch.allclose(s, torch.tensor([2.5]))
    (g,) = torch.autograd.grad(s.sum(), logits)
    assert torch.allclose(g, torch.ones_like(logits) / 4)

    # All background: S = mean(-z)
    logits2 = torch.tensor([[[[1.0, -1.0], [0.5, -0.5]]]], requires_grad=True)
    targets2 = torch.zeros_like(logits2)
    s2 = correct_class_score(logits2, targets2)
    expected = (-logits2.detach()).mean().reshape(1)
    assert torch.allclose(s2, expected)
    (g2,) = torch.autograd.grad(s2.sum(), logits2)
    assert torch.allclose(g2, -torch.ones_like(logits2) / 4)


def test_per_example_drop_count_and_shared_gate():
    channels = 256
    assert n_drop_channels(channels) == 13
    assert n_gated_examples(16) == 8
    g1 = select_gated_indices(16, base_seed=0, epoch=1, batch_idx=0)
    g2 = select_gated_indices(16, base_seed=0, epoch=1, batch_idx=0)
    assert torch.equal(g1, g2)
    assert g1.numel() == 8
    r = ChannelRSCSuppressor("random5", mask_seed=0)
    s = ChannelRSCSuppressor("rsc5", mask_seed=0)
    r.set_epoch(2)
    s.set_epoch(2)
    model = UNet(1, variant="standard")
    model.train()
    FrozenBNRunningStats(model).enforce(model)
    x = torch.randn(8, 1, 32, 32)
    y = (torch.rand(8, 1, 32, 32) > 0.7).float()
    # Encode to bottleneck manually via forward suppress hooks
    r.set_target(y)
    s.set_target(y)
    _ = model(x, suppress_fn=r)
    _ = model(x, suppress_fn=s)
    assert r.last_stats["gated_indices"] == s.last_stats["gated_indices"]
    assert r.last_stats["dropped"] == s.last_stats["dropped"] == 13
    assert r.last_gate_hash == s.last_gate_hash


def test_zero_ratio_identity_and_eval_noop():
    model = UNet(1, variant="standard")
    FrozenBNRunningStats(model).enforce(model)
    model.train()
    FrozenBNRunningStats(model).enforce(model)
    x = torch.randn(4, 1, 32, 32)
    suppressor = ChannelRSCSuppressor("random5", mask_seed=0, channel_ratio=0.0)
    suppressor.set_epoch(1)
    with torch.no_grad():
        a = model(x)
        b = model(x, suppress_fn=suppressor)
    assert suppressor.last_stats["dropped"] == 0
    assert torch.allclose(a, b)
    # UNet ignores suppress_fn under eval; direct apply also no-ops.
    model.eval()
    suppressor2 = ChannelRSCSuppressor("rsc5", mask_seed=0)
    with torch.no_grad():
        c = model(x)
        d = model(x, suppress_fn=suppressor2)
    assert torch.allclose(c, d)
    feat = torch.randn(2, 256, 4, 4)
    skips = [torch.randn(2, 128, 8, 8), torch.randn(2, 64, 16, 16), torch.randn(2, 32, 32, 32)]
    out = suppressor2.apply(model, feat, skips)
    assert torch.equal(out, feat)
    assert suppressor2.last_stats.get("skipped") == "eval"


def test_frozen_bn_before_backward_and_after_step():
    model = UNet(1, variant="standard")
    frozen = FrozenBNRunningStats(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = DiceBCELoss()
    model.train()
    frozen.enforce(model)
    images = torch.randn(4, 1, 32, 32)
    targets = (torch.rand(4, 1, 32, 32) > 0.7).float()
    for arm in RSC_ARMS:
        suppressor = ChannelRSCSuppressor.from_arm(arm, mask_seed=0)
        suppressor.set_epoch(1)
        suppressor.set_target(targets)
        opt.zero_grad(set_to_none=True)
        frozen.enforce(model)
        frozen.assert_unchanged(model, label="pre_forward")
        logits = model(images, suppress_fn=suppressor if arm != "control" else None)
        frozen.assert_unchanged(model, label="pre_backward")
        loss = criterion(logits, targets)
        loss.backward()
        opt.step()
        frozen.enforce(model)
        frozen.assert_unchanged(model, label="post_step")
        # Affine still trainable
        affine = [p for n, p in model.named_parameters() if "weight" in n or "bias" in n]
        assert any(p.requires_grad for p in affine)


def test_enforce_does_not_copy_repair_buffers():
    model = UNet(1, variant="standard")
    frozen = FrozenBNRunningStats(model)
    # Mutate a buffer intentionally
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith("running_mean"):
                buf.add_(1.0)
                break
    frozen.enforce(model)  # eval only — must NOT repair
    with pytest.raises(RuntimeError, match="BN running buffer changed"):
        frozen.assert_unchanged(model, label="drift")


def test_resume_rejects_mismatched_bn_buffers():
    model = UNet(1, variant="standard")
    frozen = FrozenBNRunningStats(model)
    with torch.no_grad():
        for name, buf in model.named_buffers():
            if name.endswith("running_var"):
                buf.mul_(2.0)
                break
    with pytest.raises(RuntimeError, match="resume"):
        frozen.reject_mismatch_on_resume(model)


def test_scorer_preserves_existing_param_grads_and_restores_flags():
    model = UNet(1, variant="standard")
    model.train()
    FrozenBNRunningStats(model).enforce(model)
    # Seed a fake existing grad on one parameter
    for p in model.parameters():
        p.grad = torch.ones_like(p)
        break
    flags_before = {n: m.training for n, m in model.named_modules()}
    suppressor = ChannelRSCSuppressor("rsc5", mask_seed=0)
    suppressor.set_epoch(1)
    images = torch.randn(4, 1, 32, 32)
    targets = (torch.rand(4, 1, 32, 32) > 0.5).float()
    suppressor.set_target(targets)
    _ = model(images, suppress_fn=suppressor)
    flags_after = {n: m.training for n, m in model.named_modules()}
    assert flags_before == flags_after
    # Existing grad still ones on that first parameter
    first = next(model.parameters())
    assert first.grad is not None and torch.equal(first.grad, torch.ones_like(first))


def test_mask_stream_resume_validates_definition_ratio_gate():
    s = ChannelRSCSuppressor("random5", mask_seed=7, channel_ratio=0.05, batch_gate_fraction=0.5)
    s.set_epoch(3)
    s.batch_idx = 4
    state = s.state_dict()
    s2 = ChannelRSCSuppressor("random5", mask_seed=7)
    s2.load_state_dict(state)
    assert s2.epoch == 3 and s2.batch_idx == 4
    bad = dict(state)
    bad["channel_ratio"] = 0.25
    with pytest.raises(RuntimeError, match="channel_ratio"):
        s2.load_state_dict(bad)
    bad2 = dict(state)
    bad2["definition"] = dict(state["definition"])
    bad2["definition"]["batch_gate"] = "wrong"
    with pytest.raises(RuntimeError, match="definition mismatch"):
        s2.load_state_dict(bad2)


def test_stream_digest_parity_across_arms_shared_gate():
    """Ordered augmented-batch digests match when RNG streams match; gates shared."""
    from fibroid.data import augment
    from fibroid.train_rsc5 import digest_tensor_batch

    torch.manual_seed(0)
    np.random.seed(0)
    images0 = torch.randn(8, 1, 32, 32)
    targets0 = (torch.rand(8, 1, 32, 32) > 0.7).float()

    digests = {}
    gates = {}
    for arm in ("random5", "rsc5"):
        torch.manual_seed(0)
        np.random.seed(0)
        images, targets = augment(images0.clone(), targets0.clone())
        digests[arm] = digest_tensor_batch(images, targets)
        g = select_gated_indices(8, base_seed=0, epoch=1, batch_idx=0)
        gates[arm] = g.tolist()
    assert digests["random5"] == digests["rsc5"]
    assert gates["random5"] == gates["rsc5"]


def _tiny_step(model, opt, criterion, suppressor, images, targets, frozen):
    model.train()
    frozen.enforce(model)
    suppressor.set_target(targets)
    opt.zero_grad(set_to_none=True)
    frozen.assert_unchanged(model, label="pre_forward")
    logits = model(images, suppress_fn=suppressor if suppressor.mode != "none" else None)
    frozen.assert_unchanged(model, label="pre_backward")
    loss = criterion(logits, targets)
    loss.backward()
    opt.step()
    frozen.enforce(model)
    frozen.assert_unchanged(model, label="post_step")
    return float(loss.detach())


def test_uninterrupted_vs_resumed_synthetic_training(tmp_path):
    seed = 11
    torch.manual_seed(seed)
    np.random.seed(seed)
    images = torch.randn(8, 1, 32, 32)
    targets = (torch.rand(8, 1, 32, 32) > 0.7).float()
    criterion = DiceBCELoss()

    def fresh_stack():
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = UNet(1, variant="standard")
        frozen = FrozenBNRunningStats(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        supp = ChannelRSCSuppressor.from_arm("rsc5", mask_seed=seed)
        return model, frozen, opt, supp

    model_a, frozen_a, opt_a, supp_a = fresh_stack()
    losses_a = []
    for step in range(4):
        supp_a.epoch = 1
        supp_a.batch_idx = step
        losses_a.append(_tiny_step(model_a, opt_a, criterion, supp_a, images, targets, frozen_a))

    model_b, frozen_b, opt_b, supp_b = fresh_stack()
    for step in range(2):
        supp_b.epoch = 1
        supp_b.batch_idx = step
        _tiny_step(model_b, opt_b, criterion, supp_b, images, targets, frozen_b)
    ckpt = {
        "model": {k: v.detach().cpu().clone() for k, v in model_b.state_dict().items()},
        "optimizer": copy.deepcopy(opt_b.state_dict()),
        "mask_stream": supp_b.state_dict(),
        "rng": capture_rng(),
        "frozen_bn_snapshot": {k: v.clone() for k, v in frozen_b.snapshot.items()},
    }
    path = tmp_path / "resume.pt"
    torch.save(ckpt, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)

    model_c = UNet(1, variant="standard")
    model_c.load_state_dict(loaded["model"])
    frozen_c = FrozenBNRunningStats(model_c)
    frozen_c.snapshot = {k: v.clone() for k, v in loaded["frozen_bn_snapshot"].items()}
    frozen_c.reject_mismatch_on_resume(model_c)
    opt_c = torch.optim.AdamW(model_c.parameters(), lr=1e-4)
    opt_c.load_state_dict(loaded["optimizer"])
    supp_c = ChannelRSCSuppressor.from_arm("rsc5", mask_seed=seed)
    supp_c.load_state_dict(loaded["mask_stream"])
    restore_rng(loaded["rng"])
    losses_c = []
    for step in range(2, 4):
        supp_c.epoch = 1
        supp_c.batch_idx = step
        losses_c.append(_tiny_step(model_c, opt_c, criterion, supp_c, images, targets, frozen_c))
    for a, b in zip(losses_c, losses_a[2:]):
        assert abs(a - b) < 1e-6
    for (n1, t1), (n2, t2) in zip(model_a.named_parameters(), model_c.named_parameters()):
        assert n1 == n2
        assert torch.allclose(t1, t2, atol=1e-6, rtol=1e-6)


def test_all_three_arms_full_optimizer_smoke():
    images = torch.randn(8, 1, 32, 32)
    targets = (torch.rand(8, 1, 32, 32) > 0.7).float()
    criterion = DiceBCELoss()
    for arm in RSC_ARMS:
        model = UNet(1, variant="standard")
        frozen = FrozenBNRunningStats(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        suppressor = ChannelRSCSuppressor.from_arm(arm, mask_seed=0)
        suppressor.set_epoch(1)
        loss = _tiny_step(model, opt, criterion, suppressor, images, targets, frozen)
        assert np.isfinite(loss)
        model.eval()
        with torch.no_grad():
            out = model(images)
        assert torch.isfinite(out).all()


def test_no_test_loading_helper_contract():
    # train_rsc5 documents/asserts disjointness without load_cases(test).
    import inspect
    from fibroid import train_rsc5

    src = inspect.getsource(train_rsc5.train_arm)
    assert "load_cases(args.cache, test_ids)" not in src
    assert "n_test_patients_not_loaded" in src


def test_w0_eligible_best_saved_at_epoch_zero(tmp_path):
    # Unit-level: save_weight_checkpoint kind best at epoch 0 is the eligibility mechanism.
    from fibroid.train_rsc5 import save_weight_checkpoint

    model = UNet(1, variant="standard")
    path = tmp_path / "best.pt"
    save_weight_checkpoint(
        model, path, epoch=0, val_dice=0.5170988943, val_loss=1.0, exp_id="x", arm="control", kind="best"
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 0
    assert ckpt["w0_eligible"] is True
    assert ckpt["checkpoint_kind"] == "best"


def test_modal_rsc5_continuation_guards(monkeypatch, tmp_path):
    monkeypatch.setattr(rsc_modal, "CAMPAIGN", tmp_path)
    monkeypatch.setattr(rsc_modal, "out_vol", FakeVolume())
    with pytest.raises(RuntimeError, match="missing existing runtime budget ledger"):
        rsc_modal.require_continuation_preflight(tmp_path / "rsc5_frozenbn_v1")
    prior = {
        "entries": [{"job": "bn_recalibration_v1", "estimated_usd": 1.1666666666666667, "status": "ok"},
                    {"job": "campaign", "estimated_usd": 7.166666666666667, "status": "ok"}],
        "reservations": [],
        "estimated_spent_usd": 8.333333333333334,
        "reserved_usd": 0.0,
        "remaining_operating_usd": 31.666666666666666,
    }
    # Use exact campaign totals from BN_RESULTS
    prior["estimated_spent_usd"] = 8.333333
    prior["remaining_operating_usd"] = 31.666667
    (tmp_path / "BUDGET_LEDGER_runtime.json").write_text(json.dumps(prior))
    out_root = tmp_path / "rsc5_frozenbn_v1"
    data = rsc_modal.require_continuation_preflight(out_root)
    assert abs(data["estimated_spent_usd"] - 8.333333) < 1e-6
    assert rsc_modal.RESERVE_S == 5700
    assert 3.16 < rsc_modal._estimate_cost(rsc_modal.RESERVE_S) < 3.17
    with pytest.raises(ValueError, match="40-hex"):
        rsc_modal.require_identity("short", "deadbeefcafebabe")
    rsc_modal.require_identity("5fa7f8f888c9cc51bee53bf05db074dfe2749a4e", "deadbeefcafebabe")
    out_root.mkdir()
    with pytest.raises(RuntimeError, match="output root already exists"):
        rsc_modal.require_continuation_preflight(out_root)

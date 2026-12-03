"""Independent audit checks against actual tiny training forwards, no MRI."""
import copy
import random

import numpy as np
import pytest
import torch

from campaigns.elva_20261127.dropout_mask_audit import (
    expected_relu_geometry, verify_batch_masks)
from campaigns.elva_20261127.matched_dropout import MatchedDropout
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.losses import DiceBCELoss
from fibroid.model import UNet


CHANNELS = (4, 8, 16, 32)
SHAPE = (2, 1, 32, 32)
KWARGS = dict(arm="ordinary_dropout", seed=3, epoch=1, step=0,
              model_channels=CHANNELS, input_shape=SHAPE)


@pytest.fixture(scope="module")
def actual_records():
    torch.set_num_threads(2)
    torch.manual_seed(9)
    model = UNet(1, channels=CHANNELS)
    bn = FrozenBNRunningStats(model)
    model.train(); bn.enforce(model)
    with MatchedDropout(model, p=.1, seed=3) as ctrl:
        with ctrl.batch(epoch=1, step=0):
            model(torch.randn(SHAPE))
        return copy.deepcopy(ctrl.records)


@pytest.mark.parametrize("arm,p", [("control", 0.), ("ordinary_dropout", .1)])
def test_actual_optimizer_loop_mask_replay_and_no_auditor_rng_side_effects(arm, p):
    torch.set_num_threads(2)
    model = UNet(1, channels=CHANNELS)
    bn = FrozenBNRunningStats(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = DiceBCELoss()
    x = torch.randn(SHAPE); target = torch.zeros(SHAPE)
    target[:, :, 10:20, 8:18] = 1
    with MatchedDropout(model, p=p, seed=3) as ctrl:
        for epoch in (1, 2):
            for step in (0, 1):
                model.train(); bn.enforce(model); optimizer.zero_grad(set_to_none=True)
                with ctrl.batch(epoch=epoch, step=step):
                    loss = criterion(model(x), target)
                loss.backward(); optimizer.step(); bn.assert_unchanged(model)
                before = torch.random.get_rng_state().clone()
                np_before = np.random.get_state(); py_before = random.getstate()
                result = verify_batch_masks(ctrl.records, **{
                    **KWARGS, "arm": arm, "epoch": epoch, "step": step})
                assert result["layers"] == 14 and result["optimizer_updates_performed"] == 0
                assert not result["acceptance_marker_written"]
                assert torch.equal(before, torch.random.get_rng_state())
                assert random.getstate() == py_before
                assert np.array_equal(np_before[1], np.random.get_state()[1])
                assert np_before[2:] == np.random.get_state()[2:]
                assert (result["dropped"] == 0) == (p == 0)
    assert all(int(state["step"]) == 4 for state in optimizer.state.values())


@pytest.mark.parametrize("field,value", [
    ("seed", 0), ("seed", True), ("p", .2), ("p", False),
    ("dropped", -1), ("dropped", 0), ("elements", 1),
    ("shape", [2, 4, 31, 32]), ("keep_mask_sha256", "0" * 64),
    ("layer", "head"),
])
def test_tampered_layer_rejected(actual_records, field, value):
    changed = copy.deepcopy(actual_records)
    changed[0][field] = value
    with pytest.raises(ValueError):
        verify_batch_masks(changed, **KWARGS)


@pytest.mark.parametrize("kind", ["missing", "extra", "reordered", "unknown_key"])
def test_inventory_not_just_per_record_self_consistency(actual_records, kind):
    changed = copy.deepcopy(actual_records)
    if kind == "missing": changed.pop()
    if kind == "extra": changed.append(copy.deepcopy(changed[-1]))
    if kind == "reordered": changed.reverse()
    if kind == "unknown_key": changed[0]["unreviewed"] = 1
    with pytest.raises(ValueError):
        verify_batch_masks(changed, **KWARGS)


@pytest.mark.parametrize("field,value", [
    ("arm", "rsc"), ("seed", True), ("epoch", 0), ("step", -1),
    ("input_shape", (2, 3, 32, 32)), ("input_shape", (2, 1, 31, 32)),
    ("model_channels", (4, 8)), ("max_layer_elements", 1),
])
def test_trusted_geometry_and_identity_must_match(actual_records, field, value):
    with pytest.raises(ValueError):
        verify_batch_masks(actual_records, **{**KWARGS, field: value})


def test_production_inventory_is_derived_without_allocating_dense_masks():
    specs = expected_relu_geometry((32, 64, 128, 256), (16, 1, 256, 256))
    assert len(specs) == 14
    assert specs[0] == ("encoders.0.2", [16, 32, 256, 256])
    assert specs[-1] == ("decoders.2.5", [16, 32, 256, 256])
    with pytest.raises(ValueError, match="allocation limit"):
        expected_relu_geometry((32, 64, 128, 256), (16000, 1, 256, 256))

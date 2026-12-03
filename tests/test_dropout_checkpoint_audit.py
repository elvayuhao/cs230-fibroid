"""Independent checkpoint inspection using actual tiny optimizer updates."""
import copy
import random

import numpy as np
import pytest
import torch

from campaigns.elva_20261127.dropout_checkpoint_audit import inspect_checkpoint
from campaigns.elva_20261127.matched_dropout import MatchedDropout
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.losses import DiceBCELoss
from fibroid.model import UNet
from fibroid.train import capture_rng


@pytest.fixture(scope="module")
def checkpoints():
    torch.set_num_threads(2); torch.manual_seed(10)
    model = UNet(1, channels=(4, 8, 16, 32))
    initial = copy.deepcopy(model.state_dict())
    frozen = FrozenBNRunningStats(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    cfg = dict(additional_epochs=2, steps_per_epoch=2, model_channels=[4, 8, 16, 32],
               dropout_p=.1, matched_dropout_seed=0, lr=1e-4, weight_decay=1e-4,
               compute={"gpu": None}, fixture_mode="synthetic")

    def pack(epoch):
        return copy.deepcopy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
            frozen_bn=frozen.snapshot, config=cfg, epoch=epoch, next_epoch=epoch + 1,
            best_epoch=epoch, best_dice=.4, completed_updates=epoch * 2,
            stream_sha256="a" * 64 if epoch else None, dropout_p=.1,
            matched_dropout_seed=0, rng={**capture_rng(), "python": random.getstate()}))

    zero = pack(0)
    inputs = torch.randn(2, 1, 32, 32); targets = torch.zeros_like(inputs)
    targets[:, :, 8:18, 10:20] = 1
    with MatchedDropout(model, p=.1) as controller:
        for epoch in (1, 2):
            for step in (0, 1):
                model.train(); frozen.enforce(model); optimizer.zero_grad(set_to_none=True)
                with controller.batch(epoch=epoch, step=step):
                    loss = DiceBCELoss()(model(inputs), targets)
                loss.backward(); optimizer.step(); frozen.assert_unchanged(model)
    return initial, cfg, zero, pack(2)


def run_check(data, payload, epoch=2, config=None):
    initial, cfg, _, _ = data
    return inspect_checkpoint(payload, initial_state=initial,
        expected_config=cfg if config is None else config, expected_epoch=epoch,
        expected_best_epoch=epoch, expected_best_dice=.4,
        expected_stream_sha256="a" * 64 if epoch else None)


@pytest.mark.parametrize("epoch,index", [(0, 2), (2, 3)])
def test_real_checkpoint_and_epoch_zero_best_allowed(checkpoints, epoch, index):
    before = torch.random.get_rng_state().clone()
    py_before = random.getstate(); np_before = np.random.get_state()
    out = run_check(checkpoints, checkpoints[index], epoch=epoch)
    assert out["optimizer_steps_per_parameter"] == epoch * 2
    assert out["optimizer_updates_performed_by_auditor"] == 0
    assert not out["acceptance_marker_written"]
    assert out["frozen_bn_buffers"] == 42
    assert torch.equal(before, torch.random.get_rng_state())
    assert py_before == random.getstate()
    assert np.array_equal(np_before[1], np.random.get_state()[1])
    assert np_before[2:] == np.random.get_state()[2:]


@pytest.mark.parametrize("kind", [
    "missing_weight", "nonfinite_weight", "changed_bn", "missing_bn", "forged_bn",
    "wrong_shape", "wrong_dtype", "unchanged_trained_model", "wrong_config",
    "wrong_epoch", "wrong_next_epoch", "wrong_best", "wrong_metric", "wrong_updates",
    "wrong_stream", "wrong_dropout", "wrong_seed", "missing_rng", "bad_torch_rng",
    "bad_python_rng", "bad_numpy_rng", "missing_state", "extra_state", "state_order",
    "fractional_step", "nonfinite_step", "wrong_step", "nonfinite_moment",
    "negative_variance", "wrong_moment_shape", "wrong_lr", "wrong_betas", "amsgrad",
    "maximize", "wrong_optimizer_schema",
])
def test_corrupted_actual_checkpoint_rejected(checkpoints, kind):
    ck = copy.deepcopy(checkpoints[3])
    weight = "encoders.0.0.weight"
    bn = "encoders.0.1.running_mean"
    opt = ck["optimizer"]; group = opt["param_groups"][0]
    first = opt["state"][0]
    if kind == "missing_weight": ck["model"].pop(weight)
    if kind == "nonfinite_weight": ck["model"][weight].flatten()[0] = float("nan")
    if kind == "changed_bn": ck["model"][bn] += 1
    if kind == "missing_bn": ck["frozen_bn"].pop(bn)
    if kind == "forged_bn": ck["frozen_bn"][bn] += 1
    if kind == "wrong_shape": ck["model"][weight] = ck["model"][weight][:1]
    if kind == "wrong_dtype": ck["model"][weight] = ck["model"][weight].double()
    if kind == "unchanged_trained_model": ck["model"] = copy.deepcopy(checkpoints[0])
    if kind == "wrong_config": ck["config"]["lr"] = .1
    if kind == "wrong_epoch": ck["epoch"] = 1
    if kind == "wrong_next_epoch": ck["next_epoch"] = 4
    if kind == "wrong_best": ck["best_epoch"] = 0
    if kind == "wrong_metric": ck["best_dice"] = float("nan")
    if kind == "wrong_updates": ck["completed_updates"] = 3
    if kind == "wrong_stream": ck["stream_sha256"] = "b" * 64
    if kind == "wrong_dropout": ck["dropout_p"] = 0.
    if kind == "wrong_seed": ck["matched_dropout_seed"] = 1
    if kind == "missing_rng": ck["rng"].pop("python")
    if kind == "bad_torch_rng": ck["rng"]["torch"] = torch.zeros(1, dtype=torch.uint8)
    if kind == "bad_python_rng": ck["rng"]["python"] = ()
    if kind == "bad_numpy_rng": ck["rng"]["numpy"] = ()
    if kind == "missing_state": opt["state"].pop(0)
    if kind == "extra_state": opt["state"][999] = copy.deepcopy(first)
    if kind == "state_order": group["params"].reverse()
    if kind == "fractional_step": first["step"] = torch.tensor(4.25)
    if kind == "nonfinite_step": first["step"] = torch.tensor(float("nan"))
    if kind == "wrong_step": first["step"] = torch.tensor(3.)
    if kind == "nonfinite_moment": first["exp_avg"].flatten()[0] = float("inf")
    if kind == "negative_variance": first["exp_avg_sq"].flatten()[0] = -1
    if kind == "wrong_moment_shape": first["exp_avg"] = torch.zeros(1)
    if kind == "wrong_lr": group["lr"] = .1
    if kind == "wrong_betas": group["betas"] = (.5, .999)
    if kind == "amsgrad": group["amsgrad"] = True
    if kind == "maximize": group["maximize"] = True
    if kind == "wrong_optimizer_schema": first["extra"] = torch.tensor(1.)
    with pytest.raises((ValueError, KeyError)):
        run_check(checkpoints, ck)


def test_cuda_checkpoint_needs_cuda_rng_structure(checkpoints):
    cfg = copy.deepcopy(checkpoints[1]); cfg["compute"]["gpu"] = "A10G"
    ck = copy.deepcopy(checkpoints[3]); ck["config"] = cfg
    ck["rng"].pop("cuda", None)
    with pytest.raises(ValueError, match="CUDA RNG"):
        run_check(checkpoints, ck, config=cfg)


def test_epoch_zero_cannot_hide_trained_weights_or_optimizer(checkpoints):
    ck = copy.deepcopy(checkpoints[2]); ck["model"] = copy.deepcopy(checkpoints[3]["model"])
    with pytest.raises(ValueError, match="weight identity"):
        run_check(checkpoints, ck, epoch=0)
    ck = copy.deepcopy(checkpoints[2]); ck["optimizer"] = copy.deepcopy(checkpoints[3]["optimizer"])
    with pytest.raises(ValueError, match="state coverage"):
        run_check(checkpoints, ck, epoch=0)

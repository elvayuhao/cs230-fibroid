"""Regression tests for suppression BN side-effects and eval parity."""

import copy

import torch
from torch import nn

from fibroid.losses import DiceBCELoss
from fibroid.model import UNet
from fibroid.suppress import BottleneckSuppressor, bn_num_batches_tracked


def _batch(channels=1, n=4, size=64):
    images = torch.randn(n, channels, size, size)
    targets = (torch.rand(n, 1, size, size) > 0.7).float()
    return images, targets


def test_eval_parity_ignores_suppress_fn():
    model = UNet(1, variant="standard")
    model.eval()
    x = torch.randn(2, 1, 64, 64)
    suppressor = BottleneckSuppressor("random", 0.5)
    with torch.no_grad():
        a = model(x)
        b = model(x, suppress_fn=suppressor)
    assert torch.allclose(a, b)


def test_eval_with_grad_enabled_still_no_suppress():
    model = UNet(1, variant="standard")
    model.eval()
    x = torch.randn(2, 1, 64, 64, requires_grad=True)
    suppressor = BottleneckSuppressor("random", 0.5)
    a = model(x)
    b = model(x, suppress_fn=suppressor)
    assert torch.allclose(a, b)
    assert suppressor.last_stats.get("skipped") == "eval" or suppressor.last_stats["dropped"] == 0


def test_one_bn_update_per_optimizer_step_all_arms():
    """Encoder and decoder BN counters must increase by exactly 1 per step."""
    criterion = DiceBCELoss()
    images, targets = _batch()
    for mode in ("none", "random", "importance"):
        model = UNet(1, variant="standard")
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        suppressor = BottleneckSuppressor(mode, 0.25)
        before = bn_num_batches_tracked(model)

        suppressor.set_target(targets)
        opt.zero_grad()
        logits = model(images, suppress_fn=None if mode == "none" else suppressor)
        loss = criterion(logits, targets)
        loss.backward()
        opt.step()

        after = bn_num_batches_tracked(model)
        for name, prev in before.items():
            delta = after[name] - prev
            assert delta == 1, f"{mode}: {name} increased by {delta}, expected 1"


def test_importance_scoring_does_not_double_decoder_bn():
    model = UNet(1, variant="standard")
    model.train()
    images, targets = _batch()
    suppressor = BottleneckSuppressor("importance", 0.25)
    suppressor.set_target(targets)
    before = bn_num_batches_tracked(model)
    logits = model(images, suppress_fn=suppressor)
    after = bn_num_batches_tracked(model)
    decoder_deltas = {k: after[k] - before[k] for k in before if k.startswith("decoders")}
    encoder_deltas = {k: after[k] - before[k] for k in before if k.startswith("encoders")}
    assert decoder_deltas and all(v == 1 for v in decoder_deltas.values())
    assert encoder_deltas and all(v == 1 for v in encoder_deltas.values())
    assert torch.isfinite(logits).all()


def test_random_and_importance_batch_shared_mask_shape():
    suppressor_r = BottleneckSuppressor("random", 0.25)
    suppressor_i = BottleneckSuppressor("importance", 0.25)
    mask_r, n_r = suppressor_r.channel_mask(256, torch.device("cpu"))
    scores = torch.arange(256.0)
    mask_i, n_i = suppressor_i.channel_mask(256, torch.device("cpu"), scores=scores)
    assert mask_r.shape == mask_i.shape == (1, 256, 1, 1)
    assert n_r == n_i == 64
    # broadcast over batch
    feat = torch.randn(4, 256, 8, 8)
    assert (feat * mask_r).shape == feat.shape

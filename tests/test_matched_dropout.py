"""Synthetic actual optimizer tests; no clinical data or paid-job side effects."""
import copy
import math

import pytest
import torch

from campaigns.elva_20261127.matched_dropout import MatchedDropout, keyed_mask
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.losses import DiceBCELoss
from fibroid.model import UNet


@pytest.fixture(autouse=True)
def tiny_cpu():
    torch.set_num_threads(2)
    torch.manual_seed(4)


def model():
    return UNet(1, channels=(4, 8, 16, 32))


def test_keyed_mask_rate_scaling_gradient_rng_and_replay():
    state = torch.random.get_rng_state().clone()
    keep, stats = keyed_mask((10, 10, 32, 32), p=.1, seed=7, epoch=1, step=0, layer="l")
    assert torch.equal(state, torch.random.get_rng_state())
    assert abs(stats["dropped"] / stats["elements"] - .1) < .004
    torch.rand(17)
    repeated, again = keyed_mask(keep.shape, p=.1, seed=7, epoch=1, step=0, layer="l")
    assert stats == again and torch.equal(keep, repeated)
    x = torch.ones(keep.shape, requires_grad=True)
    y = x * keep / .9
    y.sum().backward()
    assert torch.equal(x.grad, keep.float() / .9)
    assert abs(float(y.mean().detach()) - 1) < .005
    # Spatial elements are independent, unlike channel Dropout2d.
    assert keep[0, 0].any() and (~keep[0, 0]).any()


@pytest.mark.parametrize("field,value", [("p", -1), ("p", 1), ("p", math.nan),
    ("p", True), ("seed", -1), ("epoch", 0), ("step", True), ("layer", "")])
def test_invalid_key_rejected(field, value):
    kwargs = dict(p=.1, seed=0, epoch=1, step=0, layer="l")
    kwargs[field] = value
    with pytest.raises(ValueError):
        keyed_mask((1, 2, 3, 4), **kwargs)


def test_eval_and_control_exact_w0_parity_and_hook_cleanup():
    m = model(); x = torch.randn(2, 1, 32, 32)
    m.eval(); original = m(x).detach(); state = copy.deepcopy(m.state_dict())
    for probability in (0., .1):
        with MatchedDropout(m, p=probability) as controller:
            assert torch.equal(m(x), original)
            assert controller.records == []
            assert state.keys() == m.state_dict().keys()
            assert all(torch.equal(state[k], v) for k, v in m.state_dict().items())
        assert not any(layer._forward_hooks for layer in m.modules())
    frozen = FrozenBNRunningStats(m)
    m.train(); frozen.enforce(m)
    with MatchedDropout(m, p=0) as controller:
        with controller.batch(epoch=1, step=0):
            assert torch.equal(m(x), original)
        assert len(controller.records) == 14
        assert all(row["dropped"] == 0 for row in controller.records)


def test_real_equal_update_loops_frozen_bn_affine_and_mask_replay(tmp_path):
    initial = model().state_dict()
    inputs = [torch.randn(2, 1, 32, 32) for _ in range(4)]
    target = torch.zeros(2, 1, 32, 32); target[:, :, 8:15, 8:15] = 1
    results = []
    for arm, probability in (("control", 0), ("dropout", .1)):
        m = model(); m.load_state_dict(initial)
        frozen = FrozenBNRunningStats(m)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
        rows = []
        with MatchedDropout(m, p=probability) as controller:
            for step, x in enumerate(inputs):
                m.train(); frozen.enforce(m); opt.zero_grad(set_to_none=True)
                rng = torch.random.get_rng_state().clone()
                with controller.batch(epoch=1, step=step):
                    loss = DiceBCELoss()(m(x), target)
                assert torch.equal(rng, torch.random.get_rng_state())
                loss.backward(); opt.step(); frozen.assert_unchanged(m)
                assert torch.isfinite(loss)
                for row in controller.records:
                    _, replay = keyed_mask(tuple(row["shape"]), p=probability, seed=0,
                                           epoch=1, step=step, layer=row["layer"])
                    assert replay == row
                rows.append(copy.deepcopy(controller.records))
            m.eval(); prediction = m(inputs[0]).detach()
        assert all(int(s["step"]) == 4 for s in opt.state.values())
        assert any(not torch.equal(initial[k], v) for k, v in m.state_dict().items()
                   if k.endswith("weight") and v.ndim == 1)
        torch.save({"model": m.state_dict(), "optimizer": opt.state_dict(), "masks": rows}, tmp_path / f"{arm}.pt")
        restored = model(); restored.load_state_dict(torch.load(tmp_path / f"{arm}.pt", weights_only=False)["model"])
        restored.eval()
        assert torch.equal(prediction, restored(inputs[0]))
        results.append(prediction)
    assert not torch.equal(*results)


def test_context_and_combined_intervention_guards():
    m = model(); x = torch.randn(2, 1, 32, 32); m.train()
    with MatchedDropout(m) as controller:
        with pytest.raises(RuntimeError, match="explicit batch"):
            m(x)
        with pytest.raises(RuntimeError, match="already"):
            MatchedDropout(m)
        with pytest.raises(RuntimeError, match="incomplete"):
            with controller.batch(epoch=1, step=0):
                pass
        with pytest.raises(RuntimeError, match="duplicate"):
            with controller.batch(epoch=1, step=0):
                pass
        with pytest.raises(RuntimeError, match="more than one"):
            with controller.batch(epoch=1, step=1):
                m(x); m(x)
    with pytest.raises(RuntimeError, match="closed"):
        with controller.batch(epoch=2, step=0):
            pass
    with pytest.raises(ValueError, match="standard"):
        MatchedDropout(UNet(1, channels=(4, 8), variant="dropout"))

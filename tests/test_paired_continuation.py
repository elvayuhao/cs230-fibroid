"""Real CPU optimization/export/restore tests; fixture metrics are NOT research results."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

import fibroid.paired_continuation as p
from fibroid.model import UNet


class Sink:
    def __init__(self, *_):
        self.rows = []
    def log(self, row):
        self.rows.append(row)
    def finish(self, *args):
        pass
    def fail(self):
        pass


class NoisySink(Sink):
    def log(self, row):
        random.random(); np.random.rand(5); torch.rand(9)
        super().log(row)


@pytest.fixture
def fixture(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(12)
    cache = tmp_path / "cache"
    cache.mkdir()
    split = {"train": ["train1", "train2"], "validation": ["val1"], "test_not_loaded": ["test1"]}
    for pid in split["train"] + split["validation"]:
        image = np.random.default_rng(13).normal(size=(3, 32, 32)).astype(np.float32)
        mask = np.zeros_like(image, dtype=np.uint8)
        mask[:, 3:12, 3:12] = 1
        mask[:, 5:8, 5:8] = 2
        mask[1, 16:20, 16:20] = 3
        np.savez(cache / f"{pid}.npz", image=image, mask=mask, voxel_ml=.1)
    # If test pixels are opened, any attempt to load this deliberately invalid file fails.
    (cache / "test1.npz").write_bytes(b"TEST PIXELS MUST NEVER BE OPENED")
    tr, va, proof = p.load_verified_data(cache, split)
    w0 = tmp_path / "w0.pt"
    original = UNet(1, channels=(4, 8, 16, 32))
    torch.save({"model": original.state_dict()}, w0)
    gate = p.cpu_stream_gate(tr, 2, 2)
    model = p.AnatomyUNet(1, channels=(4, 8, 16, 32))
    p.load_w0(model, w0, 1)
    bn = p.FrozenBNRunningStats(model)
    report = p.evaluate(model, va, tr, 1, torch.device("cpu"), bn, p.DiceBCELoss(), "val")
    expected = float(np.mean([x["dice"] for x in report["patients"]]))
    return dict(cache=cache, split=split, tr=tr, va=va, proof=proof, w0=w0, gate=gate,
                expected=expected, root=tmp_path)


def config(f, arm, epochs=12):
    return p.make_config(arm, f["split"], f["proof"], f["w0"], epochs=epochs,
                         batch_size=2, steps=2, channels=(4, 8, 16, 32), source_commit="0"*40)


def run(f, arm, *, name=None, epochs=12, sink=Sink, reference=None, cfg=None, gate=None):
    path = f["root"] / (name or arm)
    result = p.train_arm(f["tr"], f["va"], f["split"], f["proof"], f["w0"], path,
                        cfg or config(f, arm, epochs), gate or f["gate"], device="cpu",
                        reference=reference, expected_w0_dice=f["expected"], sink_factory=sink)
    return path, result


def assert_nested_equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


def test_actual_all_five_arms_twelve_epochs(fixture):
    f = fixture
    control, _ = run(f, "control")
    control_rows = [json.loads((control / "streams" / f"epoch_{e:02d}.json").read_text()) for e in range(1, 13)]
    raw = torch.load(f["w0"], weights_only=False)["model"]
    for arm in p.ARMS:
        if arm == "control":
            path = control
        else:
            path, _ = run(f, arm, reference=control)
        complete = json.loads((path / "COMPLETE.json").read_text())
        assert complete["completed_epochs"] == 12
        assert complete["test_pixels_loaded"] == 0 and complete["qualitative_slices"] == 3
        assert complete["best_dice"] >= f["expected"]
        history = json.loads((path / "history.json").read_text())
        assert len(history) == 12 and all(r["steps"] == 2 for r in history)
        assert all(np.isfinite(r["val/dice"]) and np.isfinite(r["train/loss"]) for r in history)
        ckpt = torch.load(path / "last.pt", weights_only=False)
        assert ckpt["epoch"] == 12 and ckpt["next_epoch"] == 13
        assert ckpt["config"]["cache_inventory_sha256"] == f["proof"]["inventory_sha256"]
        assert ckpt["config"]["source_sha256"] == p.source_digest()
        assert {"optimizer", "rng", "mask_stream", "data_stream", "frozen_bn"} <= ckpt.keys()
        for key, value in ckpt["frozen_bn"].items():
            assert torch.equal(value, raw[key]) and torch.equal(value, ckpt["model"][key])
        # Real optimizer updated trainable BN affine, while buffers stayed fixed.
        assert any(not torch.equal(ckpt["model"][k], raw[k]) for k in raw
                   if k.endswith("weight") and raw[k].ndim == 1)
        for epoch in range(1, 13):
            rows = json.loads((path / "streams" / f"epoch_{epoch:02d}.json").read_text())
            assert len(rows) == 2
            for a, b in zip(control_rows[epoch-1], rows):
                p.assert_batch_match(a, b)
                assert b["suppression_active"] == p.suppressed(arm, epoch)
                if b["suppression_active"]:
                    assert b["suppression_stats"]["gate_hash"] == b["gate_hash"]
                    assert b["suppression_stats"]["n_gated"] == 1
                    assert b["suppression_stats"]["dropped"] == 2
            if arm == "context3":
                assert rows[0]["full_augmented_input"] != control_rows[epoch-1][0]["full_augmented_input"]
        for phase in ("best", "final"):
            q = json.loads((path / f"qualitative_{phase}.json").read_text())
            assert q["n_slices"] == 3 and q["n_patients"] == 1
            assert all((path / r["image"]).is_file() for r in q["rows"])


def test_rng_logging_cannot_change_weights_or_optimizer(fixture):
    a, _ = run(fixture, "control", name="quiet", epochs=2)
    b, _ = run(fixture, "control", name="noisy", epochs=2, sink=NoisySink)
    aa = torch.load(a / "last.pt", weights_only=False)
    bb = torch.load(b / "last.pt", weights_only=False)
    for key in ("model", "optimizer", "rng", "mask_stream", "data_stream"):
        assert_nested_equal(aa[key], bb[key])


def test_pairing_failure_stops_before_optimizer_step(fixture, monkeypatch):
    f = fixture
    control, _ = run(f, "control", epochs=1)
    stream = control / "streams" / "epoch_01.json"
    rows = json.loads(stream.read_text()); rows[0]["center_noise"] = "corrupt"
    stream.write_text(json.dumps(rows))
    updates = []
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_a, **_k: updates.append(1))
    with pytest.raises(AssertionError, match="center_noise"):
        run(f, "anatomy", epochs=1, reference=control)
    assert updates == []
    assert (f["root"] / "anatomy/FAILED.json").is_file()
    assert not (f["root"] / "anatomy/last.pt").exists()


@pytest.mark.parametrize("field", ["source_sha256", "cache_inventory_sha256", "split_hash", "w0_sha256"])
def test_provenance_fails_before_output_or_optimization(fixture, field):
    cfg = config(fixture, "control"); cfg[field] = "wrong"
    with pytest.raises(RuntimeError, match="provenance"):
        run(fixture, "control", cfg=cfg)
    assert not (fixture["root"] / "control").exists()


def test_load_only_train_val_and_reject_cache_mutation(fixture, monkeypatch):
    f = fixture; opened = []
    original = np.load
    def load(path, **kw):
        opened.append(Path(path).stem)
        assert Path(path).stem != "test1"
        return original(path, **kw)
    monkeypatch.setattr(np, "load", load)
    tr, va, proof = p.load_verified_data(f["cache"], f["split"])
    assert opened == ["train1", "train2", "val1"]
    assert [c["id"] for c in tr + va] == opened
    manifest = [r for r in proof["files"] if r["split"] == "train"]
    manifest[0] = {**manifest[0], "sha256": "changed"}
    with pytest.raises(RuntimeError, match="changed since"):
        p.load_verified_data(f["cache"], f["split"], manifest)


def test_duplicate_output_and_missing_control_rejected(fixture):
    run(fixture, "control", epochs=1)
    with pytest.raises(RuntimeError, match="Existing arm"):
        run(fixture, "control", epochs=1)
    with pytest.raises(RuntimeError, match="needs same-pilot"):
        run(fixture, "anatomy", epochs=1)


def test_resume_exact_model_optimizer_and_rng(fixture):
    f = fixture
    path, _ = run(f, "control", epochs=2)
    cfg = config(f, "control", epochs=2)
    objects = []
    for _ in range(2):
        model = p.AnatomyUNet(1, channels=(4, 8, 16, 32))
        p.load_w0(model, f["w0"], 1)
        bn = p.FrozenBNRunningStats(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        sup = p.ChannelRSCSuppressor.from_arm("rsc5", mask_seed=0)
        ckpt = p.restore_checkpoint(path / "last.pt", model, opt, sup, bn, cfg)
        assert ckpt["next_epoch"] == 3
        objects.append((model, opt, sup, bn, p.capture_rng()))
    assert_nested_equal(objects[0][-1], objects[1][-1])
    for model, opt, sup, bn, _ in objects:
        model.train(); bn.enforce(model)
        x, y, _ = next(p.batches(f["tr"], 1, 2, 3, 0, 2))
        opt.zero_grad(); p.DiceBCELoss()(model(x), y[:, :1]).backward(); opt.step()
        bn.assert_unchanged(model)
    assert_nested_equal(objects[0][0].state_dict(), objects[1][0].state_dict())
    assert_nested_equal(objects[0][1].state_dict(), objects[1][1].state_dict())
    bad = copy.deepcopy(cfg); bad["source_sha256"] = "bad"
    model, opt, sup, bn, _ = objects[0]
    with pytest.raises(RuntimeError, match="provenance"):
        p.restore_checkpoint(path / "last.pt", model, opt, sup, bn, bad)


def test_nonfinite_gradient_preserves_failure_and_no_update(fixture, monkeypatch):
    original = p.AnatomyUNet
    def broken(*a, **kw):
        model = original(*a, **kw)
        model.head.weight.register_hook(lambda grad: grad * float("nan"))
        return model
    monkeypatch.setattr(p, "AnatomyUNet", broken)
    updates = []
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_a, **_k: updates.append(1))
    with pytest.raises((FloatingPointError, RuntimeError), match="[Nn]on.?finite"):
        run(fixture, "control", epochs=1)
    assert updates == []
    assert (fixture["root"] / "control/best.pt").exists()  # epoch-zero checkpoint retained
    assert not (fixture["root"] / "control/COMPLETE.json").exists()


def test_logging_failure_has_checkpoint_not_false_complete(fixture):
    class FailSink(NoisySink):
        def log(self, row):
            super().log(row)
            if row["epoch"] == 1:
                raise RuntimeError("logger unavailable")
    with pytest.raises(RuntimeError, match="logger unavailable"):
        run(fixture, "control", epochs=2, sink=FailSink)
    path = fixture["root"] / "control"
    assert (path / "last.pt").is_file() and (path / "FAILED.json").is_file()
    assert not (path / "COMPLETE.json").exists()
    ckpt = torch.load(path / "last.pt", weights_only=False)
    assert ckpt["epoch"] == 1 and ckpt["next_epoch"] == 2


def test_resume_rejects_corrupt_stream_record(fixture):
    f = fixture; path, _ = run(f, "control", epochs=1)
    model = p.AnatomyUNet(1, channels=(4, 8, 16, 32)); p.load_w0(model, f["w0"], 1)
    bn = p.FrozenBNRunningStats(model); opt = torch.optim.AdamW(model.parameters())
    sup = p.ChannelRSCSuppressor.from_arm("rsc5", mask_seed=0)
    (path / "streams/epoch_01.json").write_text("[]")
    with pytest.raises(RuntimeError, match="saved stream"):
        p.restore_checkpoint(path / "last.pt", model, opt, sup, bn, config(f, "control", epochs=1))


def test_w0_remains_eligible_even_after_worse_training(fixture, monkeypatch):
    original = p.evaluate
    calls = []
    def scoring(*a, **kw):
        report = original(*a, **kw)
        calls.append(1)
        # Only checkpoint-selection fixture changes; optimization still executes.
        for row in report["patients"]:
            row["dice"] = fixture["expected"] if len(calls) == 1 else -1.
        return report
    monkeypatch.setattr(p, "evaluate", scoring)
    path, summary = run(fixture, "control", epochs=2)
    assert summary["best_epoch"] == 0
    best = torch.load(path / "best.pt", weights_only=False)
    assert best["epoch"] == 0 and best["optimizer"]["state"] == {}
    raw = torch.load(fixture["w0"], weights_only=False)["model"]
    for key, value in raw.items():
        assert torch.equal(value, best["model"][key])

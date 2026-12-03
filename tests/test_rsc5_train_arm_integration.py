"""End-to-end synthetic integration for fibroid.train_rsc5.train_arm.

Exercises the real trainer, DataLoader shuffle, and augment paths with a tiny
U-Net + NPZ cache. Not helper-only / source-string checks.
"""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import fibroid.train_rsc5 as tr
from fibroid.data import load_meta, split_patients
from fibroid.experiment import file_sha256
from fibroid.train import evaluate_cases, load_warm_start


class TinyUNet(nn.Module):
    """Small U-Net-shaped stand-in with BN + bottleneck suppress hook."""

    def __init__(self, in_channels, out_channels=1, channels=(8, 16), variant="standard", **_kwargs):
        super().__init__()
        self.variant = variant
        self.skip_drop_prob = 0.0
        widths = [in_channels, *channels]
        self.encoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
            )
            for a, b in zip(widths, widths[1:])
        )
        self.pool = nn.MaxPool2d(2)
        pairs = list(zip(channels[:0:-1], channels[-2::-1]))
        self.upsamplers = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in pairs)
        self.decoders = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(2 * b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
            )
            for _, b in pairs
        )
        self.head = nn.Conv2d(channels[0], out_channels, 1)

    def set_keep_prob(self, keep_prob):
        return None

    def _drop_skip(self, skip):
        return skip

    def decode_from_bottleneck(self, x, skips):
        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = decoder(torch.cat([upsample(x), self._drop_skip(skip)], dim=1))
        return self.head(x)

    def forward(self, x, suppress_fn=None):
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        if suppress_fn is not None and self.training:
            x = suppress_fn.apply(self, x, skips)
        return self.decode_from_bottleneck(x, skips)


def _write_synthetic_cache(root: Path, *, n_patients: int = 15, depth: int = 4, size: int = 32):
    """Create folds.json + NPZ files. Fold 0 is the held-out test fold."""
    root.mkdir(parents=True, exist_ok=True)
    patients = {}
    rng = np.random.default_rng(0)
    for i in range(n_patients):
        pid = f"p{i:02d}"
        fold = i % 5
        image = rng.normal(0, 1, size=(depth, size, size)).astype(np.float16)
        mask = np.zeros((depth, size, size), dtype=np.uint8)
        # Sparse myoma (label 3) so Dice is defined but not saturated.
        mask[:, size // 4 : size // 4 + 2, size // 4 : size // 4 + 2] = 3
        np.savez_compressed(root / f"{pid}.npz", image=image, mask=mask, voxel_ml=np.float32(0.01))
        patients[pid] = {"fold": fold, "irregular_mask": False, "myoma_ml": 1.0}
    meta = {"n_folds": 5, "seed": 0, "patients": patients}
    (root / "folds.json").write_text(json.dumps(meta))
    return meta


def _make_w0(path: Path) -> None:
    torch.manual_seed(123)
    model = TinyUNet(1)
    torch.save({"model": model.state_dict(), "epoch": 0, "val_dice": 0.0, "variant": "standard"}, path)
    assert file_sha256(path)


def _assert_optimizer_state_equal(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    assert len(a["param_groups"]) == len(b["param_groups"])
    for ga, gb in zip(a["param_groups"], b["param_groups"]):
        assert ga == gb
    assert a["state"].keys() == b["state"].keys()
    for key in a["state"]:
        sa, sb = a["state"][key], b["state"][key]
        assert sa.keys() == sb.keys()
        for field in sa:
            va, vb = sa[field], sb[field]
            if torch.is_tensor(va):
                assert torch.equal(va.cpu(), vb.cpu()), field
            else:
                assert va == vb, field


def _args(*, cache, out, warm_start, arm, epochs=2, expected_w0, wandb=False, resume=False, limit=2):
    return Namespace(
        arm=arm,
        slices=1,
        fold=0,
        cache=Path(cache),
        out=Path(out),
        hashed_out=True,
        epochs=epochs,
        batch_size=4,
        lr=1e-4,
        weight_decay=1e-4,
        seed=0,
        mask_seed=0,
        warm_start=Path(warm_start),
        allow_any_w0=True,
        expected_w0_val_dice=expected_w0,
        limit_patients=limit,
        resume=resume,
        skip_epoch_zero=False,
        run_type="smoke_test",
        wandb=wandb,
        wandb_project="umd-fibroid",
        wandb_entity="elvayu-stanford-university",
        wandb_base_url="https://api.forge.coreweave.com",
        wandb_group="elva_20261116_rsc5_frozenbn_v1",
        wandb_id=None,
        source_commit="5fa7f8f888c9cc51bee53bf05db074dfe2749a4e",
        dirty_hash="deadbeefcafebabe",
    )


def _fold_dir(out_root: Path) -> Path:
    matches = list(Path(out_root).glob("**/fold0"))
    assert matches, f"no fold0 under {out_root}"
    return matches[0]


def _measure_w0_dice(cache: Path, w0: Path, limit: int = 2) -> float:
    meta = load_meta(cache)
    train_ids, val_ids, _ = split_patients(meta, 0)
    val_ids = val_ids[:limit]
    cases = tr.load_cases(cache, val_ids)
    model = TinyUNet(1)
    load_warm_start(model, w0, torch.device("cpu"))
    model.eval()
    return float(evaluate_cases(model, cases, 1, torch.device("cpu"))["val/dice"])


@pytest.fixture
def harness(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    _write_synthetic_cache(cache)
    w0 = tmp_path / "w0.pt"
    _make_w0(w0)
    monkeypatch.setattr(tr, "UNet", TinyUNet)
    expected = _measure_w0_dice(cache, w0)
    meta = load_meta(cache)
    _, _, test_ids = split_patients(meta, 0)
    return {
        "cache": cache,
        "w0": w0,
        "expected_w0": expected,
        "test_ids": set(test_ids),
        "tmp": tmp_path,
    }


def test_train_arm_stream_parity_and_shared_gates(harness, monkeypatch):
    """(a) Identical ordered augmented streams across arms; random/RSC gate hashes match."""
    loaded = []
    real_load = tr.load_cases
    test_ids = harness["test_ids"]

    def spy_load(cache_dir, patient_ids):
        loaded.append(list(patient_ids))
        overlap = set(patient_ids) & test_ids
        if overlap:
            raise AssertionError(f"load_cases received test IDs: {sorted(overlap)}")
        return real_load(cache_dir, patient_ids)

    monkeypatch.setattr(tr, "load_cases", spy_load)

    digests = {}
    gates = {}
    for arm in ("control", "random5", "rsc5"):
        out = harness["tmp"] / f"out_{arm}"
        args = _args(
            cache=harness["cache"],
            out=out,
            warm_start=harness["w0"],
            arm=arm,
            epochs=2,
            expected_w0=harness["expected_w0"],
        )
        tr.train_arm(args, torch.device("cpu"))
        fold = _fold_dir(out)
        parity = json.loads((fold / "stream_parity.json").read_text())
        digests[arm] = parity["stream_digests"]
        gates[arm] = parity["gate_hashes"]
        summary = json.loads((fold / "val_summary.json").read_text())
        assert summary["completion_status"] == "complete"
        assert summary["wandb"]["id"] is None

    assert digests["control"] == digests["random5"] == digests["rsc5"]
    assert gates["random5"] == gates["rsc5"]
    assert gates["random5"]["1"] and gates["random5"]["2"]
    # control records empty gate lists (mode none)
    assert gates["control"]["1"] == [] and gates["control"]["2"] == []
    # (b) spy saw only train/val ids
    assert loaded
    for batch_ids in loaded:
        assert not (set(batch_ids) & test_ids)


def test_train_arm_load_cases_spy_rejects_test_ids(harness, monkeypatch):
    """(b) Explicit rejection if trainer ever requests test IDs."""
    test_ids = harness["test_ids"]
    real_load = tr.load_cases

    def spy_load(cache_dir, patient_ids):
        if set(patient_ids) & test_ids:
            raise AssertionError(f"test IDs leaked into load_cases: {sorted(set(patient_ids) & test_ids)}")
        return real_load(cache_dir, patient_ids)

    monkeypatch.setattr(tr, "load_cases", spy_load)
    # Force a bad call path to prove the spy works, then run a clean train_arm.
    with pytest.raises(AssertionError, match="test IDs leaked"):
        spy_load(harness["cache"], sorted(test_ids)[:1])

    args = _args(
        cache=harness["cache"],
        out=harness["tmp"] / "out_spy",
        warm_start=harness["w0"],
        arm="control",
        epochs=1,
        expected_w0=harness["expected_w0"],
    )
    tr.train_arm(args, torch.device("cpu"))
    assert (_fold_dir(harness["tmp"] / "out_spy") / "val_summary.json").exists()


def test_train_arm_w0_remains_best_when_later_val_worsens(harness, monkeypatch):
    """(c) W0 stays best.pt when subsequent validation Dice declines."""
    w0_dice = harness["expected_w0"]
    real_eval = tr.evaluate_cases
    n = {"k": 0}

    def declining_eval(model, cases, n_slices, device, criterion=None, batch_size=32):
        out = real_eval(model, cases, n_slices, device, criterion=criterion, batch_size=batch_size)
        n["k"] += 1
        if n["k"] == 1:
            return {"val/dice": w0_dice, "val/loss": out["val/loss"]}
        # Strictly worse than W0 for every post-optimization eval.
        return {"val/dice": w0_dice - 0.05 * n["k"], "val/loss": out["val/loss"]}

    monkeypatch.setattr(tr, "evaluate_cases", declining_eval)
    out = harness["tmp"] / "out_w0best"
    args = _args(
        cache=harness["cache"],
        out=out,
        warm_start=harness["w0"],
        arm="control",
        epochs=2,
        expected_w0=w0_dice,
    )
    tr.train_arm(args, torch.device("cpu"))
    fold = _fold_dir(out)
    summary = json.loads((fold / "val_summary.json").read_text())
    best = torch.load(fold / "best.pt", map_location="cpu", weights_only=False)
    assert summary["best_epoch"] == 0
    assert best["epoch"] == 0
    assert best["w0_eligible"] is True
    assert abs(summary["best_val_dice"] - w0_dice) < 1e-9


def test_train_arm_interrupt_resume_matches_uninterrupted(harness, monkeypatch):
    """(d) Mid-run interrupt+resume matches uninterrupted weights/streams."""
    real_save = tr.atomic_torch_save

    def run_uninterrupted(out):
        args = _args(
            cache=harness["cache"],
            out=out,
            warm_start=harness["w0"],
            arm="rsc5",
            epochs=2,
            expected_w0=harness["expected_w0"],
        )
        tr.train_arm(args, torch.device("cpu"))
        return _fold_dir(out)

    uninterrupted = run_uninterrupted(harness["tmp"] / "out_full")

    calls = {"n": 0}

    def interrupt_after_epoch1(obj, path):
        real_save(obj, path)
        if Path(path).name == "last.pt" and int(obj.get("epoch", -1)) == 1:
            calls["n"] += 1
            raise RuntimeError("inject_interrupt_after_epoch1")

    monkeypatch.setattr(tr, "atomic_torch_save", interrupt_after_epoch1)
    partial_root = harness["tmp"] / "out_partial"
    args = _args(
        cache=harness["cache"],
        out=partial_root,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
    )
    with pytest.raises(RuntimeError, match="inject_interrupt_after_epoch1"):
        tr.train_arm(args, torch.device("cpu"))
    monkeypatch.setattr(tr, "atomic_torch_save", real_save)

    args.resume = True
    tr.train_arm(args, torch.device("cpu"))
    resumed = _fold_dir(partial_root)

    u_last = torch.load(uninterrupted / "last.pt", map_location="cpu", weights_only=False)
    r_last = torch.load(resumed / "last.pt", map_location="cpu", weights_only=False)
    assert u_last["epoch"] == r_last["epoch"] == 2
    for k in u_last["model"]:
        assert torch.equal(u_last["model"][k], r_last["model"][k]), k
    _assert_optimizer_state_equal(u_last["optimizer"], r_last["optimizer"])
    assert u_last["stream_digests"] == r_last["stream_digests"]
    assert u_last["gate_hashes"] == r_last["gate_hashes"]
    assert json.loads((resumed / "val_summary.json").read_text())["completion_status"] == "complete"
    assert calls["n"] == 1


def test_train_arm_interrupt_after_final_epoch_before_report(harness, monkeypatch):
    """(d) Resume after final-epoch last.pt but before report completion."""
    real_save = tr.atomic_torch_save

    def interrupt_after_final_last(obj, path):
        real_save(obj, path)
        if Path(path).name == "last.pt" and int(obj.get("epoch", -1)) == 2:
            raise RuntimeError("inject_interrupt_after_final_epoch")

    monkeypatch.setattr(tr, "atomic_torch_save", interrupt_after_final_last)
    out = harness["tmp"] / "out_final_interrupt"
    args = _args(
        cache=harness["cache"],
        out=out,
        warm_start=harness["w0"],
        arm="random5",
        epochs=2,
        expected_w0=harness["expected_w0"],
    )
    with pytest.raises(RuntimeError, match="inject_interrupt_after_final_epoch"):
        tr.train_arm(args, torch.device("cpu"))
    monkeypatch.setattr(tr, "atomic_torch_save", real_save)

    fold = _fold_dir(out)
    assert (fold / "last.pt").exists()
    assert not (fold / "val_summary.json").exists()

    args.resume = True
    tr.train_arm(args, torch.device("cpu"))
    summary = json.loads((fold / "val_summary.json").read_text())
    assert summary["completion_status"] == "complete"
    assert summary["final_val_dice"] is not None
    assert np.isfinite(summary["final_val_dice"])
    assert summary["recovered_completed_training"] is True
    assert (fold / "final.pt").exists()
    assert "best" in json.loads((fold / "validation_diagnostics.json").read_text())


class BoomRun:
    def __init__(self, run_id="boomrun"):
        self.id = run_id
        self.summary = {}
        self.url = f"https://example.invalid/{run_id}"
        self.name = "boom"
        self.entity = "elvayu-stanford-university"
        self.project = "umd-fibroid"

    def log(self, *args, **kwargs):
        _ = torch.randn(64)
        _ = np.random.rand(32)
        raise RuntimeError("inject_wandb_log_failure")

    def finish(self):
        _ = torch.randn(8)
        raise RuntimeError("inject_wandb_finish_failure")


def test_train_arm_wandb_noisy_init_does_not_change_streams(harness, monkeypatch):
    """(e) Fake W&B init that consumes RNG must not alter streams/checkpoints."""

    def noisy_init(*_a, **_k):
        _ = torch.randn(128)
        _ = np.random.rand(64)
        return BoomRun("noisy_init")

    monkeypatch.setattr(tr, "maybe_wandb", noisy_init)
    out_noisy = harness["tmp"] / "out_wandb_noisy_init"
    args_n = _args(
        cache=harness["cache"],
        out=out_noisy,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
        wandb=True,
    )
    tr.train_arm(args_n, torch.device("cpu"))
    fold_n = _fold_dir(out_noisy)
    summary_n = json.loads((fold_n / "val_summary.json").read_text())
    assert summary_n["wandb"]["id"] == "noisy_init"
    assert summary_n["wandb"]["init"]["requested"] is True
    assert summary_n["wandb"]["init"]["ok"] is True
    assert summary_n["wandb"]["init"]["fallback"] is False
    parity_n = json.loads((fold_n / "stream_parity.json").read_text())

    monkeypatch.setattr(tr, "maybe_wandb", lambda *_a, **_k: None)
    out_clean = harness["tmp"] / "out_wandb_clean"
    args_c = _args(
        cache=harness["cache"],
        out=out_clean,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
        wandb=False,
    )
    tr.train_arm(args_c, torch.device("cpu"))
    fold_c = _fold_dir(out_clean)
    parity_c = json.loads((fold_c / "stream_parity.json").read_text())
    assert parity_n["stream_digests"] == parity_c["stream_digests"]
    assert parity_n["gate_hashes"] == parity_c["gate_hashes"]
    n_last = torch.load(fold_n / "last.pt", map_location="cpu", weights_only=False)
    c_last = torch.load(fold_c / "last.pt", map_location="cpu", weights_only=False)
    for k in n_last["model"]:
        assert torch.equal(n_last["model"][k], c_last["model"][k]), k
    _assert_optimizer_state_equal(n_last["optimizer"], c_last["optimizer"])


def test_train_arm_wandb_throwing_init_falls_back_and_preserves(harness, monkeypatch):
    """(e) Throwing W&B init must fallback, keep RNG, and leave durable checkpoints."""

    def throwing_init(*_a, **_k):
        _ = torch.randn(96)
        _ = np.random.rand(48)
        raise RuntimeError("inject_wandb_init_failure")

    monkeypatch.setattr(tr, "maybe_wandb", throwing_init)
    out_throw = harness["tmp"] / "out_wandb_throw_init"
    args_t = _args(
        cache=harness["cache"],
        out=out_throw,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
        wandb=True,
    )
    tr.train_arm(args_t, torch.device("cpu"))
    fold_t = _fold_dir(out_throw)
    assert (fold_t / "best.pt").exists()
    assert (fold_t / "last.pt").exists()
    assert (fold_t / "w0_epoch0_val.json").exists()
    summary_t = json.loads((fold_t / "val_summary.json").read_text())
    assert summary_t["wandb"]["id"] is None
    assert summary_t["wandb"]["init"]["requested"] is True
    assert summary_t["wandb"]["init"]["ok"] is False
    assert summary_t["wandb"]["init"]["fallback"] is True
    assert "inject_wandb_init_failure" in summary_t["wandb"]["init"]["error"]
    parity_t = json.loads((fold_t / "stream_parity.json").read_text())

    monkeypatch.setattr(tr, "maybe_wandb", lambda *_a, **_k: None)
    out_clean = harness["tmp"] / "out_wandb_throw_clean"
    args_c = _args(
        cache=harness["cache"],
        out=out_clean,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
        wandb=False,
    )
    tr.train_arm(args_c, torch.device("cpu"))
    fold_c = _fold_dir(out_clean)
    parity_c = json.loads((fold_c / "stream_parity.json").read_text())
    assert parity_t["stream_digests"] == parity_c["stream_digests"]
    assert parity_t["gate_hashes"] == parity_c["gate_hashes"]
    t_last = torch.load(fold_t / "last.pt", map_location="cpu", weights_only=False)
    c_last = torch.load(fold_c / "last.pt", map_location="cpu", weights_only=False)
    for k in t_last["model"]:
        assert torch.equal(t_last["model"][k], c_last["model"][k]), k
    _assert_optimizer_state_equal(t_last["optimizer"], c_last["optimizer"])


def test_train_arm_wandb_log_errors_do_not_erase_checkpoints(harness, monkeypatch):
    """(e) Successful init + throwing log/finish still leaves durable checkpoints/streams."""

    monkeypatch.setattr(tr, "maybe_wandb", lambda *_a, **_k: BoomRun("boom_log"))
    out_wandb = harness["tmp"] / "out_wandb_log_boom"
    args_w = _args(
        cache=harness["cache"],
        out=out_wandb,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
        wandb=True,
    )
    tr.train_arm(args_w, torch.device("cpu"))
    fold_w = _fold_dir(out_wandb)
    assert (fold_w / "last.pt").exists()
    assert (fold_w / "best.pt").exists()
    summary_w = json.loads((fold_w / "val_summary.json").read_text())
    assert summary_w["wandb"]["id"] == "boom_log"
    assert summary_w["completion_status"] == "complete"
    parity_w = json.loads((fold_w / "stream_parity.json").read_text())

    monkeypatch.setattr(tr, "maybe_wandb", lambda *_a, **_k: None)
    out_clean = harness["tmp"] / "out_wandb_log_clean"
    args_c = _args(
        cache=harness["cache"],
        out=out_clean,
        warm_start=harness["w0"],
        arm="rsc5",
        epochs=2,
        expected_w0=harness["expected_w0"],
        wandb=False,
    )
    tr.train_arm(args_c, torch.device("cpu"))
    fold_c = _fold_dir(out_clean)
    parity_c = json.loads((fold_c / "stream_parity.json").read_text())
    assert parity_w["stream_digests"] == parity_c["stream_digests"]
    assert parity_w["gate_hashes"] == parity_c["gate_hashes"]


def test_require_resume_fields_fail_closed():
    with pytest.raises(RuntimeError, match="missing essential fields"):
        tr.require_resume_fields({"model": {}, "epoch": 1})
    with pytest.raises(RuntimeError, match="missing essential fields"):
        tr.require_resume_fields(
            {
                "model": {},
                "optimizer": {},
                "epoch": 1,
                "best_dice": 0.1,
                "best_epoch": 0,
                "rng": {},
                "numpy_seed_state": (),
                "loader_generator": {},
                "mask_stream": {},
                "frozen_bn_snapshot": {},
                "experiment_id": "x",
                "config": {},
                # stream_digests / gate_hashes intentionally omitted
            }
        )


def test_assert_best_checkpoint_consistent_with_last_fail_closed():
    last = {"best_epoch": 0, "best_dice": 0.5}
    with pytest.raises(RuntimeError, match="best.pt epoch"):
        tr.assert_best_checkpoint_consistent_with_last({"epoch": 1, "val_dice": 0.5}, last)
    with pytest.raises(RuntimeError, match="best.pt val_dice"):
        tr.assert_best_checkpoint_consistent_with_last({"epoch": 0, "val_dice": 0.4}, last)
    tr.assert_best_checkpoint_consistent_with_last({"epoch": 0, "val_dice": 0.5}, last)

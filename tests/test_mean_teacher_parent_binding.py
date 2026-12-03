"""Synthetic JSON-only parent binding tests: no patient pixels or network."""
import hashlib
import json

import pytest

from campaigns.elva_20261127 import mean_teacher_parent_binding as binding


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root = tmp_path / "parent"
    config = {
        "initialization_sha256": binding.ACCEPTED_MODEL_TENSOR_SHA256,
        "initialization": "random", "pretrained": False,
        "train_ids": [f"train_{i}" for i in range(51)],
        "unused_training_ids": [f"unused_{i}" for i in range(153)],
        "validation_ids": [f"val_{i}" for i in range(36)],
        "test_not_loaded": [f"test_{i}" for i in range(60)],
        "epochs": 12, "steps_per_epoch": 291, "batch_size": 16,
        "environment": {"machine": "x86_64", "torch_threads": 4},
        "compute": {"gpu": "NVIDIA A10G", "mixed_precision": False},
    }
    audit = {"status": "efficiency_artifacts_passed", "execution": "efficiency_random_v1"}
    hashes = {"EFFICIENCY_AUDIT.json": write(root / "EFFICIENCY_AUDIT.json", audit),
              "results/labels25/config.json": write(root / "results/labels25/config.json", config)}
    history = []
    for epoch in range(1, 13):
        rows = [{"epoch": epoch, "step": step, "indices": list(range(16)),
                 "identities": [[f"train_{i}", 0] for i in range(16)]}
                for step in range(291)]
        rel = f"results/labels25/streams/epoch_{epoch:02d}.json"
        hashes[rel] = write(root / rel, rows)
        history.append({"epoch": epoch, "steps": 291, "stream_sha256": binding.json_sha(rows)})
    rel = "results/labels25/history.json"
    hashes[rel] = write(root / rel, history)
    # Tests replace only compile-time constants; production has no caller override.
    monkeypatch.setattr(binding, "BOUND_FILES", hashes)
    return root


def test_complete_read_only_metadata_binding(parent):
    before = {p: p.read_bytes() for p in parent.rglob("*.json")}
    result = binding.load_parent_binding(parent)
    assert sum(map(len, result["parent_labeled_streams"].values())) == 3492
    assert result["writes"] is result["pixels_decoded"] is result["launch_approval"] is False
    assert before == {p: p.read_bytes() for p in parent.rglob("*.json")}
    assert binding.verify_parent_runtime(result, environment=result["config"]["environment"],
                                         compute=result["config"]["compute"])["runtime_matches_parent"]


@pytest.mark.parametrize("fault", ["hash", "nonaccepted", "pretrained", "overlap", "epochs",
                                  "runtime_missing", "stream_count", "stream_membership"])
def test_corrupt_parent_rejected(parent, fault, monkeypatch):
    rel = "results/labels25/config.json"
    if fault == "nonaccepted":
        rel = "EFFICIENCY_AUDIT.json"
    if fault.startswith("stream_"):
        rel = "results/labels25/streams/epoch_01.json"
    obj = json.loads((parent / rel).read_text())
    if fault == "hash": obj["unexpected"] = True
    elif fault == "nonaccepted": obj["status"] = "submitted"
    elif fault == "pretrained": obj["pretrained"] = True
    elif fault == "overlap": obj["validation_ids"][0] = obj["train_ids"][0]
    elif fault == "epochs": obj["epochs"] = 11
    elif fault == "runtime_missing": obj["environment"] = {}
    elif fault == "stream_count": obj.pop()
    elif fault == "stream_membership": obj[0]["identities"][0][0] = "test_0"
    digest = write(parent / rel, obj)
    if fault != "hash":
        monkeypatch.setitem(binding.BOUND_FILES, rel, digest)
    if fault == "stream_membership":
        hrel = "results/labels25/history.json"
        hist = json.loads((parent / hrel).read_text())
        hist[0]["stream_sha256"] = binding.json_sha(obj)
        monkeypatch.setitem(binding.BOUND_FILES, hrel, write(parent / hrel, hist))
    with pytest.raises(RuntimeError):
        binding.load_parent_binding(parent)


def test_symlink_and_missing_file_rejected(parent, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    with pytest.raises(RuntimeError): binding.load_parent_binding(alias)
    report = parent / "EFFICIENCY_AUDIT.json"
    moved = tmp_path / "moved.json"
    report.rename(moved)
    with pytest.raises(RuntimeError): binding.load_parent_binding(parent)
    report.symlink_to(moved)
    with pytest.raises(RuntimeError): binding.load_parent_binding(parent)


@pytest.mark.parametrize("field", ["environment", "compute"])
def test_runtime_drift_rejected(parent, field):
    result = binding.load_parent_binding(parent)
    runtime = {key: dict(result["config"][key]) for key in ("environment", "compute")}
    runtime[field]["unexpected_override"] = True
    with pytest.raises(RuntimeError): binding.verify_parent_runtime(result, **runtime)

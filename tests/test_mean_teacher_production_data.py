"""Production mount composition only; synthetic files, no Modal/W&B/GPU."""
import copy
from pathlib import Path

import pytest

from campaigns.elva_20261127 import mean_teacher_production_data as q


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    inp = (tmp_path / "volumes" / q.INPUT_VOLUME_ID).resolve()
    own = (tmp_path / "volumes" / q.OUTPUT_VOLUME_ID).resolve()
    inp.mkdir(parents=True)
    own.mkdir(parents=True)
    (inp / "cache256").mkdir()
    for attr, path in (("CANONICAL_DATA", inp), ("CANONICAL_RUNS", own)):
        monkeypatch.setattr(q, attr, path)
    for attr, target, leaf in (("LOGICAL_DATA", inp, "data"), ("LOGICAL_RUNS", own, "runs")):
        logical = tmp_path / leaf
        logical.symlink_to(target, target_is_directory=True)
        monkeypatch.setattr(q, attr, logical)
    for rel in set(q.data.ACCEPTED_FILE_SHA256) | set(q.parent.BOUND_FILES):
        path = own / q.EVIDENCE_RELATIVE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic path fixture; never decoded")
    inventory = own / q.INVENTORY_RELATIVE
    inventory.parent.mkdir(parents=True, exist_ok=True)
    inventory.write_bytes(b"synthetic")
    return inp, own


def test_fixed_production_names_and_no_launch_interface():
    assert q.INPUT_VOLUME_ID == "vo-1IlimGZlMdtEohNPW4b0Af"
    assert q.OUTPUT_VOLUME_ID == "vo-8YwJhQf3TIVnwSXuB37IAH"
    assert q.LOGICAL_DATA == Path("/data") and q.LOGICAL_RUNS == Path("/runs")
    assert not hasattr(q, "launch")


def test_bound_mounts_and_artifact_paths(mounted):
    inp, own = mounted
    roots = q.verified_production_roots()
    assert roots["cache"] == inp / "cache256"
    assert roots["evidence"] == own / q.EVIDENCE_RELATIVE
    assert roots["inventory"] == own / q.INVENTORY_RELATIVE
    assert all(v["requested_resolves_to_canonical"] for v in roots["mount_proof"].values())


@pytest.mark.parametrize("which", ["input", "output"])
def test_wrong_volume_refused_before_loader(mounted, tmp_path, monkeypatch, which):
    logical = q.LOGICAL_DATA if which == "input" else q.LOGICAL_RUNS
    logical.unlink()  # Temporary fixture symlink only.
    wrong = tmp_path / "other_volume"
    wrong.mkdir()
    logical.symlink_to(wrong, target_is_directory=True)
    monkeypatch.setattr(q.data, "mean_teacher_data_preflight", lambda *a, **k: pytest.fail("decoded pixels"))
    with pytest.raises(RuntimeError, match="independently approved"):
        q.prepare_production_data(environment={}, compute={})


@pytest.mark.parametrize("target", ["cache", "campaign", "evidence", "results", "streams", "inventory"])
def test_child_aliases_fail_closed(mounted, target):
    inp, own = mounted
    paths = {"cache": inp / "cache256", "campaign": own / "elva_campaign_20261127",
             "evidence": own / q.EVIDENCE_RELATIVE,
             "results": own / q.EVIDENCE_RELATIVE / "results",
             "streams": own / q.EVIDENCE_RELATIVE / "results/labels25/streams",
             "inventory": own / q.INVENTORY_RELATIVE}
    path = paths[target]
    moved = path.with_name(path.name + "_actual")
    path.rename(moved)
    path.symlink_to(moved, target_is_directory=moved.is_dir())
    with pytest.raises(RuntimeError, match="symlink"):
        q.verified_production_roots()


def test_parent_and_runtime_checked_before_decode(mounted, monkeypatch):
    order = []
    config = {"environment": {"machine": "expected"}, "compute": {"gpu": "expected"}}
    binding = {"status": "accepted_parent_metadata_bound_not_launch_approval",
               "config": config, "initialization_sha256": "fixture"}
    def parent(root):
        order.append("parent")
        return copy.deepcopy(binding)
    def load(*args, **kwargs):
        order.append("decode")
        assert kwargs["bindings"] is q.data.PRODUCTION_BINDINGS
        return {"config": copy.deepcopy(config), "provenance": {"model_tensor_sha256": "fixture"}}
    monkeypatch.setattr(q.parent, "load_parent_binding", parent)
    monkeypatch.setattr(q.data, "mean_teacher_data_preflight", load)
    with pytest.raises(RuntimeError, match="environment mismatch"):
        q.prepare_production_data(environment={}, compute=config["compute"])
    assert order == ["parent"]
    order.clear()
    result = q.prepare_production_data(environment=config["environment"], compute=config["compute"])
    assert order == ["parent", "decode"] and result["launch_approval"] is False


def test_data_and_parent_config_disagreement_rejected(mounted, monkeypatch):
    config = {"environment": {"x": 1}, "compute": {"x": 2}}
    monkeypatch.setattr(q.parent, "load_parent_binding", lambda _: {
        "status": "accepted_parent_metadata_bound_not_launch_approval", "config": config,
        "initialization_sha256": "fixture"})
    monkeypatch.setattr(q.data, "mean_teacher_data_preflight", lambda *a, **k: {
        "config": {**config, "drift": True}, "provenance": {"model_tensor_sha256": "fixture"}})
    with pytest.raises(RuntimeError, match="configuration changed"):
        q.prepare_production_data(environment=config["environment"], compute=config["compute"])

"""The post-run audit must fail closed before any artifact acceptance."""
import json
import pytest

from campaigns.elva_20261127 import audit_paired as audit


def fixture_root(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    root = tmp_path / "remote" / audit.PILOT / "results"
    root.mkdir(parents=True)
    (tmp_path / f"{audit.PILOT}_launch.json").write_text("{}")
    return root


def put(root, name, value):
    (root / name).write_text(json.dumps(value))


def valid_gate():
    return {"status": "passed", "batches": 291, "rows": [{}] * 291,
            "environment": {"capability_override": "default",
                            "cpu_capability": "NO AVX", "machine": "x86_64"}}


def test_missing_pilot_completion_refused(tmp_path, monkeypatch):
    fixture_root(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError):
        audit.audit()
    assert not list(tmp_path.rglob("AUDIT_PASSED.json"))


def test_public_audit_always_requires_complete_pilot(monkeypatch):
    calls = []
    monkeypatch.setattr(audit, "_audit", lambda arms, **kw: calls.append((arms, kw)))
    audit.audit()
    assert calls == [(audit.ARMS, {"require_pilot_complete": True})]


def test_partial_inspection_is_explicit_and_single_arm(monkeypatch):
    calls = []
    monkeypatch.setattr(audit, "_audit", lambda arms, **kw: calls.append((arms, kw)))
    audit.inspect_completed_arm("anatomy")
    assert calls == [(("anatomy",), {"require_pilot_complete": False})]
    with pytest.raises(AssertionError, match="unknown paired arm"):
        audit.inspect_completed_arm("unknown")


def test_internal_full_audit_rejects_subset(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    put(root, "PILOT_COMPLETE.json", {"status": "complete"})
    with pytest.raises(AssertionError, match="all pre-specified arms"):
        audit._audit(("control",), require_pilot_complete=True)
    assert not list(tmp_path.rglob("AUDIT_PASSED.json"))


def test_incomplete_pilot_refused(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    put(root, "PILOT_COMPLETE.json", {"status": "running"})
    with pytest.raises(AssertionError, match="pilot incomplete"):
        audit.audit()
    assert not list(tmp_path.rglob("AUDIT_PASSED.json"))


@pytest.mark.parametrize("fault", ["short_rows", "wrong_dispatch", "wrong_machine"])
def test_gate_cannot_be_waived(tmp_path, monkeypatch, fault):
    root = fixture_root(tmp_path, monkeypatch)
    put(root, "PILOT_COMPLETE.json", {"status": "complete"})
    gate = valid_gate()
    if fault == "short_rows":
        gate["rows"].pop()
    elif fault == "wrong_dispatch":
        gate["environment"]["cpu_capability"] = "AVX2"
    else:
        gate["environment"]["machine"] = "arm64"
    put(root, "CPU_STREAM_GATE.json", gate)
    with pytest.raises(AssertionError, match="CPU (gate incomplete|dispatch contract)"):
        audit.audit()
    assert not list(tmp_path.rglob("AUDIT_PASSED.json"))


def test_split_overlap_refused(tmp_path, monkeypatch):
    root = fixture_root(tmp_path, monkeypatch)
    put(root, "PILOT_COMPLETE.json", {"status": "complete"})
    put(root, "CPU_STREAM_GATE.json", valid_gate())
    put(root, "split_ids.json", {"train": list(range(204)),
                                "validation": list(range(36)),
                                "test_not_loaded": list(range(240, 300))})
    with pytest.raises(AssertionError, match="split overlap"):
        audit.audit()
    assert not list(tmp_path.rglob("AUDIT_PASSED.json"))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "test_patient", "wrong_split"])
def test_inventory_requires_exact_coverage(fault):
    split = {"train": ["t1", "t2"], "validation": ["v1"], "test_not_loaded": ["held"]}
    rows = [{"split": name, "patient": p} for name in ("train", "validation") for p in split[name]]
    audit.check_inventory_coverage({"files": rows}, split)
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(dict(rows[0]))
    elif fault == "test_patient":
        rows[-1]["patient"] = "held"
    else:
        rows[-1]["split"] = "train"
    with pytest.raises(AssertionError, match="exactly once"):
        audit.check_inventory_coverage({"files": rows}, split)


@pytest.mark.parametrize("field,value", [("slices", 3), ("auxiliary_weight", 0),
    ("lr", .01), ("frozen_bn_running_stats", False), ("bn_affine_trainable", False),
    ("sampling", "patient_uniform"), ("test_pixels_loaded", 1)])
def test_anatomy_protocol_cannot_drift(field, value):
    cfg = {"pilot": audit.PILOT, "arm": "anatomy", "fold": 0, "seed": 0,
           "slices": 1, "auxiliary_weight": .2, "lr": 1e-4, "weight_decay": 1e-4,
           "additional_epochs": 12, "steps_per_epoch": 291, "batch_size": 16,
           "threshold": .5, "frozen_bn_running_stats": True, "bn_affine_trainable": True,
           "sampling": "slice_uniform_replacement", "test_pixels_loaded": 0,
           "compute": {"cudnn_deterministic": True, "cudnn_benchmark": False}}
    audit.check_arm_protocol(cfg, "anatomy")
    cfg[field] = value
    with pytest.raises(AssertionError, match="pre-specified protocol"):
        audit.check_arm_protocol(cfg, "anatomy")

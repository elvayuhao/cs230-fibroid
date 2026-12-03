"""Non-patient fixtures: do not mix protocols or invent unavailable images."""
import json
import hashlib
from pathlib import Path

from campaigns.elva_20261127 import build_dashboard as builder


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def build(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "OUT", tmp_path)
    monkeypatch.setattr(builder, "DIST", tmp_path / "dashboard/dist")
    builder.main()
    text = (tmp_path / "dashboard/dist/data.js").read_text()
    return json.loads(text.removeprefix("window.CAMPAIGN=").removesuffix(";\n"))


def test_old_and_repaired_anatomy_kept_separate(tmp_path, monkeypatch):
    old = tmp_path / "remote/anatomy_context_v1/anatomy"
    new = tmp_path / "remote/paired_repair_v2/results/anatomy"
    write(old / "COMPLETE.json", {"status": "complete"})
    write(old.parent / "AUDIT_BLOCKED.json", {"status": "blocked"})
    write(old / "history.json", [{"epoch": 12, "val/dice": .48}])
    write(new / "history.json", [{"epoch": 1, "val/dice": .51}])
    data = build(tmp_path, monkeypatch)
    a = next(x for x in data["experiments"] if x["arm"] == "anatomy")
    b = next(x for x in data["repaired"] if x["arm"] == "anatomy")
    assert a["status"] == "complete; comparison blocked"
    assert b["status"] == "running/exporting"
    assert a["history"][0]["val/dice"] == .48 and b["history"][0]["val/dice"] == .51
    assert "anatomy_context_v1" in a["prefix"] and "paired_repair_v2/results" in b["prefix"]


def test_missing_qualitative_image_is_not_exposed(tmp_path, monkeypatch):
    root = tmp_path / "remote/paired_repair_v2/results/control"
    write(root / "COMPLETE.json", {"status": "complete"})
    write(root / "qualitative_best.json", {"rows": [{"image": "absent.jpg"}]})
    data = build(tmp_path, monkeypatch)
    control = data["repaired"][0]
    assert control["complete"] and control["status"] == "complete; audit pending"
    assert control["qualitative"]["best"] == {}


def test_repair_audit_never_leaks_into_legacy_comparisons(tmp_path, monkeypatch):
    write(tmp_path / "remote/paired_repair_v2/AUDIT_PASSED.json", {"status": "passed", "paired": []})
    write(tmp_path / "remote/paired_repair_v2/results/control/COMPLETE.json", {"status": "complete"})
    data = build(tmp_path, monkeypatch)
    assert data["repair_audit"]["status"] == "passed" and data["audits"] == []
    assert data["repaired"][0]["status"] == "complete; independently audited"


def test_failed_arm_not_reported_running(tmp_path, monkeypatch):
    write(tmp_path / "remote/paired_repair_v2/results/control/FAILED.json", {"error": "fixture failure"})
    write(tmp_path / "remote/paired_repair_v2/FAILED.json", {"error": "fixture failure"})
    write(tmp_path / "paired_repair_v2_launch.json", {"app_id": "fixture"})
    data = build(tmp_path, monkeypatch)
    assert data["repaired"][0]["status"] == "failed; outputs retained"
    assert data["repaired"][1]["status"] == "stopped; pilot failed"
    assert next(x for x in data["queue"] if x["id"] == "paired")["status"] == "failed; evidence preserved"


def test_efficiency_publication_requires_accepted_bound_audit(tmp_path,monkeypatch):
    root=tmp_path/'remote/efficiency_random_v1'
    audit=root/'EFFICIENCY_AUDIT.json'
    write(audit,{'status':'efficiency_artifacts_passed','execution':'efficiency_random_v1'})
    receipt={'status':'finished','audit_sha256':hashlib.sha256(audit.read_bytes()).hexdigest(),
             'url':'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/fixture'}
    write(root/'publication.json',receipt)
    (root/'audited_learning_curves.png').write_bytes(b'fixture')
    data=build(tmp_path,monkeypatch)
    assert data['efficiency_publication']==receipt and data['efficiency_chart'].endswith('audited_learning_curves.png')
    for change in ({'status':'starting'},{'audit_sha256':'wrong'},{'url':'https://example.invalid'}):
        write(root/'publication.json',{**receipt,**change})
        data=build(tmp_path,monkeypatch)
        assert data['efficiency_publication']=={} and data['efficiency_chart'] is None


def test_overview_includes_efficiency_arms_without_counting_reference_twice():
    js=(builder.HERE/'dashboard/app.js').read_text()
    overview=js.split('function overview()',1)[1].split('const categories=',1)[0]
    assert '...(D.efficiency_runs??[])' in overview
    assert '(D.recovery??[]).filter(x=>!x.reference_only)' in overview

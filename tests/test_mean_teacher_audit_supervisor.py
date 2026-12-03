"""Independent completed-artifact provenance checks; synthetic data only."""
import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_artifact_audit as audit


def _fixture_module():
    spec = importlib.util.spec_from_file_location(
        "mt_artifact_fixture", Path(__file__).with_name("test_mean_teacher_artifact_audit.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def completed_pair(tmp_path_factory):
    fixture = _fixture_module()
    train, val, unused, initial, expected = fixture._fixture(nonzero_consistency=True)
    control, treatment, expected = fixture._train_pair(
        tmp_path_factory.mktemp("mt_supervisor"), train, val, unused, initial, expected)
    return dict(control=control, treatment=treatment, expected=expected,
                train=train, val=val, unused=unused, initial=initial)


@pytest.mark.parametrize("corruption", [
    "final_file_sha", "final_student_digest", "final_teacher_digest",
    "epoch_zero_sha", "history_row_sha", "checkpoint_artifact_digests",
    "optimizer_betas",
])
def test_declared_provenance_cannot_disagree(completed_pair, tmp_path, corruption):
    pair = completed_pair
    control = tmp_path / "supervised_control"
    treatment = tmp_path / "mean_teacher"
    shutil.copytree(pair["control"], control)
    shutil.copytree(pair["treatment"], treatment)
    manifest_path = treatment / "resume_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    final_key = str(pair["expected"]["mean_teacher_config"]["epochs"])
    if corruption == "final_file_sha":
        manifest["epochs"][final_key]["last_file_sha256"] = "0" * 64
    elif corruption == "final_student_digest":
        manifest["epochs"][final_key]["last_student_digest"] = "0" * 64
    elif corruption == "final_teacher_digest":
        manifest["epochs"][final_key]["last_teacher_digest"] = "0" * 64
    elif corruption == "epoch_zero_sha":
        manifest["epoch_zero_sha256"] = "0" * 64
    elif corruption == "history_row_sha":
        manifest["epochs"]["1"]["history_row_sha256"] = "0" * 64
    else:
        checkpoint_path = treatment / "last.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if corruption == "checkpoint_artifact_digests":
            checkpoint["artifact_digests"] = {"history_sha256": "0" * 64}
        else:
            checkpoint["optimizer"]["param_groups"][0]["betas"] = (0.1, 0.2)
        torch.save(checkpoint, checkpoint_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(audit.AuditError):
        audit.audit_mean_teacher_study(
            control_root=control, mean_teacher_root=treatment,
            expected=copy.deepcopy(pair["expected"]), train_cases=pair["train"],
            val_cases=pair["val"], unlabeled_cases=pair["unused"],
            initial_state=pair["initial"])

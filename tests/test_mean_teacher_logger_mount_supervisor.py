"""Independent mount/output-lifecycle regression tests; mocked SDK, no network."""
import importlib.util
from pathlib import Path

import pytest

from campaigns.elva_20261127 import mean_teacher_wandb as logger


def _fixtures():
    spec = importlib.util.spec_from_file_location(
        "mt_logger_fixtures", Path(__file__).with_name("test_mean_teacher_wandb.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = _fixtures()
sdk = fixture.sdk


@pytest.mark.parametrize("arm", ["supervised_control", "mean_teacher"])
@pytest.mark.parametrize("form", ["logical", "canonical"])
def test_real_sink_both_forms_export_both_phases(tmp_path, monkeypatch, sdk, arm, form):
    logical, canonical = fixture.make_mounted_roots(
        tmp_path, monkeypatch, arms=(arm,))
    cfg = fixture.production_cfg(arm)
    out = (logical if form == "logical" else canonical) / arm
    payload = fixture.exports(out, cfg)
    sink = logger.PrivateSink(out, cfg)
    sink.finish(out, *payload)
    assert len(sdk.images) == 2 * len(cfg["validation_ids"])
    assert (canonical / arm / "wandb.json").is_file()
    assert sink.closed and sdk.run.finishes == [{}]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_every_intermediate_child_symlink_fails_before_query(
        tmp_path, monkeypatch, sdk, level):
    logical, canonical = fixture.make_mounted_roots(tmp_path, monkeypatch)
    cfg = fixture.production_cfg()
    path = logger.APPROVED_CANONICAL_RUNS_ROOT.joinpath(
        *logger.OUTPUT_RELATIVE.parts[:level])
    moved = path.with_name(path.name + "_physical")
    path.rename(moved)
    path.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        logger.PrivateSink(logical / cfg["arm"], cfg)
    assert sdk.queries == [] and sdk.init_calls == []
    assert not any(tmp_path.rglob("wandb_starting.json"))


def test_finish_refuses_unreviewed_alias_before_any_new_query(tmp_path, monkeypatch, sdk):
    logical, canonical = fixture.make_mounted_roots(tmp_path, monkeypatch)
    cfg = fixture.production_cfg()
    out = logical / cfg["arm"]
    payload = fixture.exports(out, cfg)
    sink = logger.PrivateSink(out, cfg)
    alias = tmp_path / "unreviewed_arm_alias"
    alias.symlink_to(canonical / cfg["arm"], target_is_directory=True)
    queries = len(sdk.queries)
    with pytest.raises(ValueError):
        sink.finish(alias, *payload)
    assert len(sdk.queries) == queries and not sdk.images


def test_finish_canonical_form_rechecks_logical_mount(tmp_path, monkeypatch, sdk):
    logical, canonical = fixture.make_mounted_roots(tmp_path, monkeypatch)
    cfg = fixture.production_cfg()
    out = canonical / cfg["arm"]
    payload = fixture.exports(out, cfg)
    sink = logger.PrivateSink(out, cfg)
    logical_root = logger.REVIEWED_LOGICAL_RUNS_ROOT
    logical_root.unlink()  # Synthetic temporary symlink only.
    wrong = tmp_path / "wrong_volume"
    wrong.mkdir()
    logical_root.symlink_to(wrong, target_is_directory=True)
    queries = len(sdk.queries)
    with pytest.raises(ValueError):
        sink.finish(out, *payload)
    assert len(sdk.queries) == queries and not sdk.images


def test_output_only_override_never_bypasses_missing_approved_mount(tmp_path, monkeypatch, sdk):
    root = tmp_path / "unreviewed_output"
    cfg = fixture.production_cfg()
    (root / cfg["arm"]).mkdir(parents=True)
    monkeypatch.setattr(logger, "OUTPUT_ROOT", root)
    with pytest.raises(ValueError):
        logger.PrivateSink(root / cfg["arm"], cfg)
    assert sdk.init_calls == [] and sdk.queries == []
    assert not (root / cfg["arm"] / "wandb_starting.json").exists()

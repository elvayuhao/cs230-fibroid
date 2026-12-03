"""Main-owned independent offline launcher regressions; no SDK/MRI/live ledger."""
from pathlib import Path
import ast
import json
import os
import subprocess
import sys

import pytest

from campaigns.elva_20261127 import launch_dropout as launch
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from tests.test_launch_dropout import (
    stage_compact_checkout, make_review, fitting_ledger, proposal,
)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'campaigns/elva_20261127/run_outputs'


@pytest.fixture
def case(tmp_path):
    checkout = stage_compact_checkout(tmp_path / 'checkout')
    return dict(
        checkout_root=checkout, stage_root=tmp_path / 'stage',
        archive_path=tmp_path / 'candidate.tar.gz',
        manifest_path=tmp_path / 'PREPARATION_ONLY.json',
        smoke_supervisor_path=OUT / 'dropout_smoke_v1_supervisor_review.json',
        smoke_complete_path=OUT / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json',
        check_git=False, require_free_space=False,
    )


@pytest.mark.parametrize('target', ['stage_root', 'archive_path', 'manifest_path'])
def test_ancestor_alias_rejected_before_writes(case, tmp_path, target):
    physical = tmp_path / 'physical'; physical.mkdir()
    alias = tmp_path / 'alias'; alias.symlink_to(physical, target_is_directory=True)
    case[target] = alias / Path(case[target]).name
    with pytest.raises(ValueError):
        launch.prepare_offline(**case)
    assert not list(physical.iterdir()), 'Alias was rejected only after writing through it'


def test_evidence_ancestor_alias_refused(case, tmp_path):
    physical = tmp_path / 'physical'; (physical / 'nested').mkdir(parents=True)
    (physical / 'nested/evidence.json').write_bytes(case['smoke_supervisor_path'].read_bytes())
    alias = tmp_path / 'alias'; alias.symlink_to(physical, target_is_directory=True)
    case['smoke_supervisor_path'] = alias / 'nested/evidence.json'
    with pytest.raises(ValueError):
        launch.prepare_offline(**case)
    assert not case['stage_root'].exists()


def test_source_root_alias_not_silently_resolved(case, tmp_path):
    alias = tmp_path / 'alias'; alias.symlink_to(case['checkout_root'], target_is_directory=True)
    case['checkout_root'] = alias
    with pytest.raises(ValueError):
        launch.prepare_offline(**case)
    assert not case['stage_root'].exists()


@pytest.mark.parametrize('fault', ['source', 'evidence', 'fibroid', 'extra'])
def test_archive_rebinds_actual_stage_before_manifest(case, monkeypatch, fault):
    original = launch.build_immutable_archive
    mutated = False
    def mutate_then_archive(stage, archive, *args, **kwargs):
        nonlocal mutated
        if mutated:
            return original(stage, archive, *args, **kwargs)
        mutated = True
        stage = Path(stage)
        if fault == 'source':
            victim = stage / c.FILES[0]
        elif fault == 'evidence':
            victim = next(stage.rglob('SMOKE_COMPLETE.json'))
        elif fault == 'fibroid':
            victim = next((stage / 'fibroid').glob('*.py'))
        else:
            victim = stage / 'unreviewed.py'
        victim.write_bytes((victim.read_bytes() if victim.exists() else b'') + b'\n# drift\n')
        return original(stage, archive, *args, **kwargs)
    monkeypatch.setattr(launch, 'build_immutable_archive', mutate_then_archive)
    with pytest.raises(ValueError):
        launch.prepare_offline(**case)
    assert not case['manifest_path'].exists()


def test_stage_contains_wrapper_local_build_evidence(case):
    result = launch.prepare_offline(**case)
    stage = Path(result['stage']['stage_root'])
    # Actual wrapper's local image declaration reads these two fixed paths.
    expected = {
        'campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json': c.SMOKE_SUPERVISOR_SHA,
        'campaigns/elva_20261127/run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json': c.SMOKE_COMPLETE_SHA,
    }
    for rel, digest in expected.items():
        assert (stage / rel).is_file(), f'Actual wrapper local build missing {rel}'
        assert launch.file_sha(stage / rel) == digest


def test_cli_has_no_caller_selected_checkout_or_output_overrides(monkeypatch):
    called = []
    def record(**kw):
        called.append(kw)
        raise ValueError('Main sentinel: preparation reached before CLI identity guard')
    monkeypatch.setattr(launch, 'prepare_offline', record)
    with pytest.raises((SystemExit, ValueError)):
        launch.main(['prepare', '--checkout-root', '/synthetic-other-checkout'])
    assert not called, 'CLI bypassed fixed own checkout before calling preparation'


def test_size_rejection_happens_before_any_copy(case):
    case['max_bytes'] = 1
    with pytest.raises(ValueError):
        launch.prepare_offline(**case)
    assert not case['stage_root'].exists(), 'Disk bound checked after bytes already copied'


def test_no_vacuous_assertions_in_own_tests():
    source = (REPO / 'tests/test_launch_dropout.py').read_text()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assert):
            assert not (isinstance(node.test, ast.BoolOp)
                        and isinstance(node.test.op, ast.Or)
                        and any(isinstance(v, ast.Constant) and v.value is True
                                for v in node.test.values))


def test_prelaunch_missing_freshness_evidence_is_not_accepted(case, tmp_path, monkeypatch):
    result = launch.prepare_offline(**case)
    info = result['stage']; archive = result['archive']
    review = make_review(info['source_files'], info['packaging_source_files'],
                         info['packaging_helper_sha256'],
                         archive_sha=archive['immutable_archive_sha256'])
    campaign = tmp_path / 'campaign'; campaign.mkdir()
    monkeypatch.delitem(sys.modules, 'modal', raising=False)
    with pytest.raises((ValueError, TypeError)):
        launch.prelaunch_validation(
            review=review, source_files=info['source_files'],
            packaging_source_files=info['packaging_source_files'],
            packaging_helper_sha256=info['packaging_helper_sha256'],
            ledger=fitting_ledger(), apps=[], campaign_root=campaign,
            source_root=case['stage_root'], proposal=proposal(), tests=526,
            junit_sha='b'*64, archive_sha=archive['immutable_archive_sha256'],
            source_review_sha='c'*64)
    assert not list(campaign.iterdir())


def test_real_prepared_stage_supports_actual_local_wrapper_declaration(tmp_path):
    """Import actual copied wrapper with an inert fake SDK, not a cloud build."""
    result = launch.prepare_offline(
        checkout_root=REPO, stage_root=tmp_path / 'real-stage',
        archive_path=tmp_path / 'real.tar.gz',
        manifest_path=tmp_path / 'PREPARATION_ONLY.json',
        check_git=False, require_free_space=False)
    stage = Path(result['stage']['stage_root'])
    script = r'''
import importlib, pathlib, sys, types
stage = pathlib.Path(sys.argv[1]).resolve()
repo = pathlib.Path(sys.argv[2]).resolve()
sys.path = [str(stage)] + [p for p in sys.path if p and pathlib.Path(p).resolve() != repo]
added = []
class Surface:
    def __init__(self, *a, **k): pass
    def function(self, **k): return lambda f: f
    def local_entrypoint(self, **k): return lambda f: f
    @classmethod
    def from_name(cls, *a, **k): return cls()
    @classmethod
    def debian_slim(cls, *a, **k): return cls()
    def pip_install(self, *a, **k): return self
    def env(self, *a, **k): return self
    def with_mount_options(self, *a, **k): return self
    def add_local_file(self, source, destination):
        path = pathlib.Path(source)
        assert path.is_file() and path.resolve().is_relative_to(stage), path
        added.append((path, destination))
        return self
fake = types.ModuleType('modal')
fake.App = fake.Image = fake.Volume = fake.Secret = Surface
fake.is_local = lambda: True
sys.modules['modal'] = fake
wrapper = importlib.import_module('campaigns.elva_20261127.modal_dropout')
wrapper.verify_local_resource_evidence_bytes()
jsons = [path for path, _ in added if path.suffix == '.json']
assert len(jsons) == 2, jsons
for name, module in tuple(sys.modules.items()):
    if name.startswith(('campaigns.elva_20261127.', 'fibroid.')):
        assert pathlib.Path(module.__file__).resolve().is_relative_to(stage), name
print('ACTUAL_LOCAL_WRAPPER_DECLARATION_WITH_FAKE_SDK_OK')
'''
    cwd = tmp_path / 'cwd'; cwd.mkdir()
    proc = subprocess.run([sys.executable, '-B', '-c', script, str(stage), str(REPO)],
                          cwd=cwd, env={**os.environ, 'PYTHONPATH': str(stage)},
                          capture_output=True, text=True, timeout=45)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'ACTUAL_LOCAL_WRAPPER_DECLARATION_WITH_FAKE_SDK_OK' in proc.stdout


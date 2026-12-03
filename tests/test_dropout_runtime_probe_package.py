"""Local source packaging and metadata only; no provider, MRI or optimizer."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from campaigns.elva_20261127 import dropout_runtime_probe_package as p


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / 'candidate'
    p.prepare(root)
    return root


def test_real_exact_package_roundtrip_and_determinism(candidate, tmp_path):
    other = tmp_path / 'other'
    result = p.prepare(other)
    assert p.verify(candidate) == result
    assert len(p.FILES) == 44
    assert sum(n.startswith('fibroid/') for n in p.FILES) == 32
    assert sum(n.startswith('campaigns/') for n in p.FILES) == 12
    assert (candidate / p.ARCHIVE).read_bytes() == (other / p.ARCHIVE).read_bytes()
    assert result['status'] == 'PREPARATION_ONLY'
    assert all(result[k] is False for k in ('new_cloud_observation', 'production_repair',
        'launch_approval', 'paid_job_submitted', 'parent_metadata_included', 'pixels_included'))
    campaign = [n for n in p.FILES if n.startswith('campaigns/')]
    assert not any('modal_' in n or 'launch_' in n or 'budget_' in n for n in campaign)
    legacy = [n for n in p.FILES if n.startswith('fibroid/modal_')]
    assert sorted(legacy) == sorted(p.LEGACY_PROVIDER_FILES)
    assert result['legacy_provider_sources_retained_for_frozen_digest'] == list(p.LEGACY_PROVIDER_FILES)
    assert result['legacy_provider_imports_permitted'] is False


@pytest.mark.parametrize('kind', ['missing', 'changed', 'extra', 'file_alias',
    'ancestor_alias', 'dangling_alias', 'archive', 'manifest', 'outer_extra', 'empty_directory'])
def test_real_tampering_rejected_without_cleanup(candidate, tmp_path, kind):
    target = candidate / 'source/campaigns/elva_20261127/audit_pilot.py'
    if kind == 'missing':
        target.rename(target.with_suffix('.saved'))
    elif kind == 'changed':
        target.write_bytes(target.read_bytes() + b'\n# diagnostic mutation\n')
    elif kind == 'extra':
        (candidate / 'source/unreviewed.py').write_text('x = 1')
    elif kind == 'file_alias':
        saved = tmp_path / 'saved.py'
        target.rename(saved)
        target.symlink_to(saved)
    elif kind == 'ancestor_alias':
        target = candidate / 'source/campaigns/elva_20261127'
        saved = tmp_path / 'saved_campaign'
        target.rename(saved)
        target.symlink_to(saved, target_is_directory=True)
    elif kind == 'dangling_alias':
        (candidate / 'source/alias.py').symlink_to(tmp_path / 'absent')
    elif kind == 'archive':
        target = candidate / p.ARCHIVE
        target.write_bytes(target.read_bytes() + b'extra bytes')
    elif kind == 'manifest':
        target = candidate / p.MANIFEST
        obj = json.loads(target.read_text())
        obj['launch_approval'] = True
        target.write_text(json.dumps(obj))
    elif kind == 'empty_directory':
        (candidate / 'source/unreviewed_directory').mkdir()
    else:
        (candidate / 'UNREVIEWED.json').write_text('{}')
    with pytest.raises(ValueError):
        p.verify(candidate)
    assert candidate.exists()  # diagnostic evidence is retained


def test_no_overwrite(candidate):
    before = (candidate / p.ARCHIVE).read_bytes()
    with pytest.raises(ValueError, match='Fresh'):
        p.prepare(candidate)
    assert (candidate / p.ARCHIVE).read_bytes() == before


def test_parent_alias_and_outside_campaign_refused(tmp_path):
    alias = tmp_path / 'alias'
    real = tmp_path / 'real'
    real.mkdir()
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match='alias'):
        p.prepare(alias / 'child')
    with pytest.raises(ValueError, match='Own campaign'):
        p.prepare(p.REPO / 'not_created_probe_package')
    assert not (real / 'child').exists()
    assert not (p.REPO / 'not_created_probe_package').exists()


def test_low_disk_refuses_before_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(p.shutil, 'disk_usage', lambda _: SimpleNamespace(free=p.MIN_FREE_BYTES))
    with pytest.raises(ValueError, match='five GiB'):
        p.prepare(tmp_path / 'low_disk')
    assert not (tmp_path / 'low_disk').exists()


def test_io_failure_keeps_partial_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(p.os, 'fsync', lambda _: (_ for _ in ()).throw(OSError('durability failure')))
    with pytest.raises(OSError, match='durability failure'):
        p.prepare(tmp_path / 'io_failure')
    assert (tmp_path / 'io_failure').is_dir()


def test_source_change_mid_package_refuses(candidate, tmp_path, monkeypatch):
    original = p.snapshot
    count = 0
    def changed(root, **kwargs):
        nonlocal count
        result = original(root, **kwargs)
        count += 1
        if count == 2:
            result = dict(result)
            result[next(iter(result))] += b'changed'
        return result
    monkeypatch.setattr(p, 'snapshot', changed)
    with pytest.raises(ValueError, match='changed during packaging'):
        p.prepare(tmp_path / 'late_change')
    assert (tmp_path / 'late_change').is_dir()


def test_fresh_staged_runtime_metadata_and_strict_guard_without_modal(candidate, tmp_path):
    code = r'''
import importlib.abc, json, sys
from pathlib import Path
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'modal' or fullname.startswith('modal.'):
            raise AssertionError('Provider SDK imported')
sys.meta_path.insert(0, NoModal())
sys.dont_write_bytecode = True
stage = Path(sys.argv[1]); sys.path.insert(0, str(stage))
from campaigns.elva_20261127 import dropout_runtime_evidence as r
for name, obj in tuple(sys.modules.items()):
    origin = getattr(obj, '__file__', None)
    if origin and (name.startswith('campaigns.elva_20261127.') or name == 'fibroid' or name.startswith('fibroid.')):
        assert Path(origin).resolve().is_relative_to(stage), (name, origin)
assert len(r._source_snapshot()) == 7
assert not any(n == 'modal' or n.startswith('modal.') for n in sys.modules)
assert not any(n.startswith('fibroid.modal_') for n in sys.modules)
def prohibited(*args, **kwargs):
    raise AssertionError('Pixels, weights, model or training invoked')
r.data.torch.load = prohibited
r.runner.np.load = prohibited
r.runner.UNet = prohibited
r.runner.run_dropout_pair = prohibited
r.pipeline.run_production_pipeline = prohibited
r.parent.load_production_data = prohibited
r.data.prepare_production_data = prohibited
env, compute = r.pipeline.measure_runtime()  # real local CPU metadata only
assert compute['gpu'] is None
expected = json.loads(json.dumps({'environment': env, 'compute': compute}))
expected['compute']['gpu'] = 'SYNTHETIC-EXPECTED-GPU-NOT-CLOUD'
r.data.verified_roots = lambda: {'parent': Path('/SYNTHETIC-NONEXISTENT-PARENT')}
r.parent.load_parent_binding = lambda _: {'config': expected}
try:
    r.record_runtime_observation(Path(sys.argv[2]))
except ValueError as e:
    assert str(e) == 'Archived compute mismatch', str(e)
else:
    raise AssertionError('Strict original guard did not fail')
packet = json.loads((Path(sys.argv[2]) / r.REPORT).read_text())
assert packet['observed']['compute'] == compute
assert packet['observed_python_types']['environment']['torch'] == 'torch.torch_version.TorchVersion'
assert [v['field'] for v in packet['field_differences']['compute']] == ['gpu']
assert packet['launch_approval'] is False and packet['production_evidence_accepted'] is False
print(json.dumps({'staged_only': True, 'modal_imports': 0, 'strict_guard_raised': True, 'gpu': compute['gpu']}))
'''
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code,
        str(candidate / 'source'), str(tmp_path / 'cpu_synthetic_parent_observation')],
        cwd=tmp_path, text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == dict(staged_only=True, modal_imports=0,
                                            strict_guard_raised=True, gpu=None)
    p.verify(candidate)  # no pycache/extra sources were added by the real import


def test_missing_transitive_audit_import_reproduced(candidate, tmp_path):
    audit = candidate / 'source/campaigns/elva_20261127/audit_pilot.py'
    audit.rename(tmp_path / 'preserved_audit_pilot.py')
    code = "import sys; sys.path.insert(0,sys.argv[1]); from campaigns.elva_20261127 import dropout_runtime_evidence"
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(candidate / 'source')],
                            cwd=tmp_path, text=True, capture_output=True, timeout=45)
    assert result.returncode != 0
    assert 'audit_pilot' in result.stderr


@pytest.mark.parametrize('legacy', p.LEGACY_PROVIDER_FILES)
def test_legacy_provider_module_cannot_bypass_blocked_sdk(candidate, tmp_path, legacy):
    code = r'''
import importlib, importlib.abc, sys
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'modal' or fullname.startswith('modal.'):
            raise RuntimeError('Forbidden provider import')
sys.meta_path.insert(0, NoModal())
sys.path.insert(0, sys.argv[1])
try:
    importlib.import_module(sys.argv[2])
except RuntimeError as exc:
    assert str(exc) == 'Forbidden provider import', str(exc)
else:
    raise AssertionError('Legacy module constructed provider objects')
assert 'modal' not in sys.modules
print('legacy SDK entry refused')
'''
    module = legacy[:-3].replace('/', '.')
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code,
                             str(candidate / 'source'), module],
                            cwd=tmp_path, text=True, capture_output=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'legacy SDK entry refused'

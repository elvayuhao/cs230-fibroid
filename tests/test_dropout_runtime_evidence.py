"""Synthetic metadata and real local filesystem only; no provider/pixels/GPU."""
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_runtime_evidence as r


@pytest.fixture
def expected():
    return {'environment': {'machine': 'synthetic', 'torch_threads': 4},
            'compute': {'cudnn_deterministic': True, 'cudnn_benchmark': False,
                        'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
                        'gpu': 'SYNTHETIC-A10-NOT-CLOUD'}}


def read(root):
    return json.loads((root / r.REPORT).read_text())


def test_exact_match_has_honest_fixture_provenance(expected, tmp_path):
    root = tmp_path / 'new'
    receipt = r.record_synthetic_observation(root, expected=expected, observed=expected)
    raw = (root / r.REPORT).read_bytes()
    assert receipt['sha256'] == hashlib.sha256(raw).hexdigest()
    assert receipt['bytes'] == len(raw) < r.MAX_BYTES
    packet = read(root)
    assert packet == receipt['report'] and packet['synthetic_fixture']
    assert packet['field_differences'] == dict(environment=[], compute=[])
    for k in ('production_evidence_accepted', 'launch_approval', 'training_performed',
              'failed_v1_values_reconstructed'):
        assert packet[k] is False
    assert packet['pixels_read'] == packet['optimizer_updates'] == 0
    assert sorted(p.name for p in root.iterdir()) == [r.REPORT]


@pytest.mark.parametrize('key,value', [('cudnn_deterministic', False),
    ('cudnn_benchmark', True), ('cudnn_allow_tf32', False), ('matmul_allow_tf32', True),
    ('gpu', 'SYNTHETIC-A10G-NOT-CLOUD'), ('gpu', None)])
def test_each_compute_difference_is_saved_and_original_guard_still_fails(expected, tmp_path, key, value):
    observed = copy.deepcopy(expected)
    observed['compute'][key] = value
    root = tmp_path / 'mismatch'
    with pytest.raises(ValueError, match='Archived compute mismatch'):
        r.record_synthetic_observation(root, expected=expected, observed=observed)
    packet = read(root)
    assert packet['observed'] == observed and packet['expected'] == expected
    assert packet['field_differences']['compute'] == [dict(field=key,
        expected_present=True, observed_present=True, expected=expected['compute'][key],
        observed=value, expected_type=type(expected['compute'][key]).__name__,
        observed_type=type(value).__name__)]


@pytest.mark.parametrize('mutation', ['missing', 'added', 'type', 'nested_type', 'environment'])
def test_missing_added_type_environment_mismatches_are_not_waived(expected, tmp_path, mutation):
    observed = copy.deepcopy(expected)
    if mutation == 'missing':
        del observed['compute']['gpu']
    elif mutation == 'added':
        observed['compute']['extra'] = None
    elif mutation == 'type':
        observed['compute']['cudnn_deterministic'] = 1  # Python equality alone accepts this
    elif mutation == 'nested_type':
        expected['compute']['nested'] = {'v': [True]}
        observed['compute']['nested'] = {'v': [1]}
    else:
        observed['environment']['torch_threads'] = 2
    root = tmp_path / 'mismatch'
    with pytest.raises(ValueError, match='runtime type/value|Archived'):
        r.record_synthetic_observation(root, expected=expected, observed=observed)
    assert any(read(root)['field_differences'].values())


def test_record_is_durable_before_original_guard(expected, tmp_path, monkeypatch):
    root = tmp_path / 'guard'
    original = r.parent.require_parent_runtime
    checks = []
    def check(*args):
        checks.append(read(root))
        return original(*args)
    monkeypatch.setattr(r.parent, 'require_parent_runtime', check)
    r.record_synthetic_observation(root, expected=expected, observed=expected)
    assert len(checks) == 1


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), object(), ('not', 'json'), 'x' * 4097])
def test_unsafe_metadata_rejected_before_any_write(expected, tmp_path, bad):
    observed = copy.deepcopy(expected)
    observed['compute']['gpu'] = bad
    root = tmp_path / 'unsafe'
    with pytest.raises(ValueError):
        r.record_synthetic_observation(root, expected=expected, observed=observed)
    assert not root.exists()


@pytest.mark.parametrize('kind', ['empty_dir', 'file', 'dir_symlink', 'dangling_symlink', 'ancestor_symlink'])
def test_existing_or_aliased_output_refused(expected, tmp_path, kind):
    target = tmp_path / 'existing'
    target.mkdir()
    marker = target / 'sentinel'
    marker.write_text('retain')
    root = tmp_path / 'output'
    if kind == 'empty_dir': root.mkdir()
    elif kind == 'file': root.write_text('existing')
    elif kind == 'dir_symlink': root.symlink_to(target, target_is_directory=True)
    elif kind == 'dangling_symlink': root.symlink_to(tmp_path / 'missing')
    else:
        root.symlink_to(target, target_is_directory=True)
        root = root / 'child'
    with pytest.raises((OSError, ValueError)):
        r.record_synthetic_observation(root, expected=expected, observed=expected)
    assert marker.read_text() == 'retain' and not (target / r.REPORT).exists()


def test_success_cannot_be_overwritten(expected, tmp_path):
    root = tmp_path / 'once'
    r.record_synthetic_observation(root, expected=expected, observed=expected)
    original = (root / r.REPORT).read_bytes()
    with pytest.raises(FileExistsError):
        r.record_synthetic_observation(root, expected=expected, observed=expected)
    assert (root / r.REPORT).read_bytes() == original


def test_fsync_failure_preserves_partial_identity_and_never_checks_guard(expected, tmp_path, monkeypatch):
    root = tmp_path / 'io_fail'
    monkeypatch.setattr(r.os, 'fsync', lambda *_: (_ for _ in ()).throw(OSError('fsync failed')))
    monkeypatch.setattr(r.parent, 'require_parent_runtime', lambda *_: pytest.fail('guard after bad write'))
    with pytest.raises(OSError, match='fsync failed'):
        r.record_synthetic_observation(root, expected=expected, observed=expected)
    assert root.is_dir() and (root / r.REPORT).is_file()


@pytest.fixture
def fixed(expected, tmp_path, monkeypatch):
    """Inert lowest-boundary doubles; NOT actual cloud evidence."""
    calls = []
    binding = {'config': copy.deepcopy(expected)}
    roots = dict(parent=tmp_path / 'synthetic_parent', cache=tmp_path / 'never_open_cache',
                 w0=tmp_path / 'never_open_weights')
    monkeypatch.setattr(r.data, 'verified_roots', lambda: roots)
    def load(_): calls.append('parent_json'); return copy.deepcopy(binding)
    monkeypatch.setattr(r.parent, 'load_parent_binding', load)
    def measure(): calls.append('measure'); return copy.deepcopy(expected['environment']), copy.deepcopy(expected['compute'])
    monkeypatch.setattr(r.pipeline, 'measure_runtime', measure)
    monkeypatch.setattr(r.parent, 'load_production_data', lambda *_a, **_k: pytest.fail('pixels'))
    monkeypatch.setattr(r.data, 'prepare_production_data', lambda *_a, **_k: pytest.fail('data prepare'))
    monkeypatch.setattr(r.data.torch, 'load', lambda *_a, **_k: pytest.fail('weights'))
    monkeypatch.setattr(r.runner, 'run_dropout_pair', lambda *_a, **_k: pytest.fail('optimizer'))
    return calls, binding


def test_actual_fixed_public_path_has_no_injected_runtime_arguments(fixed, tmp_path):
    assert list(inspect.signature(r.record_runtime_observation).parameters) == ['output_dir']
    receipt = r.record_runtime_observation(tmp_path / 'fixed')
    assert fixed[0] == ['parent_json', 'measure', 'parent_json']
    packet = receipt['report']
    assert packet['origin'] == 'fixed_runtime_measurement'
    assert packet['production_evidence_accepted'] is False
    assert packet['parent_files'] == r.parent.BOUND_FILES
    assert packet['source_sha256']['fibroid'] == r.parent.SOURCE
    assert packet['source_sha256']['dropout_runtime_evidence.py'] == hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest()


@pytest.mark.parametrize('secondary', [False, True])
def test_measurement_error_preserved_with_optional_secondary_io(fixed, tmp_path, monkeypatch, secondary):
    original = RuntimeError('measurement failed before values returned')
    def fail(): raise original
    monkeypatch.setattr(r.pipeline, 'measure_runtime', fail)
    if secondary:
        monkeypatch.setattr(r, '_persist_new', lambda *_: (_ for _ in ()).throw(OSError('secondary IO')))
    with pytest.raises(RuntimeError) as exc:
        r.record_runtime_observation(tmp_path / 'measurement_failure')
    assert exc.value is original
    if secondary:
        assert isinstance(exc.value.__cause__, OSError)
        assert any('secondary IO' in n for n in exc.value.__notes__)
    else:
        packet = read(tmp_path / 'measurement_failure')
        assert packet['status'] == 'measurement_failed' and packet['observed'] is None


def test_late_source_change_records_failure_without_guard(fixed, tmp_path, monkeypatch):
    original = r._source_snapshot
    calls = 0
    def changed():
        nonlocal calls
        calls += 1
        result = original()
        if calls == 2: result['dropout_runtime_evidence.py'] = '0' * 64
        return result
    monkeypatch.setattr(r, '_source_snapshot', changed)
    monkeypatch.setattr(r.parent, 'require_parent_runtime', lambda *_: pytest.fail('source drift escaped'))
    with pytest.raises(ValueError, match='source changed'):
        r.record_runtime_observation(tmp_path / 'drift')
    assert read(tmp_path / 'drift')['status'] == 'measurement_failed'


def test_module_origin_guard_is_real(tmp_path, monkeypatch):
    monkeypatch.setattr(r.pipeline, '__file__', str(tmp_path / 'forged.py'))
    with pytest.raises(ValueError, match='origin changed'):
        r._source_snapshot()


def test_real_bounded_source_binding_and_no_submitting_cli():
    snapshot = r._source_snapshot()
    assert len(snapshot) == 7 and snapshot['fibroid'] == r.parent.SOURCE
    assert not any(hasattr(r, n) for n in ('main', 'app', 'spawn', 'launch', 'experiment'))


def test_actual_torch_runtime_values_preserved_at_original_guard(fixed, tmp_path, monkeypatch):
    """Real local CPU metadata, fake parent roots; never cloud/MRI evidence."""
    from fibroid.paired_augmentation import numerical_environment
    env, compute = numerical_environment(), r.runner.measured_compute()
    expected = json.loads(json.dumps(dict(environment=env, compute=compute)))
    fixed[1]['config'] = expected
    monkeypatch.setattr(r.pipeline, 'measure_runtime', lambda: (env, compute))
    original = r.parent.require_parent_runtime
    seen = []
    def guarded(binding, actual_env, actual_compute):
        assert actual_env is env and actual_compute is compute
        assert type(actual_env['torch']).__name__ == 'TorchVersion'
        seen.append(True)
        return original(binding, actual_env, actual_compute)
    monkeypatch.setattr(r.parent, 'require_parent_runtime', guarded)
    receipt = r.record_runtime_observation(tmp_path / 'real_cpu_metadata')
    assert seen == [True]
    assert receipt['report']['observed'] == expected
    assert receipt['report']['observed_python_types']['environment']['torch'] == 'torch.torch_version.TorchVersion'

"""Inert boundary tests only. No mounted data, cloud, weights or optimizer."""
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from campaigns.elva_20261127 import dropout_runtime_gate_v2 as g


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    expected = {'environment': {'machine': 'synthetic', 'torch_threads': 4},
                'compute': {'cudnn_deterministic': True, 'cudnn_benchmark': False,
                            'cudnn_allow_tf32': True, 'matmul_allow_tf32': False,
                            'gpu': 'SYNTHETIC-A10-NOT-CLOUD'}}
    observed = copy.deepcopy(expected)
    roots = dict(parent=tmp_path / 'parent', cache=tmp_path / 'never_pixels',
                 w0=tmp_path / 'never_weights', mount_proof={'inert': True})
    binding = {'config': copy.deepcopy(expected)}
    calls = []
    output = tmp_path / 'study' / 'runtime_gate'
    output.parent.mkdir()
    monkeypatch.setattr(g, 'EVIDENCE_ROOT', output)
    monkeypatch.setattr(g.data, 'verified_roots', lambda: copy.deepcopy(roots))
    monkeypatch.setattr(g.parent, 'load_parent_binding', lambda _: copy.deepcopy(binding))
    def measure():
        calls.append('measure')
        return observed['environment'], observed['compute']
    monkeypatch.setattr(g.pipeline, 'measure_runtime', measure)
    original_guard = g.parent.require_parent_runtime
    def guard(actual_binding, environment, compute):
        calls.append('guard')
        assert environment is observed['environment'] and compute is observed['compute']
        assert (output / g.evidence.REPORT).is_file()
        return original_guard(actual_binding, environment, compute)
    monkeypatch.setattr(g.parent, 'require_parent_runtime', guard)
    def consume(*, environment, compute):
        calls.append('consumer')
        assert environment is observed['environment'] and compute is observed['compute']
        assert calls.count('measure') == 1
        assert json.loads((output / g.evidence.REPORT).read_text())['observed'] == observed
        return {'binding': copy.deepcopy(binding), 'roots': copy.deepcopy(roots)}
    monkeypatch.setattr(g.data, 'prepare_production_data', consume)
    def forbidden(*args, **kwargs):
        pytest.fail('MRI/weights/model/optimizer forbidden during local preparation')
    monkeypatch.setattr(g.data.torch, 'load', forbidden)
    monkeypatch.setattr(g.parent.np, 'load', forbidden)
    monkeypatch.setattr(g.parent, 'load_production_data', forbidden)
    monkeypatch.setattr(g.pipeline.runner, 'run_dropout_pair', forbidden)
    monkeypatch.setattr(g.data.torch.optim, 'AdamW', forbidden)
    return dict(expected=expected, observed=observed, roots=roots, binding=binding,
                calls=calls, output=output)


def packet(fixed):
    return json.loads((fixed['output'] / g.evidence.REPORT).read_text())


def test_one_measurement_same_objects_original_guard_then_fixed_consumer(fixed):
    assert inspect.signature(g.prepare_production_data_v2).parameters == {}
    result = g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure', 'guard', 'consumer']
    assert result['environment'] is fixed['observed']['environment']
    assert result['compute'] is fixed['observed']['compute']
    assert result['launch_approval'] is result['training_performed'] is False
    assert result['execution'] == 'ordinary_dropout_v2'
    value = packet(fixed)
    assert value['expected'] == value['observed'] == fixed['expected']
    assert value['field_differences'] == dict(environment=[], compute=[])
    assert value['evidence_phase'] == 'BEFORE_GUARD_AND_CONSUMER'
    assert value['failed_v1_values_reconstructed'] is value['production_evidence_accepted'] is False
    raw = (fixed['output'] / g.evidence.REPORT).read_bytes()
    assert result['runtime_receipt']['sha256'] == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize('key,value', [
    ('cudnn_deterministic', False), ('cudnn_benchmark', True),
    ('cudnn_allow_tf32', False), ('matmul_allow_tf32', True), ('gpu', 'A10G'),
    ('cudnn_deterministic', 1), ('cudnn_benchmark', 0), ('cudnn_allow_tf32', 1),
    ('matmul_allow_tf32', 0), ('gpu', None), ('gpu', 10),
])
def test_every_compute_field_value_and_type_mismatch_stops_before_consumer(fixed, key, value):
    fixed['observed']['compute'][key] = value
    with pytest.raises(ValueError, match='Archived compute mismatch|Strict runtime type/value mismatch'):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure', 'guard']
    assert packet(fixed)['field_differences']['compute'][0]['field'] == key


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'environment', 'env_type'])
def test_missing_extra_environment_mismatch_never_reaches_data(fixed, mutation):
    if mutation == 'missing':
        del fixed['observed']['compute']['gpu']
    elif mutation == 'extra':
        fixed['observed']['compute']['unexpected'] = False
    elif mutation == 'environment':
        fixed['observed']['environment']['machine'] = 'other'
    else:
        fixed['observed']['environment']['torch_threads'] = 4.0
    with pytest.raises(ValueError):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure', 'guard']
    assert any(packet(fixed)['field_differences'].values())


@pytest.mark.parametrize('value', [object(), float('nan'), 'x' * 4097])
def test_invalid_measurement_fails_closed_with_failure_packet(fixed, value):
    fixed['observed']['compute']['gpu'] = value
    with pytest.raises(ValueError):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure']
    assert packet(fixed)['status'] == 'measurement_failed'


@pytest.mark.parametrize('where', ['measure', 'parent', 'source'])
@pytest.mark.parametrize('io_failure', [False, True])
def test_primary_failure_with_secondary_persistence_preserved(fixed, monkeypatch, where, io_failure):
    primary = RuntimeError('original ' + where)
    def fail(*args): raise primary
    if where == 'measure': monkeypatch.setattr(g.pipeline, 'measure_runtime', fail)
    elif where == 'parent': monkeypatch.setattr(g.parent, 'load_parent_binding', fail)
    else: monkeypatch.setattr(g, '_sources', fail)
    if io_failure:
        monkeypatch.setattr(g, '_persist', lambda *_: (_ for _ in ()).throw(OSError('secondary disk')))
    with pytest.raises(RuntimeError) as caught:
        g.prepare_production_data_v2()
    assert caught.value is primary
    assert 'consumer' not in fixed['calls'] and 'guard' not in fixed['calls']
    if io_failure:
        assert isinstance(primary.__cause__, OSError)
        assert any('secondary disk' in n for n in primary.__notes__)
    else:
        assert packet(fixed)['failure']['message'] == str(primary)


@pytest.mark.parametrize('operation', ['write', 'fsync', 'read', 'close'])
def test_persistence_failure_preserves_partial_identity_and_no_consumer(fixed, monkeypatch, operation):
    original = getattr(g.os, operation)
    def broken(*args, **kwargs):
        if operation == 'close': original(*args, **kwargs)
        raise OSError(operation + ' fault')
    with monkeypatch.context() as patch:
        patch.setattr(g.os, operation, broken)
        with pytest.raises(OSError, match=operation + ' fault'):
            g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure']
    assert fixed['output'].is_dir()


def test_primary_write_and_secondary_close_errors_both_retained(fixed, monkeypatch):
    original = g.os.close
    primary = OSError('primary write')
    def badwrite(*_): raise primary
    def badclose(fd): original(fd); raise OSError('secondary close')
    with monkeypatch.context() as patch:
        patch.setattr(g.os, 'write', badwrite)
        patch.setattr(g.os, 'close', badclose)
        with pytest.raises(OSError) as caught:
            g.prepare_production_data_v2()
    assert caught.value is primary
    assert any('secondary close' in n for n in primary.__notes__)
    assert fixed['calls'] == ['measure']


@pytest.mark.parametrize('kind', ['sources', 'roots', 'parent', 'observed', 'file', 'directory', 'symlink'])
def test_after_persistence_drift_blocks_guard_and_consumer(fixed, monkeypatch, kind):
    original = g._persist
    def drift(value):
        receipt = original(value)
        if kind == 'sources': monkeypatch.setattr(g, '_sources', lambda: {})
        elif kind == 'roots': fixed['roots']['mount_proof']['inert'] = False
        elif kind == 'parent': fixed['binding']['config']['compute']['gpu'] = 'drift'
        elif kind == 'observed': fixed['observed']['compute']['cudnn_benchmark'] = True
        elif kind == 'file': (fixed['output'] / g.evidence.REPORT).write_text('{}')
        else:
            fixed['output'].rename(fixed['output'].with_name('retained-original'))
            if kind == 'directory': fixed['output'].mkdir()
            else: fixed['output'].symlink_to(fixed['output'].with_name('retained-original'), target_is_directory=True)
        return receipt
    monkeypatch.setattr(g, '_persist', drift)
    with pytest.raises((ValueError, OSError)):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure']


@pytest.mark.parametrize('kind', ['roots', 'parent', 'observed', 'source', 'file'])
def test_drift_during_original_guard_is_rechecked_before_consumer(fixed, monkeypatch, kind):
    original = g.parent.require_parent_runtime
    def guard(*args):
        original(*args)
        if kind == 'roots': fixed['roots']['cache'] = Path('/never_allowed')
        elif kind == 'parent': fixed['binding']['extra'] = True
        elif kind == 'observed': fixed['observed']['compute']['gpu'] = 'mutated'
        elif kind == 'source': monkeypatch.setattr(g, '_sources', lambda: {})
        else: (fixed['output'] / g.evidence.REPORT).write_text('{}')
    monkeypatch.setattr(g.parent, 'require_parent_runtime', guard)
    with pytest.raises(ValueError):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure', 'guard']


def test_unchanged_primary_consumer_error_has_retained_receipt_note(fixed, monkeypatch):
    primary = RuntimeError('consumer refused before W0')
    def reject(**kwargs): raise primary
    monkeypatch.setattr(g.data, 'prepare_production_data', reject)
    with pytest.raises(RuntimeError) as caught:
        g.prepare_production_data_v2()
    assert caught.value is primary and any('record retained' in n for n in primary.__notes__)


def test_postconsumer_drift_refuses_return_not_a_claim_of_no_prior_reads(fixed, monkeypatch):
    original = g.data.prepare_production_data
    def drift(**kwargs):
        payload = original(**kwargs)
        fixed['roots']['mount_proof']['inert'] = False
        return payload
    monkeypatch.setattr(g.data, 'prepare_production_data', drift)
    with pytest.raises(ValueError, match='mount drift'):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure', 'guard', 'consumer']


def test_duplicate_evidence_identity_never_overwritten_or_consumed(fixed):
    g.prepare_production_data_v2()
    before = (fixed['output'] / g.evidence.REPORT).read_bytes()
    fixed['calls'].clear()
    with pytest.raises(FileExistsError):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure']
    assert (fixed['output'] / g.evidence.REPORT).read_bytes() == before


def test_symlink_ancestor_refused_without_target_write(fixed, tmp_path, monkeypatch):
    alias = tmp_path / 'alias'
    alias.symlink_to(fixed['output'].parent, target_is_directory=True)
    monkeypatch.setattr(g, 'EVIDENCE_ROOT', alias / 'runtime_gate')
    with pytest.raises(OSError):
        g.prepare_production_data_v2()
    assert fixed['calls'] == ['measure'] and not fixed['output'].exists()


def test_torchversion_subclass_is_not_normalized_for_consumer(fixed):
    from torch.torch_version import TorchVersion
    fixed['observed']['environment']['torch'] = TorchVersion('2.5.1+cu124')
    fixed['binding']['config']['environment']['torch'] = '2.5.1+cu124'
    result = g.prepare_production_data_v2()
    assert type(result['environment']['torch']) is TorchVersion
    assert packet(fixed)['observed_python_types']['environment']['torch'] == 'torch.torch_version.TorchVersion'


def test_frozen_dependency_origin_is_actually_verified(monkeypatch, tmp_path):
    monkeypatch.setattr(g.evidence, '__file__', str(tmp_path / 'forged.py'))
    with pytest.raises(ValueError, match='helper changed'):
        g._sources()


@pytest.mark.parametrize('kind', ['file', 'directory', 'ancestor'])
@pytest.mark.parametrize('during', ['read', 'close'])
def test_final_verification_rebinds_names_after_io_before_consumer(fixed, monkeypatch, kind, during):
    original_verify, original_read, original_close = g._verify_receipt, g.os.read, g.os.close
    count, active, changed = 0, False, False
    def replace():
        nonlocal changed
        if changed: return
        changed = True
        target = fixed['output'] / g.evidence.REPORT
        raw = target.read_bytes()
        if kind == 'file':
            target.rename(target.with_name('retained-original.json'))
        elif kind == 'directory':
            fixed['output'].rename(fixed['output'].with_name('retained-root'))
            fixed['output'].mkdir()
        else:
            study = fixed['output'].parent
            study.rename(study.with_name('retained-study'))
            fixed['output'].mkdir(parents=True)
        target.write_bytes(raw)  # Identical bytes, a different owned namespace.
    def verify(receipt):
        nonlocal count, active
        count += 1
        active = count == 3  # Last verification BEFORE the actual consumer.
        try: return original_verify(receipt)
        finally: active = False
    def read(fd, length):
        raw = original_read(fd, length)
        if active and during == 'read': replace()
        return raw
    def close(fd):
        original_close(fd)
        if active and during == 'close': replace()
    with monkeypatch.context() as patch:
        patch.setattr(g, '_verify_receipt', verify)
        patch.setattr(g.os, 'read', read)
        patch.setattr(g.os, 'close', close)
        with pytest.raises(ValueError, match='replaced|binding'):
            g.prepare_production_data_v2()
    assert changed and fixed['calls'] == ['measure', 'guard']


def test_fresh_import_forbids_every_modal_import_and_no_live_entrypoint():
    code = """
import importlib.abc, sys
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'modal' or fullname.startswith('modal.'):
            raise AssertionError('Modal import forbidden')
sys.meta_path.insert(0, NoModal())
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as gate
assert not any(k == 'modal' or k.startswith('modal.') for k in sys.modules)
assert not any(hasattr(gate, k) for k in ('app', 'spawn', 'submit', 'main'))
assert gate._sources()['fibroid'] == gate.parent.SOURCE
"""
    result = subprocess.run([sys.executable, '-B', '-c', code], cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr

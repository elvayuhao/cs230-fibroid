"""Synthetic tests for mean_teacher_data preflight. No real patient cloud loads."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_data as md
from campaigns.elva_20261127.efficiency_runner import parameter_digest


@pytest.fixture(scope='module')
def baseline(tmp_path_factory):
    root = tmp_path_factory.mktemp('mt_data_baseline')
    return md.build_synthetic_mean_teacher_baseline(root)


def test_success_schema_digest_and_access_proof(baseline, monkeypatch):
    reads = []
    original = np.lib.npyio.NpzFile.__getitem__

    def guarded(self, key):
        # Track archive member reads with file name when available.
        name = getattr(getattr(self, 'fid', None), 'name', None)
        reads.append((Path(name).name if name else None, key))
        return original(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, '__getitem__', guarded)
    result = md.mean_teacher_data_preflight_synthetic(baseline)
    assert len(result['train_cases']) == 51
    assert len(result['validation_cases']) == 36
    assert len(result['unlabeled_cases']) == 153
    assert [c['id'] for c in result['train_cases']] == baseline['labeled_ids']
    assert [c['id'] for c in result['unlabeled_cases']] == baseline['unused_ids']
    assert all(set(c) == {'id', 'image'} for c in result['unlabeled_cases'])
    assert parameter_digest(result['initial_state']) == baseline['initial_digest']
    assert result['access_proof']['test_pixels_loaded'] == 0
    assert result['access_proof']['test_files_opened'] == 0
    assert result['provenance']['writes'] is False
    assert result['provenance']['file_sha256']['parent_cache_inventory'] == (
        baseline['bindings']['parent_cache_inventory_file_sha256'])

    # Unused TRAIN: only image members decoded.
    unused_names = {f'{pid}.npz' for pid in baseline['unused_ids']}
    unused_reads = [key for name, key in reads if name in unused_names]
    assert unused_reads and set(unused_reads) == {'image'}
    # Test NPZs never appear in member reads.
    test_names = {f'{pid}.npz' for pid in baseline['test_ids']}
    assert not any(name in test_names for name, _key in reads)


def test_unused_masks_and_test_files_untouched(baseline, monkeypatch):
    touched = []
    original = np.lib.npyio.NpzFile.__getitem__

    def guarded(self, key):
        name = Path(getattr(getattr(self, 'fid', None), 'name', 'unknown')).name
        touched.append((name, key))
        if key == 'mask':
            # If any unused/test mask is requested, fail loudly.
            pid = name.replace('.npz', '')
            if pid in baseline['unused_ids'] or pid in baseline['test_ids']:
                raise AssertionError(f'mask decode forbidden for {pid}')
        return original(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, '__getitem__', guarded)
    md.mean_teacher_data_preflight_synthetic(baseline)
    opened = {name for name, _ in touched}
    assert not any(f'{pid}.npz' in opened for pid in baseline['test_ids'])
    for name, key in touched:
        pid = name.replace('.npz', '')
        if pid in baseline['unused_ids']:
            assert key == 'image'


def _refresh_bindings(fixture):
    evidence = fixture['evidence_root']
    inv = fixture['parent_inventory_path']
    bindings = copy.deepcopy(fixture['bindings'])
    for rel in list(bindings['file_sha256']):
        path = evidence / rel
        if rel.endswith('.pt'):
            bindings['file_sha256'][rel] = md.file_sha256(path)
        else:
            bindings['file_sha256'][rel] = md._sha256_bytes(path.read_bytes())
    bindings['parent_cache_inventory_file_sha256'] = md._sha256_bytes(inv.read_bytes())
    bindings['model_tensor_sha256'] = fixture['initial_digest']
    fixture['bindings'] = bindings
    return fixture


@pytest.mark.parametrize('fault', [
    'audit_hash', 'complete_status', 'split_hash', 'cfg_hash', 'init_file_hash',
    'init_pretrained', 'init_tensor', 'inventory_hash', 'inventory_duplicate',
    'inventory_missing', 'wrong_split_row', 'labeled_order', 'symlink_escape',
    'hyper_lr', 'mixed_partition',
])
def test_fail_closed_before_or_without_silent_success(tmp_path, fault):
    fixture = _refresh_bindings(md.build_synthetic_mean_teacher_baseline(tmp_path / fault))
    evidence = fixture['evidence_root']
    cache = fixture['cache_root']
    inv = fixture['parent_inventory_path']
    bindings = fixture['bindings']

    if fault == 'audit_hash':
        bindings['file_sha256']['EFFICIENCY_AUDIT.json'] = '0' * 64
    elif fault == 'complete_status':
        complete = json.loads((evidence / 'results/labels25/COMPLETE.json').read_text())
        complete['status'] = 'failed'
        raw = json.dumps(complete, sort_keys=True, separators=(',', ':')).encode()
        (evidence / 'results/labels25/COMPLETE.json').write_bytes(raw)
        bindings['file_sha256']['results/labels25/COMPLETE.json'] = md._sha256_bytes(raw)
    elif fault == 'split_hash':
        bindings['file_sha256']['results/parent_split.json'] = '0' * 64
    elif fault == 'cfg_hash':
        bindings['file_sha256']['results/labels25/config.json'] = '0' * 64
    elif fault == 'init_file_hash':
        bindings['file_sha256']['results/random_initialization.pt'] = '0' * 64
    elif fault == 'init_pretrained':
        payload = torch.load(evidence / 'results/random_initialization.pt',
                             map_location='cpu', weights_only=False)
        payload['pretrained'] = True
        torch.save(payload, evidence / 'results/random_initialization.pt')
        bindings['file_sha256']['results/random_initialization.pt'] = md.file_sha256(
            evidence / 'results/random_initialization.pt')
    elif fault == 'init_tensor':
        payload = torch.load(evidence / 'results/random_initialization.pt',
                             map_location='cpu', weights_only=False)
        key = next(k for k, v in payload['model'].items() if torch.is_floating_point(v))
        payload['model'][key] = payload['model'][key] + 1
        torch.save(payload, evidence / 'results/random_initialization.pt')
        bindings['file_sha256']['results/random_initialization.pt'] = md.file_sha256(
            evidence / 'results/random_initialization.pt')
    elif fault == 'inventory_hash':
        bindings['parent_cache_inventory_file_sha256'] = '0' * 64
    elif fault == 'inventory_duplicate':
        payload = json.loads(inv.read_text())
        payload['files'].append(copy.deepcopy(payload['files'][0]))
        payload['inventory_sha256'] = md.json_sha(payload['files'])
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        inv.write_bytes(raw)
        bindings['parent_cache_inventory_file_sha256'] = md._sha256_bytes(raw)
    elif fault == 'inventory_missing':
        payload = json.loads(inv.read_text())
        payload['files'] = payload['files'][:-1]
        payload['inventory_sha256'] = md.json_sha(payload['files'])
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        inv.write_bytes(raw)
        bindings['parent_cache_inventory_file_sha256'] = md._sha256_bytes(raw)
    elif fault == 'wrong_split_row':
        payload = json.loads(inv.read_text())
        for row in payload['files']:
            if row['patient'] == fixture['labeled_ids'][0]:
                row['split'] = 'validation'
                break
        payload['inventory_sha256'] = md.json_sha(payload['files'])
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        inv.write_bytes(raw)
        bindings['parent_cache_inventory_file_sha256'] = md._sha256_bytes(raw)
    elif fault == 'labeled_order':
        cfg_path = evidence / 'results/labels25/config.json'
        cfg = json.loads(cfg_path.read_text())
        cfg['train_ids'] = list(reversed(cfg['train_ids']))
        raw = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()
        cfg_path.write_bytes(raw)
        bindings['file_sha256']['results/labels25/config.json'] = md._sha256_bytes(raw)
    elif fault == 'symlink_escape':
        outside = tmp_path / 'outside.npz'
        image = np.ones((2, 8, 8), np.float32)
        np.savez_compressed(outside, image=image, mask=np.zeros((2, 8, 8), np.uint8), voxel_ml=0.01)
        victim = fixture['labeled_ids'][0]
        target = cache / f'{victim}.npz'
        target.unlink()
        target.symlink_to(outside)
        payload = json.loads(inv.read_text())
        for row in payload['files']:
            if row['patient'] == victim:
                row['sha256'] = md.file_sha256(target)
                row['bytes'] = target.stat().st_size
        payload['inventory_sha256'] = md.json_sha(payload['files'])
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
        inv.write_bytes(raw)
        bindings['parent_cache_inventory_file_sha256'] = md._sha256_bytes(raw)
    elif fault == 'hyper_lr':
        cfg_path = evidence / 'results/labels25/config.json'
        cfg = json.loads(cfg_path.read_text())
        cfg['lr'] = 9.9
        raw = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()
        cfg_path.write_bytes(raw)
        bindings['file_sha256']['results/labels25/config.json'] = md._sha256_bytes(raw)
    elif fault == 'mixed_partition':
        cfg_path = evidence / 'results/labels25/config.json'
        cfg = json.loads(cfg_path.read_text())
        cfg['unused_training_ids'] = list(cfg['train_ids'])
        raw = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()
        cfg_path.write_bytes(raw)
        bindings['file_sha256']['results/labels25/config.json'] = md._sha256_bytes(raw)

    with pytest.raises((RuntimeError, ValueError)):
        md.mean_teacher_data_preflight(evidence, cache, inv, bindings=bindings)
    assert not list(fixture['evidence_root'].parent.rglob('FAILED.json'))


def test_production_entry_has_no_bindings_bypass():
    import inspect
    sig = inspect.signature(md.production_mean_teacher_data_preflight)
    assert list(sig.parameters) == []
    # Missing canonical roots must fail closed locally.
    with pytest.raises((RuntimeError, FileNotFoundError, OSError)):
        md.production_mean_teacher_data_preflight()


def test_production_rejects_symlink_alias_before_loader(tmp_path, monkeypatch):
    fixture = md.build_synthetic_mean_teacher_baseline(tmp_path / 'alias_fix')
    alias = tmp_path / 'alias_evidence'
    alias.symlink_to(fixture['evidence_root'], target_is_directory=True)
    monkeypatch.setattr(md, 'PRODUCTION_EVIDENCE_ROOT', alias)
    monkeypatch.setattr(md, 'PRODUCTION_CACHE_ROOT', fixture['cache_root'])
    monkeypatch.setattr(md, 'PRODUCTION_PARENT_INVENTORY', fixture['parent_inventory_path'])

    def forbidden(*_a, **_kw):
        raise AssertionError('Alias reached lower-level loader')

    monkeypatch.setattr(md, 'mean_teacher_data_preflight', forbidden)
    with pytest.raises((RuntimeError, ValueError)):
        md.production_mean_teacher_data_preflight()


def test_within_root_symlink_rejected(tmp_path):
    fixture = md.build_synthetic_mean_teacher_baseline(tmp_path / 'sym')
    root = fixture['cache_root']
    first, second = fixture['labeled_ids'][:2]
    path = root / f'{first}.npz'
    path.unlink()
    path.symlink_to(root / f'{second}.npz')
    with pytest.raises((RuntimeError, ValueError)):
        md._safe_cache_path(root.resolve(), first)


def test_architecture_probe_preserves_caller_rng(tmp_path):
    fixture = md.build_synthetic_mean_teacher_baseline(tmp_path / 'rng')
    torch.manual_seed(4242)
    before = torch.get_rng_state().clone()
    bindings = fixture['bindings']
    md.load_random_initialization(
        fixture['evidence_root'] / 'results/random_initialization.pt',
        expected_file_sha=bindings['file_sha256']['results/random_initialization.pt'],
        expected_tensor_sha=bindings['model_tensor_sha256'],
        model_channels=[2, 4])
    assert torch.equal(before, torch.get_rng_state())


def test_invalid_labeled_role_rejected_before_npz(tmp_path, monkeypatch):
    fixture = md.build_synthetic_mean_teacher_baseline(tmp_path / 'role')
    payload = json.loads(fixture['parent_inventory_path'].read_text())
    inv = {row['patient']: row for row in payload['files']}

    def forbidden(*_a, **_kw):
        raise AssertionError('Invalid role reached patient decode')

    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises((RuntimeError, ValueError)):
        md.load_labeled_cases_strict(
            fixture['cache_root'], fixture['split']['validation'], inv,
            role='typo', access_log=[])


def test_instrumented_file_open_and_member_reads(baseline, monkeypatch):
    opened_files = []
    member_reads = []
    real_load = np.load
    original_getitem = np.lib.npyio.NpzFile.__getitem__

    def tracking_load(*args, **kwargs):
        path = Path(args[0])
        opened_files.append(path.name)
        return real_load(*args, **kwargs)

    def tracking_getitem(self, key):
        name = Path(getattr(getattr(self, 'fid', None), 'name', 'unknown')).name
        member_reads.append((name, key))
        return original_getitem(self, key)

    monkeypatch.setattr(np, 'load', tracking_load)
    monkeypatch.setattr(np.lib.npyio.NpzFile, '__getitem__', tracking_getitem)
    result = md.mean_teacher_data_preflight_synthetic(baseline)
    assert result['access_proof']['test_files_opened'] == 0
    test_names = {f'{pid}.npz' for pid in baseline['test_ids']}
    assert not (set(opened_files) & test_names)
    unused_names = {f'{pid}.npz' for pid in baseline['unused_ids']}
    for name, key in member_reads:
        if name in unused_names:
            assert key == 'image'
        assert name not in test_names


def test_duplicate_patient_ids_in_split_fail(baseline, tmp_path):
    fixture = md.build_synthetic_mean_teacher_baseline(tmp_path / 'dup')
    split_path = fixture['evidence_root'] / 'results/parent_split.json'
    split = json.loads(split_path.read_text())
    split['train'][0] = split['train'][1]
    split_path.write_bytes(json.dumps(split, sort_keys=True, separators=(',', ':')).encode())
    fixture['bindings']['file_sha256']['results/parent_split.json'] = md._sha256_bytes(
        split_path.read_bytes())
    with pytest.raises((RuntimeError, ValueError)):
        md.mean_teacher_data_preflight_synthetic(fixture)

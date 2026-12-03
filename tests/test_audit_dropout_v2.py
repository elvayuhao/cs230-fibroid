"""Synthetic full Dropout artifact-audit tests. No MRI, network, or launch."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import audit_dropout_v2 as audit
from campaigns.elva_20261127 import dropout_runner_v2 as d
from fibroid import paired_continuation as p
from fibroid.model import UNet


def _case(pid, seed, depth=2, size=16):
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(depth, size, size, generator=g)
    labels = torch.zeros(depth, size, size, dtype=torch.uint8)
    labels[:, 4:10, 6:12] = 3
    return {
        'id': pid,
        'image': image,
        'labels': labels,
        'myoma': labels == 3,
        'voxel_ml': 0.01,
    }


def _archived_parent(split, w0_path, *, epochs=2, channels=(2, 4)):
    return p.make_config(
        'control', split, {'inventory_sha256': 'synthetic_cache_inventory'},
        w0_path, epochs=epochs, batch_size=2, steps=2, channels=channels,
        source_commit='synthetic')


@pytest.fixture
def study(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    train, val = [_case('tr', 1)], [_case('va', 2)]
    split = {
        'train': ['tr'],
        'validation': ['va'],
        'test_not_loaded': ['unopened'],
    }
    w0 = tmp_path / 'synthetic_w0.pt'
    torch.save({'model': initial}, w0)
    base = _archived_parent(split, w0)
    overrides = {
        'initialization_sha256': d.parameter_digest(initial),
        'matched_dropout_seed': 0,
    }
    control_cfg = d.build_dropout_config(
        base, arm='control', fixture_mode='synthetic',
        synthetic_overrides=overrides)
    drop_cfg = d.build_dropout_config(
        base, arm='ordinary_dropout', fixture_mode='synthetic',
        synthetic_overrides=overrides)
    streams = d.build_parent_streams_from_cases(train, control_cfg)
    root = tmp_path / 'study'
    d.run_dropout_pair(
        root, train_cases=train, val_cases=val, parent_control_config=base,
        parent_streams=streams, split=split, fixture_mode='synthetic',
        synthetic_overrides=overrides, w0_state=initial)
    expected = {
        'fixture_mode': 'synthetic',
        'production_status': False,
        'control_config': control_cfg,
        'ordinary_dropout_config': drop_cfg,
        'parent_streams': streams,
        'split': split,
        'initial_state': initial,
        'initialization_sha256': d.parameter_digest(initial),
    }
    return {
        'root': root,
        'train': train,
        'val': val,
        'expected': expected,
        'tmp': tmp_path,
    }


def _rng_snapshot():
    return audit.capture_full_rng()


def test_happy_path_full_audit_rng_and_no_marker(study):
    before = _rng_snapshot()
    torch.rand(4)
    np.random.random()
    random.random()
    # Consume RNG then restore baseline for the audit caller's contract:
    # audit must leave caller RNG unchanged relative to entry.
    audit.restore_full_rng(before)
    entry = _rng_snapshot()
    result = audit.audit_dropout_study(
        study['root'], expected=study['expected'],
        train_cases=study['train'], val_cases=study['val'])
    after = _rng_snapshot()
    audit.assert_rng_equal(entry, after)

    assert result['status'] == 'dropout_artifacts_checked_local_preparation'
    assert result['acceptance_marker_written'] is False
    assert result['launch_approval'] is False
    assert result['writes'] is False
    assert result['network'] is False
    assert result['optimizer_updates_performed_by_auditor'] == 0
    assert result['test_pixels_loaded'] == 0
    assert result['fixture_mode'] == 'synthetic'
    assert 'same-shaped moment' in result['optimizer_audit_boundary']
    assert not (study['root'] / 'AUDIT_PASSED.json').exists()
    assert not (study['root'] / 'DROPOUT_AUDIT.json').exists()

    for arm in audit.ARMS:
        arm_res = result['arm_results'][arm]
        assert arm_res['streams']['checked_batches'] == 4
        assert arm_res['streams']['checked_mask_batches'] == 4
        assert arm_res['checkpoints']['best']['optimizer_updates_performed_by_auditor'] == 0
        assert arm_res['phases']['best']['volumes'] == 1
        assert arm_res['phases']['final']['volumes'] == 1
        assert arm_res['phases']['best']['montages'] == 2
        assert arm_res['phases']['final']['montages'] == 2
        assert arm_res['phases']['best']['dropout_active_during_eval'] is False
        assert 'loss_patient_mean' in arm_res['phases']['final']
        assert arm_res['history']['selected_best_epoch'] == arm_res['complete']['best_epoch']
    assert abs(result['arm_results']['control']['complete']['initial_w0_dice']
               - result['arm_results']['ordinary_dropout']['complete']['initial_w0_dice']) < 1e-12


def test_both_phases_and_epoch0_eligibility_contract(study):
    result = audit.audit_dropout_study(
        study['root'], expected=study['expected'],
        train_cases=study['train'], val_cases=study['val'])
    for arm in audit.ARMS:
        done = result['arm_results'][arm]['complete']
        assert done['secondary_endpoint'] == 'best_including_epoch0'
        assert 0 <= done['best_epoch'] <= done['completed_epochs']
        assert 'best' in result['arm_results'][arm]['phases']
        assert 'final' in result['arm_results'][arm]['phases']
        assert result['arm_results'][arm]['phases']['best']['volumes'] == 1
        assert result['arm_results'][arm]['phases']['final']['volumes'] == 1
        # Epoch0 remains in the eligible best pool.
        assert done['best_student_dice'] + 1e-12 >= done['initial_w0_dice']


def test_epoch0_best_checkpoint_path(study):
    """Force best@0 artifacts and require both phases still audit cleanly."""
    import shutil
    from fibroid.continuation import evaluate, export_qualitative, serial_report
    from fibroid.frozen_bn import FrozenBNRunningStats
    from fibroid.losses import DiceBCELoss

    control = study['root'] / 'control'
    initial = study['expected']['initial_state']
    done = json.loads((control / 'COMPLETE.json').read_text())
    last = torch.load(control / 'last.pt', map_location='cpu', weights_only=False)
    best0 = torch.load(control / 'best.pt', map_location='cpu', weights_only=False)
    best0['model'] = {k: v.detach().clone() for k, v in initial.items()}
    best0['epoch'] = 0
    best0['next_epoch'] = 1
    best0['best_epoch'] = 0
    best0['best_dice'] = float(done['initial_w0_dice'])
    best0['completed_updates'] = 0
    best0['stream_sha256'] = None
    best0['optimizer'] = {'state': {}, 'param_groups': last['optimizer']['param_groups']}
    torch.save(best0, control / 'best.pt')
    for name in ('COMPLETE.json', 'TRAINING_COMPLETE.json'):
        payload = json.loads((control / name).read_text())
        payload['best_epoch'] = 0
        payload['best_student_dice'] = payload['initial_w0_dice']
        (control / name).write_text(json.dumps(payload))
    model = UNet(1, channels=(2, 4), variant='standard')
    model.load_state_dict(initial)
    bn = FrozenBNRunningStats(model)
    report = evaluate(model, study['val'], study['train'], 1, torch.device('cpu'),
                      bn, DiceBCELoss(), 'best')
    shutil.rmtree(control / 'qualitative' / 'best')
    (control / 'qualitative_best.json').unlink()
    export_qualitative(control, study['val'], report, 'best')
    (control / 'best_metrics.json').write_text(json.dumps(serial_report(report)))

    result = audit.audit_dropout_study(
        study['root'], expected=study['expected'],
        train_cases=study['train'], val_cases=study['val'])
    assert result['arm_results']['control']['complete']['best_epoch'] == 0
    assert result['arm_results']['control']['checkpoints']['best']['epoch'] == 0
    assert result['arm_results']['control']['phases']['final']['volumes'] == 1


def _mutate_and_reject(study, mutator, match=None):
    mutator(study)
    kwargs = {}
    if match is not None:
        kwargs['match'] = match
    with pytest.raises((ValueError, RuntimeError, AssertionError), **kwargs):
        audit.audit_dropout_study(
            study['root'], expected=study['expected'],
            train_cases=study['train'], val_cases=study['val'])


def test_reject_config_drift(study):
    def mutate(s):
        path = s['root'] / 'control' / 'config.json'
        cfg = json.loads(path.read_text())
        cfg['lr'] = 0.1
        path.write_text(json.dumps(cfg))
    _mutate_and_reject(study, mutate)


def test_reject_split_drift(study):
    def mutate(s):
        path = s['root'] / 'ordinary_dropout' / 'split_ids.json'
        split = json.loads(path.read_text())
        split['test_not_loaded'] = ['other']
        path.write_text(json.dumps(split))
    _mutate_and_reject(study, mutate)


def test_reject_initialization_expectation_drift(study):
    bad = copy.deepcopy(study['expected'])
    bad['initial_state'] = copy.deepcopy(bad['initial_state'])
    bad['initial_state']['head.weight'] = bad['initial_state']['head.weight'] + 1
    # Digest still points at old — validate_expected catches mismatch.
    with pytest.raises(ValueError, match='initialization digest'):
        audit.audit_dropout_study(
            study['root'], expected=bad,
            train_cases=study['train'], val_cases=study['val'])


def test_reject_mask_tamper(study):
    def mutate(s):
        path = s['root'] / 'ordinary_dropout' / 'streams' / 'epoch_01.json'
        rows = json.loads(path.read_text())
        rows[0]['dropout_mask_records'][0]['keep_mask_sha256'] = '0' * 64
        path.write_text(json.dumps(rows))
    _mutate_and_reject(study, mutate)


def test_reject_mask_shape_tamper(study):
    def mutate(s):
        path = s['root'] / 'ordinary_dropout' / 'streams' / 'epoch_01.json'
        rows = json.loads(path.read_text())
        rows[0]['dropout_mask_records'][0]['shape'] = [2, 4, 15, 16]
        path.write_text(json.dumps(rows))
    _mutate_and_reject(study, mutate)


def test_reject_mask_seed_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'streams' / 'epoch_01.json'
        rows = json.loads(path.read_text())
        rows[0]['dropout_mask_records'][0]['seed'] = 123456789
        path.write_text(json.dumps(rows))
    _mutate_and_reject(study, mutate)


def test_reject_common_stream_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'streams' / 'epoch_01.json'
        rows = json.loads(path.read_text())
        rows[0]['gate_hash'] = '0' * 64
        path.write_text(json.dumps(rows))
    _mutate_and_reject(study, mutate)


def test_reject_checkpoint_tensor_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'last.pt'
        payload = torch.load(path, map_location='cpu', weights_only=False)
        key = next(k for k in payload['model'] if k.endswith('weight') and payload['model'][k].ndim > 1)
        payload['model'][key] = payload['model'][key] + 1
        torch.save(payload, path)
    _mutate_and_reject(study, mutate)


def test_reject_bn_buffer_tamper(study):
    def mutate(s):
        path = s['root'] / 'ordinary_dropout' / 'last.pt'
        payload = torch.load(path, map_location='cpu', weights_only=False)
        key = next(iter(payload['frozen_bn']))
        payload['frozen_bn'][key] = payload['frozen_bn'][key] + 1
        payload['model'][key] = payload['model'][key] + 1
        torch.save(payload, path)
    _mutate_and_reject(study, mutate)


def test_reject_optimizer_step_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'last.pt'
        payload = torch.load(path, map_location='cpu', weights_only=False)
        for state in payload['optimizer']['state'].values():
            if torch.is_tensor(state['step']):
                state['step'] = state['step'].float() + 0.5
            else:
                state['step'] = float(state['step']) + 0.5
            break
        torch.save(payload, path)
    _mutate_and_reject(study, mutate)


def test_reject_optimizer_moment_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'last.pt'
        payload = torch.load(path, map_location='cpu', weights_only=False)
        for state in payload['optimizer']['state'].values():
            # Checkpoint auditor rejects negative second moments (not mere finite +1).
            state['exp_avg_sq'] = torch.full_like(state['exp_avg_sq'], -1.0)
            break
        torch.save(payload, path)
    _mutate_and_reject(study, mutate)


def test_reject_selected_epoch_history_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'COMPLETE.json'
        done = json.loads(path.read_text())
        done['best_epoch'] = 99
        path.write_text(json.dumps(done))
        # Keep TRAINING_COMPLETE in sync so identity check reaches epoch validation.
        (s['root'] / 'control' / 'TRAINING_COMPLETE.json').write_text(json.dumps(done))
    _mutate_and_reject(study, mutate)


def test_reject_probability_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'qualitative' / 'final' / 'va.npz'
        with np.load(path, allow_pickle=False) as values:
            prob = values['probability'].copy()
        prob = prob + 0.01
        np.savez_compressed(path, probability=prob.astype(np.float32))
    _mutate_and_reject(study, mutate)


def test_reject_patient_metric_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'final_metrics.json'
        metrics = json.loads(path.read_text())
        metrics['patients'][0]['dice'] = 0.0
        path.write_text(json.dumps(metrics))
    _mutate_and_reject(study, mutate)


def test_reject_slice_metric_tamper(study):
    def mutate(s):
        path = s['root'] / 'ordinary_dropout' / 'qualitative_final.json'
        qual = json.loads(path.read_text())
        qual['rows'][0]['tp'] = 10 ** 9
        path.write_text(json.dumps(qual))
    _mutate_and_reject(study, mutate)


def test_reject_missing_montage(study):
    def mutate(s):
        path = s['root'] / 'control' / 'qualitative' / 'best' / 'va_000.jpg'
        path.unlink()
    _mutate_and_reject(study, mutate)


def test_reject_missing_probability_file(study):
    def mutate(s):
        path = s['root'] / 'ordinary_dropout' / 'qualitative' / 'best' / 'va.npz'
        path.unlink()
    _mutate_and_reject(study, mutate)


def test_reject_failed_marker(study):
    def mutate(s):
        (s['root'] / 'PAIR_FAILED.json').write_text(json.dumps({'error': 'x'}))
    _mutate_and_reject(study, mutate)


def test_reject_symlink_escape(study, tmp_path):
    def mutate(s):
        target = s['tmp'] / 'outside.txt'
        target.write_text('secret')
        link = s['root'] / 'control' / 'config.json'
        link.unlink()
        link.symlink_to(target)
    _mutate_and_reject(study, mutate)


def test_reject_trusted_source_expectation_without_binding():
    with pytest.raises(ValueError):
        audit.validate_expected({
            'fixture_mode': 'production',
            'control_config': {'execution': audit.EXECUTION, 'arm': 'control',
                               'dropout_p': 0.0, 'fixture_mode': 'production',
                               'additional_epochs': 12, 'steps_per_epoch': 291,
                               'test_pixels_loaded': 0},
            'ordinary_dropout_config': {
                'execution': audit.EXECUTION, 'arm': 'ordinary_dropout',
                'dropout_p': 0.1, 'fixture_mode': 'production',
                'additional_epochs': 12, 'steps_per_epoch': 291,
                'test_pixels_loaded': 0},
            'parent_streams': {},
            'split': {'train': ['a'], 'validation': ['b'], 'test_not_loaded': ['c']},
            'initial_state': {},
            'initialization_sha256': audit.parameter_digest({}),
            'legacy_source_sha256': audit.LEGACY_SOURCE_SHA256,
            'w0_path': 'missing.pt',
            'reviewed_execution_sources': {'x': '0' * 64},
        })


def test_synthetic_cannot_claim_production(study):
    bad = copy.deepcopy(study['expected'])
    bad['production_status'] = True
    with pytest.raises(ValueError, match='production'):
        audit.audit_dropout_study(
            study['root'], expected=bad,
            train_cases=study['train'], val_cases=study['val'])


def test_w0_reproduction_model_moved_to_requested_device(study, monkeypatch):
    seen = []
    original = torch.nn.Module.to

    def tracked(self, *args, **kwargs):
        device = args[0] if args else kwargs.get('device')
        seen.append(torch.device(device) if device is not None else None)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, 'to', tracked)
    audit.audit_dropout_study(
        study['root'], expected=study['expected'],
        train_cases=study['train'], val_cases=study['val'], device='cpu')
    assert any(d == torch.device('cpu') for d in seen if d is not None)


def test_reject_missing_explicit_test_pixels_loaded(study):
    bad = copy.deepcopy(study['expected'])
    bad['control_config'].pop('test_pixels_loaded')
    with pytest.raises(ValueError, match='test_pixels_loaded'):
        audit.audit_dropout_study(
            study['root'], expected=bad,
            train_cases=study['train'], val_cases=study['val'])


def test_reject_epoch_report_metric_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'epoch_01.json'
        report = json.loads(path.read_text())
        report['patients'][0]['dice'] = 0.0
        path.write_text(json.dumps(report))
    _mutate_and_reject(study, mutate)


def test_reject_wrong_selected_epoch_with_plausible_metric(study):
    def mutate(s):
        for name in ('COMPLETE.json', 'TRAINING_COMPLETE.json'):
            path = s['root'] / 'control' / name
            done = json.loads(path.read_text())
            # Keep the true best dice, but point best_epoch at a non-selected epoch.
            alt = 0 if done['best_epoch'] != 0 else 1
            done['best_epoch'] = alt
            path.write_text(json.dumps(done))
    _mutate_and_reject(study, mutate)


def test_reject_aggregate_summary_tamper(study):
    def mutate(s):
        path = s['root'] / 'control' / 'final_metrics.json'
        metrics = json.loads(path.read_text())
        # Corrupt an aggregate field while leaving patient rows intact.
        for key in list(metrics['summary']):
            if key.endswith('patient_dice'):
                metrics['summary'][key] = 0.0
                break
        path.write_text(json.dumps(metrics))
    _mutate_and_reject(study, mutate)


def test_production_requires_known_load_production_data_not_echo_callback():
    cfg = {**audit.PRODUCTION_FIXED, 'execution': audit.EXECUTION,
           'arm': 'control', 'dropout_p': 0.0, 'fixture_mode': 'production',
           'split_hash': 'x', 'cache_inventory_sha256': 'y',
           'environment': {}, 'compute': {}}
    drop = copy.deepcopy(cfg)
    drop['arm'] = 'ordinary_dropout'
    drop['dropout_p'] = 0.1
    expected = {
        'fixture_mode': 'production',
        'control_config': cfg,
        'ordinary_dropout_config': drop,
        'parent_streams': {},
        'split': {'train': ['a'], 'validation': ['b'], 'test_not_loaded': ['c']},
        'initial_state': {},
        'initialization_sha256': audit.parameter_digest({}),
        'legacy_source_sha256': audit.LEGACY_SOURCE_SHA256,
        'w0_path': 'missing.pt',
        'reviewed_execution_sources': {'x': '0' * 64},
        'parent_binding_root': '/tmp',
        'production_cache_loader': lambda binding: {'train': [], 'validation': []},
    }
    with pytest.raises(ValueError, match='load_production_data|production_cache_loader'):
        audit.validate_expected(expected)
    expected.pop('production_cache_loader')
    with pytest.raises(ValueError, match='cache_root'):
        audit.validate_expected(expected)
    train = [_case('a', 1)]
    dirty = copy.deepcopy(train)
    dirty[0]['image'] = dirty[0]['image'] + 1
    with pytest.raises(ValueError, match='image tensor'):
        audit.compare_case_tensors(dirty, train, 'cache train')


def _production_expected_shell(study):
    """Valid-shaped production expectation; missing W0 fails after entry guards."""
    source = study['tmp'] / 'reviewed_exec_sources'
    source.mkdir(exist_ok=True)
    reviewed = source / 'synthetic_reviewed_runner.py'
    reviewed.write_text('# synthetic reviewed execution source\n')
    bad = copy.deepcopy(study['expected'])
    bad['fixture_mode'] = 'production'
    bad['parent_binding_root'] = str(study['tmp'] / 'parent')
    bad['cache_root'] = str(study['tmp'] / 'cache')
    bad['w0_path'] = str(study['tmp'] / 'missing_w0.pt')
    bad['legacy_source_sha256'] = audit.LEGACY_SOURCE_SHA256
    bad['source_root'] = str(source)
    bad['reviewed_execution_sources'] = {
        'synthetic_reviewed_runner.py': (
            'a' * 64  # valid-shaped digest; bind may fail later on mismatch/W0
        ),
    }
    for key, value in audit.PRODUCTION_FIXED.items():
        bad['control_config'][key] = value
        bad['ordinary_dropout_config'][key] = value
    bad['control_config']['fixture_mode'] = 'production'
    bad['ordinary_dropout_config']['fixture_mode'] = 'production'
    bad['control_config']['initialization_sha256'] = bad['initialization_sha256']
    bad['ordinary_dropout_config']['initialization_sha256'] = bad['initialization_sha256']
    return bad


def test_production_bind_calls_known_loader_monkeypatch_boundary(study, monkeypatch):
    """Synthetic tests may monkeypatch load_production_data only — no echo arg."""
    from campaigns.elva_20261127.dropout_parent_binding import case_tensor_inventory

    calls = []

    def fake_loader(parent_root, cache_root, *, environment, compute):
        calls.append((str(parent_root), str(cache_root)))
        return {
            'binding': {
                'parent_streams': study['expected']['parent_streams'],
                'split': study['expected']['split'],
                'config': study['expected']['control_config'],
                'parent_campaign_complete': False,
                'parent_control_complete': True,
                'parent_files': {},
            },
            'train': study['train'],
            'validation': study['val'],
            'actual_tensor_inventory': {
                'train': case_tensor_inventory(study['train']),
                'validation': case_tensor_inventory(study['val']),
            },
        }

    monkeypatch.setattr(audit, 'load_production_data', fake_loader)
    bad = _production_expected_shell(study)
    with pytest.raises(ValueError, match='W0|w0'):
        audit.audit_dropout_study(
            study['root'], expected=bad,
            train_cases=study['train'], val_cases=study['val'])
    assert calls == [(bad['parent_binding_root'], bad['cache_root'])]
    assert 'production_cache_loader' not in bad
    assert len(bad['reviewed_execution_sources']) > 0


@pytest.mark.parametrize('manifest,match', [
    ({}, 'nonempty'),
    ({'../escape.py': 'a' * 64}, 'traversal|relative|malformed'),
    ({'/abs/path.py': 'a' * 64}, 'relative'),
    ({'ok.py': 'ABC'}, 'SHA256|hex|64'),
    ({'ok.py': 'A' * 64}, 'SHA256|hex|64'),  # uppercase refused
    ({'ok.py': 123}, 'SHA256|hex|64'),
    (None, 'manifest'),
])
def test_reject_empty_or_malformed_reviewed_execution_sources(study, manifest, match):
    bad = _production_expected_shell(study)
    bad['reviewed_execution_sources'] = manifest
    with pytest.raises(ValueError, match=match):
        audit.validate_expected(bad)


def test_documents_optimizer_moment_boundary_not_arbitrary_tamper_proof(study):
    """Preserve semantic boundary: finite same-shaped +1 is not claimed caught.

    The failed 0650 report remains on disk for the finite+1 mutation attempt.
    Negative second-moment rejection remains valid semantic validation only.
    """
    result = audit.audit_dropout_study(
        study['root'], expected=study['expected'],
        train_cases=study['train'], val_cases=study['val'])
    text = result['optimizer_audit_boundary']
    assert 'cannot be detected' in text
    assert 'Negative second-moment' in text
    assert 'arbitrary tamper' in text.lower() or 'not arbitrary' in text.lower()


def _change_json(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize('name', ['epoch_zero.json', 'epoch_01.json',
                                  'best_metrics.json', 'final_metrics.json'])
@pytest.mark.parametrize('metric', ['val/false_positives_per_patient',
                                    'val/lesion_recall',
                                    'val/mean_foreground_fraction_pred'])
def test_reject_aggregate_corruption_across_epoch_and_phase_reports(
        study, name, metric):
    def mutate(s):
        _change_json(s['root'] / 'control' / name,
                     lambda data: data['summary'].__setitem__(metric, 123.0))
    _mutate_and_reject(study, mutate)


@pytest.mark.parametrize('key,value', [
    ('test_files_opened', 1), ('test_pixels_loaded', 1),
    ('w0_parameter_digest', 'wrong'), ('batches', 1),
])
def test_reject_preflight_evidence_not_reconciled(study, key, value):
    def mutate(s):
        _change_json(s['root'] / 'control' / 'preflight_binding.json',
                     lambda data: data.__setitem__(key, value))
    _mutate_and_reject(study, mutate)


@pytest.mark.parametrize('key,value', [
    ('config_sha256', 'wrong'), ('w0_parameter_digest', 'wrong'),
    ('qualitative_slices', 999), ('primary_endpoint', 'best'),
])
def test_reject_completion_identity_mismatch(study, key, value):
    def mutate(s):
        for name in ('COMPLETE.json', 'TRAINING_COMPLETE.json'):
            _change_json(s['root'] / 'control' / name,
                         lambda data: data.__setitem__(key, value))
    _mutate_and_reject(study, mutate)


@pytest.mark.parametrize('mutation', ['duplicate_image', 'wrong_phase', 'slice_dice'])
def test_reject_qualitative_manifest_identity(study, mutation):
    def mutate(s):
        def edit(data):
            if mutation == 'duplicate_image':
                data['rows'][1]['image'] = data['rows'][0]['image']
            elif mutation == 'wrong_phase':
                data['phase'] = 'best'
            else:
                data['rows'][0]['slice_dice'] = 0.999
        _change_json(s['root'] / 'control' / 'qualitative_final.json', edit)
    _mutate_and_reject(study, mutate)


def test_reject_extra_unbound_execution_source(study):
    def mutate(s):
        (s['root'] / 'unreviewed_training.py').write_text(
            '# synthetic unexpected source artifact\n')
    _mutate_and_reject(study, mutate)


def test_cuda_rng_equality_compares_tensor_values_not_list_truthiness():
    before = audit.capture_full_rng()
    before['cuda'] = [torch.arange(8, dtype=torch.uint8)]
    after = copy.deepcopy(before)
    audit.assert_rng_equal(before, after)
    after['cuda'][0][3] = 99
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit.assert_rng_equal(before, after)


@pytest.mark.parametrize('key', [
    'val/lesion_recall', 'val/false_positives_per_patient',
    'val/loss_patient_mean', 'best/val_dice',
])
def test_reject_history_numeric_drift_from_epoch_report(study, key):
    def mutate(s):
        _change_json(s['root'] / 'control' / 'history.json',
                     lambda rows: rows[0].__setitem__(key, 12.0))
    _mutate_and_reject(study, mutate)


@pytest.mark.parametrize('phase,prefix', [('best', 'best'), ('final', 'val')])
def test_reject_phase_loss_not_matching_saved_probabilities(study, phase, prefix):
    def mutate(s):
        _change_json(
            s['root'] / 'control' / f'{phase}_metrics.json',
            lambda data: data['summary'].__setitem__(
                f'{prefix}/loss_patient_mean', 12.0))
    _mutate_and_reject(study, mutate)


def test_stream_replay_verifies_masks_before_next_batch(study, monkeypatch):
    original_batches = audit.p.batches
    original_masks = audit.verify_batch_masks
    checked = {'masks': 0}

    def batches(*args, **kwargs):
        at_start = checked['masks']
        for index, value in enumerate(original_batches(*args, **kwargs)):
            assert checked['masks'] >= at_start + index, (
                'Full epoch tensors materialized before audit')
            yield value

    def masks(*args, **kwargs):
        result = original_masks(*args, **kwargs)
        checked['masks'] += 1
        return result

    monkeypatch.setattr(audit.p, 'batches', batches)
    monkeypatch.setattr(audit, 'verify_batch_masks', masks)
    audit.audit_dropout_study(
        study['root'], expected=study['expected'],
        train_cases=study['train'], val_cases=study['val'])
    assert checked['masks'] == 8

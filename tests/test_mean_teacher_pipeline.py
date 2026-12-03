"""Synthetic sequential-pair pipeline tests. No network, Modal, W&B, or real pixels."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_artifact_audit as audit
from campaigns.elva_20261127 import mean_teacher_pipeline as pipe
from campaigns.elva_20261127 import mean_teacher_runner as mtr
from fibroid.model import UNet


class BusySink(mtr.NullSink):
    def log(self, row):
        torch.rand(4)


def _case(pid, seed, depth=2, size=16):
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(depth, size, size, generator=g)
    labels = torch.zeros(depth, size, size, dtype=torch.uint8)
    labels[:, 5:10, 6:11] = 3
    return {
        'id': pid,
        'image': image,
        'labels': labels,
        'myoma': labels == 3,
        'voxel_ml': 0.01,
    }


def _synthetic_fixture(*, nonzero_consistency=True):
    torch.manual_seed(91)
    train = [_case('train', 1)]
    val = [_case('val', 2)]
    unlabeled = [{'id': 'unused', 'image': _case('unused', 3)['image'].clone()}]
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    if nonzero_consistency:
        initial['head.bias'].fill_(2.0)
    protocol = {
        'model_channels': [2, 4],
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'epochs': 2,
        'batch_size': 2,
        'steps_per_epoch': 2,
        'seed': 0,
        'consistency_ramp_epochs': 3,
        'confidence': 0.8,
        'ema_decay': 0.999,
        'noise_std': 0.03,
        'threshold': 0.5,
        'bn_mode': mtr.PRODUCTION_DEFAULTS['bn_mode'],
    }
    partition = {
        'train_ids': ['train'],
        'validation_ids': ['val'],
        'unused_training_ids': ['unused'],
        'test_not_loaded': ['test'],
    }
    parent = pipe.build_parent_labeled_streams_from_cases(
        train, {**protocol, **partition, 'seed': 0})
    environment = {'torch': torch.__version__, 'numpy': np.__version__, 'synthetic': True}
    compute = {'device': 'cpu', 'synthetic_fixture': True}
    source_provenance = {
        'pipeline_module': 'mean_teacher_pipeline.py',
        'helper_note': 'synthetic_local_preparation_only',
        'sha256': 'synthetic' + '0' * 55,
    }
    expected, initial = pipe.build_pair_expected(
        fixture_mode='synthetic',
        initial_state=initial,
        partition=partition,
        parent_labeled_streams=parent,
        source_provenance=source_provenance,
        environment=environment,
        compute=compute,
        synthetic_protocol=protocol,
        forbid_w0=True,
        forbidden_w0_sha256='w0' + '0' * 61,
        require_nonzero_consistency=nonzero_consistency)
    return train, val, unlabeled, initial, expected


def test_happy_path_real_loops_auditor_and_rng_parity(tmp_path):
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    torch.rand(3)
    np.random.random()
    random.random()
    rng_before = mtr.capture_full_rng()

    result = pipe.run_mean_teacher_pair(
        tmp_path / 'study',
        train_cases=train,
        val_cases=val,
        unlabeled_cases=unlabeled,
        initial_state=initial,
        expected=expected,
        sink_factory=BusySink)
    rng_after = mtr.capture_full_rng()
    # torch ByteTensor / numpy key array cannot use bare == in a boolean context.
    assert torch.equal(rng_after['torch'], rng_before['torch'])
    before_np, after_np = rng_before['numpy'], rng_after['numpy']
    assert before_np[0] == after_np[0]
    assert np.array_equal(before_np[1], after_np[1])
    assert before_np[2:] == after_np[2:]
    assert rng_after['python'] == rng_before['python']
    if rng_before.get('cuda') is None:
        assert rng_after.get('cuda') is None
    else:
        assert rng_after.get('cuda') == rng_before.get('cuda')

    assert result['status'] == 'mean_teacher_pair_executed_and_audited'
    assert result['acceptance_marker'] is False
    assert result['launch_approval'] is False
    assert result['fixture_mode'] == 'synthetic'
    assert result['network']['pipeline_module_opens_sockets'] is False
    assert result['network']['injected_sink_may_network'] is True  # BusySink ≠ NullSink
    assert result['timings']['resource_measurement'] == 'synthetic_fixture_timings_not_production'
    assert 'historical EMA teacher' in result['ema_teacher_reconstruction_limit']
    assert result['missing_production_gates']
    assert result['update_counts']['control'] == 4
    assert result['update_counts']['mean_teacher'] == 4
    assert result['forward_counts']['control']['unlabeled_student_forwards'] == 0
    assert result['forward_counts']['mean_teacher']['unlabeled_student_forwards'] == 4
    assert result['forward_counts']['additional_mean_teacher_compute'][
        'unlabeled_teacher_forwards'] == 4

    control_root = Path(result['control_root'])
    mt_root = Path(result['mean_teacher_root'])
    for root in (control_root, mt_root):
        assert (root / 'COMPLETE.json').is_file()
        assert (root / 'best.pt').is_file()
        assert (root / 'last.pt').is_file()
        assert (root / 'best_metrics.json').is_file()
        assert (root / 'final_metrics.json').is_file()
        assert (root / 'qualitative_best.json').is_file()
        assert (root / 'qualitative_final.json').is_file()
        assert list((root / 'qualitative' / 'best').glob('*.jpg'))
        assert list((root / 'qualitative' / 'final').glob('*.jpg'))

    control_last = torch.load(control_root / 'last.pt', map_location='cpu', weights_only=False)
    mt_last = torch.load(mt_root / 'last.pt', map_location='cpu', weights_only=False)
    assert control_last['initialization_sha256'] == mt_last['initialization_sha256']
    assert control_last['initialization_sha256'] == expected['initialization_sha256']
    assert mtr.parameter_digest(control_last['student']) != mtr.parameter_digest(mt_last['student'])
    assert mtr.parameter_digest(mt_last['teacher']) != mtr.parameter_digest(mt_last['student'])

    for epoch in range(1, 3):
        ctrl = json.loads((control_root / 'streams' / f'epoch_{epoch:02d}.json').read_text())
        mt = json.loads((mt_root / 'streams' / f'epoch_{epoch:02d}.json').read_text())
        parent = expected['parent_labeled_streams'][str(epoch)]
        assert ctrl == mt == parent

    history = json.loads((mt_root / 'history.json').read_text())
    assert any(row['train/consistency_loss'] > 0 for row in history)
    assert not (Path(result['study_root']) / 'MEAN_TEACHER_AUDIT.json').exists()
    assert not (Path(result['study_root']) / 'AUDIT_PASSED').exists()
    assert result['audit']['status'] == 'mean_teacher_artifacts_checked'
    assert result['config_sha256']['control'] != result['config_sha256']['mean_teacher']
    assert expected['source_provenance']['sha256'] in str(result['source_provenance'])


def test_existing_study_roots_rejected_including_empty_and_dangling_symlink(tmp_path):
    train, val, unlabeled, initial, expected = _synthetic_fixture()

    nonempty = tmp_path / 'nonempty'
    nonempty.mkdir()
    (nonempty / 'stale.json').write_text('{}')
    with pytest.raises(RuntimeError, match='already exists'):
        pipe.run_mean_teacher_pair(
            nonempty, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=expected, sink_factory=BusySink)
    assert list(nonempty.iterdir()) == [nonempty / 'stale.json']

    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(RuntimeError, match='already exists'):
        pipe.run_mean_teacher_pair(
            empty, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=expected, sink_factory=BusySink)
    assert empty.is_dir() and list(empty.iterdir()) == []

    dangling = tmp_path / 'dangling'
    dangling.symlink_to(tmp_path / 'missing_target')
    with pytest.raises(RuntimeError, match='already exists'):
        pipe.run_mean_teacher_pair(
            dangling, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=expected, sink_factory=BusySink)
    assert dangling.is_symlink()


def test_config_initial_parent_membership_mismatch_before_side_effects(tmp_path):
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    study = tmp_path / 'study_cfg'

    bad = copy.deepcopy(expected)
    bad['control_config']['lr'] = 0.1
    with pytest.raises(Exception):
        pipe.run_mean_teacher_pair(
            study, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=bad, sink_factory=BusySink)
    assert not study.exists()

    bad_init = copy.deepcopy(initial)
    bad_init['head.weight'] = bad_init['head.weight'] + 1
    with pytest.raises(Exception):
        pipe.run_mean_teacher_pair(
            tmp_path / 'study_init', train_cases=train, val_cases=val,
            unlabeled_cases=unlabeled, initial_state=bad_init, expected=expected,
            sink_factory=BusySink)
    assert not (tmp_path / 'study_init').exists()

    bad_parent = copy.deepcopy(expected)
    bad_parent['parent_labeled_streams']['1'][0]['gate_hash'] = '0' * 64
    with pytest.raises(RuntimeError, match='Parent labeled'):
        pipe.run_mean_teacher_pair(
            tmp_path / 'study_parent', train_cases=train, val_cases=val,
            unlabeled_cases=unlabeled, initial_state=initial, expected=bad_parent,
            sink_factory=BusySink)
    assert not (tmp_path / 'study_parent').exists()

    dirty_train = copy.deepcopy(train)
    dirty_train[0] = {**train[0], 'id': 'not_in_partition'}
    with pytest.raises(Exception):
        pipe.run_mean_teacher_pair(
            tmp_path / 'study_membership', train_cases=dirty_train, val_cases=val,
            unlabeled_cases=unlabeled, initial_state=initial, expected=expected,
            sink_factory=BusySink)
    assert not (tmp_path / 'study_membership').exists()


@pytest.mark.parametrize('kind', ['empty', 'short', 'extra'])
def test_parent_stream_coverage_rejects_before_training(tmp_path, kind):
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    bad = copy.deepcopy(expected)
    if kind == 'empty':
        bad['parent_labeled_streams'] = {}
    elif kind == 'short':
        bad['parent_labeled_streams']['1'] = bad['parent_labeled_streams']['1'][:1]
    else:
        bad['parent_labeled_streams']['99'] = bad['parent_labeled_streams']['1']
    study = tmp_path / f'study_{kind}'
    with pytest.raises(RuntimeError):
        pipe.run_mean_teacher_pair(
            study, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=bad, sink_factory=BusySink)
    assert not study.exists()


def test_control_failure_stops_mean_teacher(tmp_path, monkeypatch):
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    calls = []

    def boom(*args, **kwargs):
        calls.append(kwargs.get('cfg', args[5] if len(args) > 5 else None))
        raise RuntimeError('control exploded')

    monkeypatch.setattr(mtr, 'train_arm', boom)
    study = tmp_path / 'study_control_fail'
    with pytest.raises(RuntimeError, match='control exploded'):
        pipe.run_mean_teacher_pair(
            study, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=expected, sink_factory=BusySink)
    assert len(calls) == 1
    assert calls[0]['arm'] == 'supervised_control'
    assert (study / pipe.PAIR_FAILURE_NAME).is_file()
    failure = json.loads((study / pipe.PAIR_FAILURE_NAME).read_text())
    assert failure['stage'] == 'control'
    assert failure['treatment_started'] is False
    assert failure['launch_approval'] is False
    assert not (study / 'mean_teacher').exists()


def test_audit_failure_refuses_acceptance(tmp_path, monkeypatch):
    train, val, unlabeled, initial, expected = _synthetic_fixture()

    def bad_audit(**kwargs):
        raise audit.AuditError('deliberate audit mismatch')

    monkeypatch.setattr(audit, 'audit_mean_teacher_study', bad_audit)
    study = tmp_path / 'study_audit_fail'
    with pytest.raises(audit.AuditError, match='deliberate audit mismatch'):
        pipe.run_mean_teacher_pair(
            study, train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=expected, sink_factory=BusySink)
    assert (study / 'supervised_control' / 'COMPLETE.json').is_file()
    assert (study / 'mean_teacher' / 'COMPLETE.json').is_file()
    failure = json.loads((study / pipe.PAIR_FAILURE_NAME).read_text())
    assert failure['stage'] == 'audit'
    assert failure['acceptance_marker'] is False
    assert not (study / 'AUDIT_PASSED').exists()
    assert not (study / 'MEAN_TEACHER_AUDIT.json').exists()


def test_synthetic_mode_never_yields_production_approval(tmp_path):
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    with pytest.raises(RuntimeError, match='production enforcement'):
        bad = copy.deepcopy(expected)
        bad['control_config']['enforce_production_identity'] = True
        bad['mean_teacher_config']['enforce_production_identity'] = True
        pipe.preflight_pair(
            tmp_path / 'never',
            train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
            initial_state=initial, expected=bad)
    # Builder itself refuses synthetic+production counts/budget.
    with pytest.raises(RuntimeError, match='cannot claim full production'):
        pipe.build_pair_expected(
            fixture_mode='synthetic',
            initial_state=initial,
            partition={
                'train_ids': [f'train_{i}' for i in range(51)],
                'unused_training_ids': [f'unused_{i}' for i in range(153)],
                'validation_ids': [f'val_{i}' for i in range(36)],
                'test_not_loaded': [f'test_{i}' for i in range(60)],
            },
            parent_labeled_streams=expected['parent_labeled_streams'],
            source_provenance=expected['source_provenance'],
            environment=expected['environment'],
            compute=expected['compute'],
            synthetic_protocol={
                'epochs': 12, 'steps_per_epoch': 291, 'batch_size': 16,
                'model_channels': [2, 4], 'seed': 0,
            })


def test_source_and_config_hash_propagation(tmp_path):
    from fibroid import paired_continuation as p
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    result = pipe.run_mean_teacher_pair(
        tmp_path / 'study_hashes',
        train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
        initial_state=initial, expected=expected, sink_factory=mtr.NullSink)
    assert result['source_provenance'] == expected['source_provenance']
    assert result['network']['pipeline_module_opens_sockets'] is False
    assert result['network']['injected_sink_may_network'] is False
    control_cfg = json.loads((Path(result['control_root']) / 'config.json').read_text())
    mt_cfg = json.loads((Path(result['mean_teacher_root']) / 'config.json').read_text())
    assert control_cfg['source_provenance'] == expected['source_provenance']
    assert mt_cfg['source_provenance'] == expected['source_provenance']
    assert control_cfg['environment'] == expected['environment']
    assert mt_cfg['compute'] == expected['compute']
    assert result['config_sha256']['control'] == p.json_sha(control_cfg)
    assert result['config_sha256']['mean_teacher'] == p.json_sha(mt_cfg)


def test_production_cannot_disable_forbid_w0_or_nonzero_consistency():
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    partition = {
        'train_ids': [f'train_{i}' for i in range(51)],
        'unused_training_ids': [f'unused_{i}' for i in range(153)],
        'validation_ids': [f'val_{i}' for i in range(36)],
        'test_not_loaded': [f'test_{i}' for i in range(60)],
    }
    parent_config = {
        **partition,
        'initialization': 'random',
        'pretrained': False,
        'initialization_sha256': expected['initialization_sha256'],
        'environment': expected['environment'],
        'compute': expected['compute'],
        'epochs': 12,
        'steps_per_epoch': 291,
        'batch_size': 16,
    }
    # Parent streams need 12 epochs for production; reuse synthetic builder shape
    # only to exercise the guard (full production parent binding is out of lease).
    parent_streams = {str(i): expected['parent_labeled_streams']['1'] for i in range(1, 13)}
    with pytest.raises(RuntimeError, match='cannot disable forbid_w0'):
        pipe.build_pair_expected(
            fixture_mode='production',
            initial_state=initial,
            partition=partition,
            parent_labeled_streams=parent_streams,
            source_provenance=expected['source_provenance'],
            environment=expected['environment'],
            compute=expected['compute'],
            parent_config=parent_config,
            parent_evidence_file_sha256={'x': '0' * 64},
            forbid_w0=False,
            require_nonzero_consistency=True)
    with pytest.raises(RuntimeError, match='cannot disable nonzero-consistency'):
        pipe.build_pair_expected(
            fixture_mode='production',
            initial_state=initial,
            partition=partition,
            parent_labeled_streams=parent_streams,
            source_provenance=expected['source_provenance'],
            environment=expected['environment'],
            compute=expected['compute'],
            parent_config=parent_config,
            parent_evidence_file_sha256={'x': '0' * 64},
            forbid_w0=True,
            require_nonzero_consistency=False)


def test_no_label_leakage_into_unlabeled_cases(tmp_path):
    train, val, unlabeled, initial, expected = _synthetic_fixture()
    assert set(unlabeled[0]) == {'id', 'image'}
    result = pipe.run_mean_teacher_pair(
        tmp_path / 'study_leak',
        train_cases=train, val_cases=val, unlabeled_cases=unlabeled,
        initial_state=initial, expected=expected, sink_factory=mtr.NullSink)
    assert result['audit']['mean_teacher']['unlabeled_stream_evidence']['active'] is True
    assert set(unlabeled[0]) == {'id', 'image'}

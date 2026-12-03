"""Synthetic Dropout pipeline composition tests. No MRI, Modal, W&B, or launch."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import audit_dropout as audit
from campaigns.elva_20261127 import dropout_pipeline as pipe
from campaigns.elva_20261127 import dropout_runner as runner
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


def _fixture(tmp_path):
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
        'initialization_sha256': runner.parameter_digest(initial),
        'matched_dropout_seed': 0,
    }
    streams = runner.build_parent_streams_from_cases(
        train, runner.build_dropout_config(
            base, arm='control', fixture_mode='synthetic',
            synthetic_overrides=overrides))
    expected = pipe.build_synthetic_expected(
        parent_control_config=base, parent_streams=streams, split=split,
        initial_state=initial, synthetic_overrides=overrides)
    return {
        'train': train, 'val': val, 'split': split, 'base': base,
        'streams': streams, 'overrides': overrides, 'initial': initial,
        'expected': expected, 'w0': w0, 'tmp': tmp_path,
    }


def test_staging_import_has_no_modal():
    source = Path(pipe.__file__).read_text()
    assert 'import modal' not in source and 'from modal' not in source
    assert not hasattr(pipe, 'app') and not hasattr(pipe, 'launch')


def test_happy_path_tiny_train_full_audit_and_hashes(tmp_path):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    result = pipe.run_dropout_pipeline(
        study,
        train_cases=fx['train'], val_cases=fx['val'],
        parent_control_config=fx['base'], parent_streams=fx['streams'],
        split=fx['split'], expected=fx['expected'],
        synthetic_overrides=fx['overrides'], w0_state=fx['initial'], device='cpu')
    assert result['status'] == 'ordinary_dropout_pipeline_executed_and_audited_local_preparation'
    assert result['launch_approval'] is False
    assert result['acceptance_marker'] is False
    assert (study / pipe.COMPLETE_NAME).is_file()
    assert not (study / pipe.FAILED_NAME).exists()
    results = study / pipe.RESULTS_NAME
    assert (results / 'pair_preflight.json').is_file()
    for arm in runner.ARMS:
        folder = results / arm
        assert (folder / 'best.pt').is_file() and (folder / 'last.pt').is_file()
        for phase in ('best', 'final'):
            qual = json.loads((folder / f'qualitative_{phase}.json').read_text())
            assert qual['n_slices'] == sum(len(c['image']) for c in fx['val'])
            for row in qual['rows']:
                path = folder / row['image']
                assert path.is_file()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                assert len(digest) == 64
    audit_result = result['audit']
    assert audit_result['status'] == 'dropout_artifacts_checked_local_preparation'
    assert set(audit_result['arms']) == set(runner.ARMS)


def test_auditor_runs_after_both_arms_and_rejects_corrupt_probability(tmp_path):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    order = []
    real_pair = runner.run_dropout_pair
    real_audit = audit.audit_dropout_study

    def wrapped_pair(*args, **kwargs):
        order.append('pair')
        return real_pair(*args, **kwargs)

    def wrapped_audit(*args, **kwargs):
        order.append('audit')
        root = Path(args[0] if args else kwargs['study_root'])
        assert (root / 'control').is_dir() and (root / 'ordinary_dropout').is_dir()
        target = next((root / 'control' / 'qualitative' / 'final').glob('*.npz'))
        with np.load(target, allow_pickle=False) as values:
            data = {k: values[k].copy() for k in values.files}
        data['probability'] = data['probability'] + 0.25
        np.savez(target, **data)
        return real_audit(*args, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(runner, 'run_dropout_pair', wrapped_pair)
    monkeypatch.setattr(audit, 'audit_dropout_study', wrapped_audit)
    try:
        with pytest.raises(ValueError):
            pipe.run_dropout_pipeline(
                study,
                train_cases=fx['train'], val_cases=fx['val'],
                parent_control_config=fx['base'], parent_streams=fx['streams'],
                split=fx['split'], expected=fx['expected'],
                synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    finally:
        monkeypatch.undo()
    assert order == ['pair', 'audit']
    assert (study / pipe.FAILED_NAME).is_file()
    assert not (study / pipe.COMPLETE_NAME).exists()
    assert json.loads((study / pipe.FAILED_NAME).read_text())['stage'] == 'audit'


def test_corrupt_stream_rejected_without_complete(tmp_path):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    real_audit = audit.audit_dropout_study

    def wrapped_audit(root, **kwargs):
        stream = Path(root) / 'control' / 'streams' / 'epoch_01.json'
        rows = json.loads(stream.read_text())
        # Concrete identity drift the auditor's parent/live common-stream compare rejects.
        rows[0] = copy.deepcopy(rows[0])
        rows[0]['identities'] = [['not_in_train', 0]] * len(rows[0]['identities'])
        rows[0]['indices'] = [999] * len(rows[0]['indices'])
        stream.write_text(json.dumps(rows))
        return real_audit(root, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(audit, 'audit_dropout_study', wrapped_audit)
    try:
        with pytest.raises(ValueError):
            pipe.run_dropout_pipeline(
                study,
                train_cases=fx['train'], val_cases=fx['val'],
                parent_control_config=fx['base'], parent_streams=fx['streams'],
                split=fx['split'], expected=fx['expected'],
                synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    finally:
        monkeypatch.undo()
    assert (study / pipe.FAILED_NAME).is_file()
    assert not (study / pipe.COMPLETE_NAME).exists()
    assert json.loads((study / pipe.FAILED_NAME).read_text())['stage'] == 'audit'


def test_corrupt_checkpoint_rejected_without_complete(tmp_path):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    real_audit = audit.audit_dropout_study

    def wrapped_audit(root, **kwargs):
        folder = Path(root) / 'ordinary_dropout'
        ckpt = folder / 'last.pt'
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        key = next(iter(payload['model']))
        payload['model'][key] = payload['model'][key] + 1
        torch.save(payload, ckpt)
        return real_audit(root, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(audit, 'audit_dropout_study', wrapped_audit)
    try:
        with pytest.raises(ValueError):
            pipe.run_dropout_pipeline(
                study,
                train_cases=fx['train'], val_cases=fx['val'],
                parent_control_config=fx['base'], parent_streams=fx['streams'],
                split=fx['split'], expected=fx['expected'],
                synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    finally:
        monkeypatch.undo()
    assert (study / pipe.FAILED_NAME).is_file()
    assert not (study / pipe.COMPLETE_NAME).exists()


def test_output_collision_refused_before_train(tmp_path):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    study.mkdir()
    with pytest.raises(ValueError, match='already exists'):
        pipe.run_dropout_pipeline(
            study,
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])


def test_public_pipeline_refuses_production_fixture_mode(tmp_path):
    fx = _fixture(tmp_path)
    expected = copy.deepcopy(fx['expected'])
    expected['fixture_mode'] = 'production'
    with pytest.raises(ValueError, match='synthetic-only|run_production_pipeline'):
        pipe.run_dropout_pipeline(
            tmp_path / 'prod_public',
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=expected,
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])


def test_malformed_and_empty_source_manifest_refused(tmp_path):
    with pytest.raises(ValueError, match='nonempty|empty'):
        pipe.verify_reviewed_sources({}, tmp_path)
    with pytest.raises(ValueError, match='traversal|malformed|relative'):
        pipe.verify_reviewed_sources({'../escape.py': 'a' * 64}, tmp_path)
    with pytest.raises(ValueError, match='hex|SHA'):
        pipe.verify_reviewed_sources({'ok.py': 'not-a-hash'}, tmp_path)


def test_source_symlink_component_and_noncanonical_root_refused(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'real').mkdir()
    (source / 'real' / 'x.py').write_text('fixture')
    (source / 'alias').symlink_to(source / 'real', target_is_directory=True)
    digest = hashlib.sha256(b'fixture').hexdigest()
    with pytest.raises(ValueError, match='symlink|canonical|Canonical'):
        pipe.verify_reviewed_sources({'alias/x.py': digest}, source)
    alias_root = tmp_path / 'alias_root'
    alias_root.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match='symlink|canonical|Canonical'):
        pipe.verify_reviewed_sources({'real/x.py': digest}, alias_root)


@pytest.mark.parametrize('mutation', ['status', 'arms', 'optimizer'])
def test_incomplete_auditor_return_cannot_complete(tmp_path, monkeypatch, mutation):
    fx = _fixture(tmp_path)
    real = audit.audit_dropout_study

    def altered(*args, **kwargs):
        result = real(*args, **kwargs)
        if mutation == 'status':
            result['status'] = 'partial'
        elif mutation == 'arms':
            result['arms'] = {}
        else:
            result['optimizer_updates_performed_by_auditor'] = 1
        return result

    monkeypatch.setattr(audit, 'audit_dropout_study', altered)
    study = tmp_path / 'study'
    with pytest.raises(ValueError):
        pipe.run_dropout_pipeline(
            study,
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert not (study / pipe.COMPLETE_NAME).exists()
    assert (study / pipe.FAILED_NAME).is_file()


def test_failure_record_io_error_preserves_original(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)

    def original(*args, **kwargs):
        raise RuntimeError('ORIGINAL_TRAIN_FAILURE')

    def io_failure(*args, **kwargs):
        raise OSError('FAILURE_RECORD_IO')

    monkeypatch.setattr(runner, 'run_dropout_pair', original)
    monkeypatch.setattr(pipe, '_write_pipeline_failure', io_failure)
    with pytest.raises(RuntimeError, match='ORIGINAL_TRAIN_FAILURE') as caught:
        pipe.run_dropout_pipeline(
            tmp_path / 'study',
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert 'FAILURE_RECORD_IO' in getattr(
        caught.value, 'pipeline_failure_record_error', '')


def test_invalid_complete_renamed_not_unlinked(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    real_audit = audit.audit_dropout_study

    def wrapped_audit(*args, **kwargs):
        result = real_audit(*args, **kwargs)
        # Plant an authoritative COMPLETE before completion guards run.
        (study / pipe.COMPLETE_NAME).write_text('{"bogus": true}')
        result = copy.deepcopy(result)
        result['status'] = 'partial'
        return result

    monkeypatch.setattr(audit, 'audit_dropout_study', wrapped_audit)
    with pytest.raises(ValueError):
        pipe.run_dropout_pipeline(
            study,
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert not (study / pipe.COMPLETE_NAME).exists()
    rejected = list(study.glob('PIPELINE_COMPLETE_rejected_*.json'))
    assert len(rejected) == 1
    assert json.loads(rejected[0].read_text()) == {'bogus': True}
    assert (study / pipe.FAILED_NAME).is_file()


def test_wrong_legacy_source_refused_in_production_expected(tmp_path, monkeypatch):
    prepared = {
        'launch_approval': False, 'test_pixels_loaded': 0, 'writes': False,
        'initial_state': {'w': torch.ones(1)},
        'w0_path': tmp_path / 'w0.pt',
        'roots': {'parent': tmp_path / 'parent', 'cache': tmp_path / 'cache'},
        'binding': {
            'config': _archived_parent(
                {'train': ['t'], 'validation': ['v'], 'test_not_loaded': ['x']},
                tmp_path / 'w0.pt'),
            'parent_streams': {'1': []},
            'split': {'train': ['t'], 'validation': ['v'], 'test_not_loaded': ['x']},
            'cache_inventory': {'inventory_sha256': 'x'},
        },
    }
    monkeypatch.setattr(pipe, 'build_pair_configs', lambda *a, **k: (
        {'fixture_mode': 'production', 'additional_epochs': 12, 'steps_per_epoch': 291,
         'arm': 'control', 'dropout_p': 0.0},
        {'fixture_mode': 'production', 'additional_epochs': 12, 'steps_per_epoch': 291,
         'arm': 'ordinary_dropout', 'dropout_p': 0.1}))
    monkeypatch.setattr(pipe, 'verify_reviewed_sources', lambda *a, **k: '0' * 64)
    monkeypatch.setattr(pipe.p, 'source_digest', lambda: 'wrong' + '0' * 59)
    src = tmp_path / 'src'
    src.mkdir()
    with pytest.raises(ValueError, match='source'):
        pipe.build_production_expected(
            prepared=prepared,
            reviewed_execution_sources={'campaigns/elva_20261127/dropout_pipeline.py': 'a' * 64},
            source_root=src)


def test_production_sink_exact_identity_only():
    assert pipe.resolve_production_sink_factory(None) is pipe.production_sink_factory
    assert pipe.resolve_production_sink_factory(pipe.production_sink_factory) is pipe.production_sink_factory
    with pytest.raises(ValueError, match='exact production_sink_factory|aliases|lambdas'):
        pipe.resolve_production_sink_factory(runner.NullSink)
    with pytest.raises(ValueError, match='exact production_sink_factory|aliases|lambdas'):
        pipe.resolve_production_sink_factory(lambda out, cfg: None)
    # Same object identity is required; a wrapper is not accepted.
    def wrapper(out, cfg):
        return pipe.production_sink_factory(out, cfg)
    with pytest.raises(ValueError, match='exact production_sink_factory'):
        pipe.resolve_production_sink_factory(wrapper)
    assert pipe.resolve_synthetic_sink_factory(None) is runner.NullSink
    assert pipe.resolve_synthetic_sink_factory(runner.NullSink) is runner.NullSink


def test_train_failure_writes_pipeline_failed_not_complete(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'

    def boom(*args, **kwargs):
        raise RuntimeError('synthetic train failure')

    monkeypatch.setattr(runner, 'run_dropout_pair', boom)
    with pytest.raises(RuntimeError, match='synthetic train failure'):
        pipe.run_dropout_pipeline(
            study,
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert (study / pipe.FAILED_NAME).is_file()
    assert not (study / pipe.COMPLETE_NAME).exists()
    assert json.loads((study / pipe.FAILED_NAME).read_text())['stage'] == 'train'


def test_post_train_layout_failure_writes_pipeline_failed(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    real_pair = runner.run_dropout_pair

    def wrapped_pair(root, **kwargs):
        result = real_pair(root, **kwargs)
        (Path(root) / 'unexpected_meta.json').write_text('{}')
        return result

    monkeypatch.setattr(runner, 'run_dropout_pair', wrapped_pair)
    with pytest.raises(ValueError, match='Unexpected results entry'):
        pipe.run_dropout_pipeline(
            study,
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    failed = json.loads((study / pipe.FAILED_NAME).read_text())
    assert failed['stage'] == 'post_train_checks'
    assert not (study / pipe.COMPLETE_NAME).exists()


def test_completion_guard_failure_removes_complete_and_writes_failed(tmp_path, monkeypatch):
    fx = _fixture(tmp_path)
    study = tmp_path / 'study'
    real_audit = audit.audit_dropout_study

    def wrapped_audit(*args, **kwargs):
        result = real_audit(*args, **kwargs)
        result = copy.deepcopy(result)
        result['acceptance_marker_written'] = True
        return result

    monkeypatch.setattr(audit, 'audit_dropout_study', wrapped_audit)
    with pytest.raises(ValueError, match='acceptance'):
        pipe.run_dropout_pipeline(
            study,
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['base'], parent_streams=fx['streams'],
            split=fx['split'], expected=fx['expected'],
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert (study / pipe.FAILED_NAME).is_file()
    assert not (study / pipe.COMPLETE_NAME).exists()
    assert json.loads((study / pipe.FAILED_NAME).read_text())['stage'] == 'completion'


def test_production_entry_uses_prepare_production_data_only(tmp_path, monkeypatch):
    calls = []

    def fake_prepare(*, environment, compute):
        calls.append((environment, compute))
        raise RuntimeError('stopped_after_known_boundary')

    measured_env = {'torch_threads': 4, 'machine': 'x86_64'}
    measured_compute = {'gpu': 'NVIDIA A10', 'cudnn_deterministic': True}
    monkeypatch.setattr(pipe.data, 'prepare_production_data', fake_prepare)
    monkeypatch.setattr(pipe, 'measure_runtime', lambda: (measured_env, measured_compute))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    (tmp_path / 'dropout_pipeline.py').write_text('x')
    digest = hashlib.sha256(b'x').hexdigest()
    with pytest.raises(RuntimeError, match='stopped_after_known_boundary'):
        pipe.run_production_pipeline(
            tmp_path / 'prod',
            reviewed_execution_sources={'dropout_pipeline.py': digest},
            source_root=tmp_path,
            device='cuda')
    assert calls == [(measured_env, measured_compute)]
    # Missing source fails before prepare; expectation is ValueError, not RuntimeError.
    with pytest.raises(ValueError, match='Missing reviewed'):
        pipe.run_production_pipeline(
            tmp_path / 'prod_missing',
            reviewed_execution_sources={'absent.py': 'b' * 64},
            source_root=tmp_path,
            device='cuda')
    assert len(calls) == 1


def test_production_refuses_cpu_device(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    (tmp_path / 'x.py').write_text('x')
    digest = hashlib.sha256(b'x').hexdigest()
    with pytest.raises(ValueError, match='CUDA|masquerade'):
        pipe.run_production_pipeline(
            tmp_path / 'cpu_prod',
            reviewed_execution_sources={'x.py': digest},
            source_root=tmp_path,
            device='cpu')

"""Synthetic artifact-audit tests. No real patients, Modal, W&B, or network."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_artifact_audit as audit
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


def _fixture(*, nonzero_consistency=True):
    """Tiny CPU fixture. Nonzero consistency uses confident teacher bias (supervisor pattern)."""
    torch.manual_seed(91)
    train = [_case('train', 1)]
    val = [_case('val', 2)]
    unlabeled = [{'id': 'unused', 'image': _case('unused', 3)['image'].clone()}]
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    if nonzero_consistency:
        # Synthetic confident teacher; not clinical efficacy or production initialization.
        initial['head.bias'].fill_(2.0)
    digest = mtr.parameter_digest(initial)
    base = {
        'train_ids': ['train'],
        'validation_ids': ['val'],
        'test_not_loaded': ['test'],
        'unused_training_ids': ['unused'],
        'pretrained': False,
        'initialization': 'random',
        'initialization_sha256': digest,
        'seed': 0,
        'model_channels': [2, 4],
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'epochs': 2,
        'batch_size': 2,
        'steps_per_epoch': 2,
        'consistency_ramp_epochs': 3,
        'confidence': 0.8,
        'ema_decay': 0.999,
        'noise_std': 0.03,
        'threshold': 0.5,
        'primary_endpoint': 'final_student',
        'bn_mode': mtr.PRODUCTION_DEFAULTS['bn_mode'],
    }
    control = {**base, 'arm': 'supervised_control', 'consistency_max_weight': 0.0}
    mean_teacher = {**base, 'arm': 'mean_teacher', 'consistency_max_weight': 1.0}
    expected = {
        'fixture_mode': 'synthetic',
        'initialization_sha256': digest,
        'initialization': 'random',
        'pretrained': False,
        'forbid_w0': True,
        'forbidden_w0_sha256': 'w0' + '0' * 61,
        'require_nonzero_consistency': nonzero_consistency,
        'control_config': control,
        'mean_teacher_config': mean_teacher,
    }
    return train, val, unlabeled, initial, expected


def _train_pair(tmp_path, train, val, unlabeled, initial, expected):
    control_out = tmp_path / 'supervised_control'
    mt_out = tmp_path / 'mean_teacher'
    mtr.train_arm(
        train, val, unlabeled, initial, control_out, expected['control_config'],
        sink_factory=BusySink)
    mtr.train_arm(
        train, val, unlabeled, initial, mt_out, expected['mean_teacher_config'],
        sink_factory=BusySink)
    parent = {
        str(i): json.loads((control_out / 'streams' / f'epoch_{i:02d}.json').read_text())
        for i in range(1, expected['control_config']['epochs'] + 1)
    }
    expected = copy.deepcopy(expected)
    expected['parent_labeled_streams'] = parent
    return control_out, mt_out, expected


@pytest.fixture(scope='module')
def completed_study(tmp_path_factory):
    root = tmp_path_factory.mktemp('mt_audit_study')
    train, val, unlabeled, initial, expected = _fixture(nonzero_consistency=True)
    control_out, mt_out, expected = _train_pair(
        root, train, val, unlabeled, initial, expected)
    history = json.loads((mt_out / 'history.json').read_text())
    assert any(r['train/consistency_loss'] > 0 for r in history)
    assert any(r['train/accepted_foreground_pixels'] > 0 for r in history)
    return {
        'train': train,
        'val': val,
        'unlabeled': unlabeled,
        'initial': initial,
        'expected': expected,
        'control_out': control_out,
        'mt_out': mt_out,
    }


def test_successful_audit_control_and_nonzero_mean_teacher(completed_study):
    result = audit.audit_mean_teacher_study(
        control_root=completed_study['control_out'],
        mean_teacher_root=completed_study['mt_out'],
        expected=completed_study['expected'],
        train_cases=completed_study['train'],
        val_cases=completed_study['val'],
        unlabeled_cases=completed_study['unlabeled'],
        initial_state=completed_study['initial'])
    assert result['status'] == 'mean_teacher_artifacts_checked'
    assert result['acceptance_marker'] is False
    assert result['launch_approval'] is False
    assert result['writes'] is False
    assert result['control']['forward_totals']['unlabeled_student'] == 0
    assert result['mean_teacher']['forward_totals']['unlabeled_student'] == 4
    assert result['mean_teacher']['unlabeled_stream_evidence']['active'] is True
    assert 'ema_teacher_reconstruction_limit' in result
    assert 'historical EMA teacher' in result['ema_teacher_reconstruction_limit']
    assert result['missing_production_gates']


def test_audit_never_calls_adamw_step_or_opens_test_files(completed_study, monkeypatch):
    steps = []
    real_adamw = torch.optim.AdamW.step

    def guarded_adamw(self, *args, **kwargs):
        steps.append('adamw')
        return real_adamw(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, 'step', guarded_adamw)
    opened = []
    real_load = np.load

    def tracking_load(*args, **kwargs):
        path = Path(args[0])
        opened.append(path.name)
        if path.name == 'test.npz':
            raise AssertionError('test patient opened during audit')
        return real_load(*args, **kwargs)

    monkeypatch.setattr(np, 'load', tracking_load)
    audit.audit_mean_teacher_study(
        control_root=completed_study['control_out'],
        mean_teacher_root=completed_study['mt_out'],
        expected=completed_study['expected'],
        train_cases=completed_study['train'],
        val_cases=completed_study['val'],
        unlabeled_cases=completed_study['unlabeled'],
        initial_state=completed_study['initial'])
    assert steps == []
    assert 'test.npz' not in opened


def test_probability_atol_must_be_finite_nonnegative_and_bounded():
    with pytest.raises(audit.AuditError, match='finite'):
        audit.validate_probability_atol(float('inf'))
    with pytest.raises(audit.AuditError, match='nonnegative'):
        audit.validate_probability_atol(-1e-9)
    with pytest.raises(audit.AuditError, match='bound'):
        audit.validate_probability_atol(audit.MAX_PROBABILITY_ATOL * 10)
    assert audit.validate_probability_atol(0.0) == 0.0


def test_missing_parent_streams_fail_closed(completed_study):
    expected = copy.deepcopy(completed_study['expected'])
    expected.pop('parent_labeled_streams')
    with pytest.raises(audit.AuditError, match='parent labeled-stream'):
        audit.audit_mean_teacher_study(
            control_root=completed_study['control_out'],
            mean_teacher_root=completed_study['mt_out'],
            expected=expected,
            train_cases=completed_study['train'],
            val_cases=completed_study['val'],
            unlabeled_cases=completed_study['unlabeled'],
            initial_state=completed_study['initial'],
            parent_labeled_streams=None)


def _clone_arm(src: Path, dst: Path):
    for path in src.rglob('*'):
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())


@pytest.mark.parametrize('fault', [
    'checkpoint_student',
    'teacher_schema',
    'optimizer_step',
    'bn_batches',
    'best_epoch_update_binding',
    'init_digest',
    'history_stream_hash',
    'manifest_forwards',
    'labeled_stream',
    'unlabeled_raw_fingerprint',
    'probability',
    'duplicate_slice_row',
    'missing_slice_image',
    'false_complete',
    'w0_init',
    'unbounded_atol',
])
def test_corruption_fail_closed(completed_study, tmp_path, fault):
    train, val, unlabeled, initial, expected = (
        completed_study['train'], completed_study['val'],
        completed_study['unlabeled'], completed_study['initial'],
        copy.deepcopy(completed_study['expected']))
    control_out = tmp_path / 'control'
    mt_out = tmp_path / 'mt'
    _clone_arm(completed_study['control_out'], control_out)
    _clone_arm(completed_study['mt_out'], mt_out)
    target = mt_out
    atol = 0.0

    if fault == 'checkpoint_student':
        ckpt = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        key = next(k for k, v in ckpt['student'].items() if torch.is_floating_point(v))
        ckpt['student'][key] = ckpt['student'][key] + 1
        torch.save(ckpt, target / 'last.pt')
    elif fault == 'teacher_schema':
        ckpt = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        key = next(k for k, v in ckpt['teacher'].items() if torch.is_floating_point(v))
        bad = ckpt['teacher'][key]
        ckpt['teacher'][key] = bad.reshape(-1)[:1].reshape(1)
        torch.save(ckpt, target / 'last.pt')
    elif fault == 'optimizer_step':
        ckpt = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        for state in ckpt['optimizer']['state'].values():
            state['step'] = torch.tensor(1)
            break
        torch.save(ckpt, target / 'last.pt')
    elif fault == 'bn_batches':
        ckpt = torch.load(target / 'last.pt', map_location='cpu', weights_only=False)
        for key, tensor in ckpt['student'].items():
            if 'num_batches_tracked' in key:
                ckpt['student'][key] = tensor + 1
        torch.save(ckpt, target / 'last.pt')
    elif fault == 'best_epoch_update_binding':
        ckpt = torch.load(target / 'best.pt', map_location='cpu', weights_only=False)
        # Keep best_epoch label but claim a mismatched actual epoch/updates.
        ckpt['epoch'] = cfg_epochs if (cfg_epochs := expected['mean_teacher_config']['epochs']) else 2
        ckpt['completed_updates'] = 0
        ckpt['next_epoch'] = ckpt['epoch'] + 1
        torch.save(ckpt, target / 'best.pt')
    elif fault == 'init_digest':
        expected['initialization_sha256'] = '0' * 64
        expected['control_config']['initialization_sha256'] = '0' * 64
        expected['mean_teacher_config']['initialization_sha256'] = '0' * 64
    elif fault == 'history_stream_hash':
        history = json.loads((target / 'history.json').read_text())
        history[0]['labeled_stream_sha256'] = '0' * 64
        (target / 'history.json').write_text(json.dumps(history))
    elif fault == 'manifest_forwards':
        manifest = json.loads((target / 'resume_manifest.json').read_text())
        manifest['forward_totals']['labeled_student'] = 0
        (target / 'resume_manifest.json').write_text(json.dumps(manifest))
    elif fault == 'labeled_stream':
        from fibroid.paired_continuation import json_sha
        stream = json.loads((target / 'streams' / 'epoch_01.json').read_text())
        stream[0]['identities'] = [['not_train', 0] for _ in stream[0]['identities']]
        stream[0]['indices'] = [999] * len(stream[0]['indices'])
        (target / 'streams' / 'epoch_01.json').write_text(json.dumps(stream))
        # Keep declared hashes matching corrupted bytes so failure is replay/parent.
        history = json.loads((target / 'history.json').read_text())
        history[0]['labeled_stream_sha256'] = json_sha(stream)
        (target / 'history.json').write_text(json.dumps(history))
        manifest = json.loads((target / 'resume_manifest.json').read_text())
        manifest['epochs']['1']['labeled_stream_sha256'] = history[0]['labeled_stream_sha256']
        (target / 'resume_manifest.json').write_text(json.dumps(manifest))
    elif fault == 'unlabeled_raw_fingerprint':
        from fibroid.paired_continuation import json_sha
        stream = json.loads((target / 'streams' / 'unlabeled_epoch_01.json').read_text())
        stream[0]['raw_image_fingerprint'] = '0' * 64
        (target / 'streams' / 'unlabeled_epoch_01.json').write_text(json.dumps(stream))
        history = json.loads((target / 'history.json').read_text())
        history[0]['unlabeled_stream_sha256'] = json_sha(stream)
        (target / 'history.json').write_text(json.dumps(history))
        manifest = json.loads((target / 'resume_manifest.json').read_text())
        manifest['epochs']['1']['unlabeled_stream_sha256'] = history[0]['unlabeled_stream_sha256']
        (target / 'resume_manifest.json').write_text(json.dumps(manifest))
    elif fault == 'probability':
        path = target / 'qualitative' / 'best' / 'val.npz'
        with np.load(path, allow_pickle=False) as archive:
            prob = archive['probability'].copy()
        prob = np.clip(prob + 0.25, 0, 1).astype(np.float32)
        np.savez_compressed(path, probability=prob)
    elif fault == 'duplicate_slice_row':
        qual = json.loads((target / 'qualitative_best.json').read_text())
        qual['rows'].append(copy.deepcopy(qual['rows'][0]))
        qual['n_slices'] = len(qual['rows'])
        (target / 'qualitative_best.json').write_text(json.dumps(qual))
    elif fault == 'missing_slice_image':
        rows = json.loads((target / 'qualitative_best.json').read_text())
        image = target / rows['rows'][0]['image']
        image.unlink()
    elif fault == 'false_complete':
        (target / 'COMPLETE.json').unlink()
        (target / 'TRAINING_COMPLETE.json').unlink()
        fake = {
            'status': 'complete',
            'arm': 'mean_teacher',
            'completed_epochs': 2,
            'completed_updates': 4,
            'expected_updates': 4,
            'best_epoch': 0,
            'best_student_dice': 0.0,
            'final_student_dice': 0.0,
            'initial_random_dice': 0.0,
            'primary_endpoint': 'final_student',
            'secondary_endpoint': 'best_student_epoch0_eligible',
            'initialization_sha256': expected['initialization_sha256'],
            'train_patients': 1,
            'unused_train_patients': 1,
            'test_pixels_loaded': 0,
            'config_sha256': '0' * 64,
            'compute_disclosure': {
                'labeled_student_forwards': 4,
                'unlabeled_student_forwards': 4,
                'unlabeled_teacher_forwards': 4,
            },
        }
        (target / 'COMPLETE.json').write_text(json.dumps(fake))
        (target / 'TRAINING_COMPLETE.json').write_text(json.dumps(fake))
        (target / 'final_metrics.json').unlink()
    elif fault == 'w0_init':
        expected['forbidden_w0_sha256'] = expected['initialization_sha256']
    elif fault == 'unbounded_atol':
        atol = float('inf')

    with pytest.raises(audit.AuditError):
        audit.audit_mean_teacher_study(
            control_root=control_out,
            mean_teacher_root=mt_out,
            expected=expected,
            train_cases=train,
            val_cases=val,
            unlabeled_cases=unlabeled,
            initial_state=initial,
            probability_atol=atol)
    assert not (mt_out / 'MEAN_TEACHER_AUDIT.json').exists()
    assert not (control_out / 'MEAN_TEACHER_AUDIT.json').exists()


def test_epoch0_empty_optimizer_accepted_by_auditor_helper():
    """Runner resume validator rejects empty epoch0 state; auditor must not."""
    model = UNet(1, channels=(2, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    payload = mtr.deep_optimizer_state(opt.state_dict())
    assert payload['state'] == {}
    audit._validate_optimizer_for_audit(
        payload,
        {'lr': 1e-3, 'weight_decay': 1e-4},
        completed_updates=0,
        n_parameters=sum(1 for _ in model.parameters()),
        reference_params=list(model.parameters()),
    )


@pytest.mark.parametrize('corruption', [
    'final_file_sha', 'final_student_digest', 'final_teacher_digest',
    'epoch_zero_sha', 'history_row_sha', 'checkpoint_artifact_digests',
    'optimizer_betas',
])
def test_manifest_checkpoint_provenance_fail_closed(completed_study, tmp_path, corruption):
    expected = copy.deepcopy(completed_study['expected'])
    control_out = tmp_path / 'control'
    mt_out = tmp_path / 'mt'
    _clone_arm(completed_study['control_out'], control_out)
    _clone_arm(completed_study['mt_out'], mt_out)
    manifest_path = mt_out / 'resume_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    final_key = str(expected['mean_teacher_config']['epochs'])
    if corruption == 'final_file_sha':
        manifest['epochs'][final_key]['last_file_sha256'] = '0' * 64
    elif corruption == 'final_student_digest':
        manifest['epochs'][final_key]['last_student_digest'] = '0' * 64
    elif corruption == 'final_teacher_digest':
        manifest['epochs'][final_key]['last_teacher_digest'] = '0' * 64
    elif corruption == 'epoch_zero_sha':
        manifest['epoch_zero_sha256'] = '0' * 64
    elif corruption == 'history_row_sha':
        manifest['epochs']['1']['history_row_sha256'] = '0' * 64
    else:
        checkpoint = torch.load(mt_out / 'last.pt', map_location='cpu', weights_only=False)
        if corruption == 'checkpoint_artifact_digests':
            checkpoint['artifact_digests'] = {'history_sha256': '0' * 64}
        else:
            checkpoint['optimizer']['param_groups'][0]['betas'] = (0.1, 0.2)
        torch.save(checkpoint, mt_out / 'last.pt')
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(audit.AuditError):
        audit.audit_mean_teacher_study(
            control_root=control_out, mean_teacher_root=mt_out, expected=expected,
            train_cases=completed_study['train'], val_cases=completed_study['val'],
            unlabeled_cases=completed_study['unlabeled'],
            initial_state=completed_study['initial'])


def test_synthetic_mode_rejects_production_count_claim():
    _train, _val, _unlabeled, initial, expected = _fixture()
    expected = copy.deepcopy(expected)
    expected['fixture_mode'] = 'synthetic'
    expected['control_config']['train_ids'] = [f't{i}' for i in range(51)]
    expected['control_config']['unused_training_ids'] = [f'u{i}' for i in range(153)]
    expected['control_config']['validation_ids'] = [f'v{i}' for i in range(36)]
    expected['control_config']['test_not_loaded'] = [f'x{i}' for i in range(60)]
    expected['control_config']['epochs'] = 12
    expected['control_config']['steps_per_epoch'] = 291
    with pytest.raises(audit.AuditError, match='Synthetic fixture_mode'):
        audit.distinguish_fixture_mode(expected['control_config'], expected)


def test_no_cli_acceptance_marker_helpers_exist():
    assert not hasattr(audit, 'main')
    assert not hasattr(audit, 'write_acceptance_marker')

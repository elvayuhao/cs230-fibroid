"""Local Mean Teacher / supervised-control runner for synthetic tests only.

Paired future study: same RANDOM initialization as the accepted efficiency
baseline (never full-data W0), 51 labeled / 153 unused TRAIN IDs, 36 validation
and 60 unopened test. Production wrapper, auditor, resource estimate and budget
gates are NOT implemented here. Not paid-launch approval.

Consistency adaptations (confidence mask, BN policy, shared geometry) come from
mean_teacher_core.py; see MEAN_TEACHER_PREPARATION.md. Equal optimizer updates
do NOT imply equal FLOPs: Mean Teacher adds unlabeled student + teacher forwards.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import uuid

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if (REPO / 'fibroid').is_dir():
    sys.path.insert(0, str(REPO))

from fibroid import paired_continuation as p
from fibroid.model import UNet
from fibroid.train import capture_rng, restore_rng

try:
    from campaigns.elva_20261127 import mean_teacher_core as mt
    from campaigns.elva_20261127.efficiency_runner import (
        parameter_digest, evaluate as efficiency_evaluate)
except ModuleNotFoundError:
    import mean_teacher_core as mt
    from efficiency_runner import parameter_digest, evaluate as efficiency_evaluate

EXECUTION = 'mean_teacher_local_v1'
PRODUCTION_LABELED = 51
PRODUCTION_UNUSED = 153
PRODUCTION_VALIDATION = 36
PRODUCTION_TEST = 60
PRODUCTION_DEFAULTS = {
    'model_channels': [32, 64, 128, 256],
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'batch_size': 16,
    'epochs': 12,
    'steps_per_epoch': 291,
    'seed': 0,
    'initialization': 'random',
    'pretrained': False,
    # Default table keeps Mean Teacher's production weight=1. Arm-specific
    # production identity uses production_consistency_max_weight(arm): control=0.
    'consistency_max_weight': 1.0,
    'consistency_ramp_epochs': 3,
    'confidence': 0.8,
    'ema_decay': 0.999,
    'noise_std': 0.03,
    'threshold': 0.5,
    'primary_endpoint': 'final_student',
    'bn_mode': 'train running statistics and affine on labeled only; unlabeled uses fixed_bn_stats; eval frozen',
}


def production_consistency_max_weight(arm):
    """Fixed two-arm production protocol: supervised_control=0, mean_teacher=1."""
    if arm == 'supervised_control':
        return 0.0
    if arm == 'mean_teacher':
        return 1.0
    raise RuntimeError(f'Unknown production arm: {arm!r}')



def capture_full_rng():
    """Torch/NumPy/CUDA via frozen helper, plus Python random (omitted there)."""
    state = capture_rng()
    state = {
        'torch': state['torch'],
        'numpy': state['numpy'],
        'cuda': state.get('cuda'),
        'python': random.getstate(),
    }
    return state


def restore_full_rng(state):
    payload = {'torch': state['torch'], 'numpy': state['numpy']}
    if 'cuda' in state:
        payload['cuda'] = state['cuda']
    restore_rng(payload)
    if 'python' in state:
        random.setstate(state['python'])


@contextmanager
def isolated_full_rng():
    state = capture_full_rng()
    try:
        yield
    finally:
        restore_full_rng(state)


def tensor_fingerprint(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(
        str(array.dtype).encode() + b'\0' + str(array.shape).encode() + b'\0' + array.tobytes()
    ).hexdigest()


def consistency_weight(completed_updates, steps_per_epoch, *, max_weight=1.0, ramp_epochs=3):
    """Linear ramp evaluated BEFORE the current update.

    weight = max_weight * min(1, completed_updates / (ramp_epochs * steps_per_epoch))
    """
    if (type(completed_updates) is not int or completed_updates < 0
            or type(steps_per_epoch) is not int or steps_per_epoch < 1
            or type(ramp_epochs) is not int or ramp_epochs < 1
            or not np.isfinite(max_weight) or max_weight < 0):
        raise ValueError('Invalid consistency ramp arguments')
    return float(max_weight * min(1.0, completed_updates / (ramp_epochs * steps_per_epoch)))


def deep_optimizer_state(state):
    """Independent optimizer state copy; avoid shallow tensor aliasing on resume."""
    out = {'state': {}, 'param_groups': copy.deepcopy(state['param_groups'])}
    for key, row in state['state'].items():
        out['state'][key] = {
            k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v))
            for k, v in row.items()
        }
    return out


def evaluate(model, val_cases, train_cases, device, phase):
    return efficiency_evaluate(model, val_cases, train_cases, device, phase)


def validate_protocol_config(cfg, initial):
    """Fail closed on protocol fields before any output root is created."""
    required = (
        'arm', 'train_ids', 'validation_ids', 'test_not_loaded', 'unused_training_ids',
        'pretrained', 'initialization', 'initialization_sha256', 'seed', 'model_channels',
        'lr', 'weight_decay', 'epochs', 'batch_size', 'steps_per_epoch',
        'consistency_max_weight', 'consistency_ramp_epochs', 'confidence', 'ema_decay',
        'noise_std', 'threshold', 'primary_endpoint', 'bn_mode',
    )
    missing = [k for k in required if k not in cfg]
    if missing:
        raise RuntimeError(f'Missing required config keys: {missing}')
    if cfg['arm'] not in ('supervised_control', 'mean_teacher'):
        raise RuntimeError('Unknown arm')
    if cfg['pretrained'] is not False or cfg['initialization'] != 'random':
        raise RuntimeError('Initialization protocol mismatch')
    if parameter_digest(initial) != cfg['initialization_sha256']:
        raise RuntimeError('Random initialization changed')
    if (type(cfg['seed']) is not int or cfg['seed'] < 0
            or type(cfg['epochs']) is not int or cfg['epochs'] < 1
            or type(cfg['steps_per_epoch']) is not int or cfg['steps_per_epoch'] < 1
            or type(cfg['batch_size']) is not int or cfg['batch_size'] < 1):
        raise ValueError('Invalid optimizer budget/seed types')
    if (not isinstance(cfg['model_channels'], (list, tuple)) or len(cfg['model_channels']) < 1
            or any(type(c) is not int or c < 1 for c in cfg['model_channels'])):
        raise ValueError('Invalid model_channels')
    for key in ('lr', 'weight_decay', 'consistency_max_weight', 'confidence',
                'ema_decay', 'noise_std', 'threshold'):
        value = cfg[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f'Nonfinite/invalid {key}')
    if cfg['lr'] <= 0 or cfg['weight_decay'] < 0 or cfg['noise_std'] < 0:
        raise ValueError('lr/weight_decay/noise_std out of range')
    if not 0 <= cfg['consistency_max_weight'] <= 1:
        raise ValueError('consistency_max_weight out of range')
    if type(cfg['consistency_ramp_epochs']) is not int or cfg['consistency_ramp_epochs'] < 1:
        raise ValueError('Invalid consistency_ramp_epochs')
    if not 0.5 <= cfg['confidence'] <= 1:
        raise ValueError('confidence out of range')
    if not 0 <= cfg['ema_decay'] < 1:
        raise ValueError('ema_decay out of range')
    if not 0 < cfg['threshold'] < 1:
        raise ValueError('threshold out of range')
    if cfg['primary_endpoint'] != 'final_student':
        raise RuntimeError('Primary endpoint must be final_student')
    # Initial tensor schema: finite float parameters matching UNet channels.
    probe = UNet(1, channels=tuple(cfg['model_channels']))
    expected = probe.state_dict()
    if set(initial) != set(expected):
        raise RuntimeError('Initial state schema mismatch')
    for key, tensor in initial.items():
        ref = expected[key]
        if tuple(tensor.shape) != tuple(ref.shape) or tensor.dtype != ref.dtype:
            raise RuntimeError(f'Invalid initial tensor schema: {key}')
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
            raise RuntimeError(f'Nonfinite initial tensor: {key}')
    if cfg.get('enforce_production_identity'):
        # Shared production defaults stay exact; consistency weight is arm-specific
        # (control=0, Mean Teacher=1). Do not rewrite cfg or alter PRODUCTION_DEFAULTS.
        for key in ('model_channels', 'lr', 'weight_decay', 'batch_size', 'epochs',
                    'steps_per_epoch', 'seed', 'initialization', 'pretrained',
                    'consistency_ramp_epochs', 'confidence', 'ema_decay',
                    'noise_std', 'threshold', 'primary_endpoint', 'bn_mode'):
            if cfg[key] != PRODUCTION_DEFAULTS[key]:
                raise RuntimeError(f'Production identity mismatch: {key}')
        expected_weight = production_consistency_max_weight(cfg['arm'])
        if cfg['consistency_max_weight'] != expected_weight:
            raise RuntimeError(
                f'Production identity mismatch: consistency_max_weight '
                f'(arm {cfg["arm"]} requires {expected_weight})')
    if cfg.get('enforce_production_counts'):
        if (len(cfg['train_ids']) != PRODUCTION_LABELED
                or len(cfg['unused_training_ids']) != PRODUCTION_UNUSED
                or len(cfg['validation_ids']) != PRODUCTION_VALIDATION
                or len(cfg['test_not_loaded']) != PRODUCTION_TEST):
            raise RuntimeError('Production membership counts mismatch')


def check_membership(train, val, unlabeled, cfg):
    ids = [c['id'] for c in train]
    vids = [c['id'] for c in val]
    uids = [c['id'] for c in unlabeled]
    if (ids != cfg['train_ids'] or vids != cfg['validation_ids']
            or uids != cfg['unused_training_ids']
            or not ids or not vids
            or len(set(ids + vids + cfg['test_not_loaded'] + uids))
            != len(ids) + len(vids) + len(cfg['test_not_loaded']) + len(uids)
            or set(ids) & set(uids)
            or set(uids) & set(vids)
            or set(uids) & set(cfg['test_not_loaded'])
            or set(ids) & set(vids)
            or set(ids) & set(cfg['test_not_loaded'])
            or cfg['pretrained'] is not False
            or cfg['initialization'] != 'random'):
        raise RuntimeError('Label / unused / split / initialization leakage')
    for case in unlabeled:
        forbidden = set(case) - {'id', 'image'}
        if forbidden:
            raise RuntimeError(f'Unlabeled case carries forbidden keys: {sorted(forbidden)}')
        if 'image' not in case:
            raise RuntimeError('Unlabeled case missing image')


def _reject_id_before_pixels(pid, allowed):
    if pid not in allowed:
        raise RuntimeError(f'Rejected unlabeled identity before pixel access: {pid}')


def unlabeled_batches(unlabeled_cases, batch_size, epoch, seed, steps, allowed_ids):
    """Deterministic unused-TRAIN image-only sampler; private generators."""
    if min(batch_size, steps, epoch) < 1 or type(seed) is not int:
        raise ValueError('Invalid unlabeled sampler budget')
    allowed = set(allowed_ids)
    index = []
    for case_i, case in enumerate(unlabeled_cases):
        pid = case['id']
        _reject_id_before_pixels(pid, allowed)
        if set(case) != {'id', 'image'}:
            raise RuntimeError('Unlabeled sampler refuses non-image keys')
        image = case['image']
        if image.ndim != 3 or min(image.shape) < 1:
            raise ValueError('Invalid unlabeled image geometry')
        for z in range(int(image.shape[0])):
            index.append((case_i, z, pid))
    if not index:
        raise RuntimeError('Empty unlabeled index')
    generator = torch.Generator().manual_seed(seed * 100000 + epoch + 17)
    picks = [int(torch.randint(0, len(index), (1,), generator=generator).item())
             for _ in range(steps * batch_size)]
    for step in range(steps):
        batch_picks = picks[step * batch_size:(step + 1) * batch_size]
        images = []
        identities = []
        for pick in batch_picks:
            case_i, z, pid = index[pick]
            _reject_id_before_pixels(pid, allowed)
            slice_ = unlabeled_cases[case_i]['image'][z].float()
            if not torch.isfinite(slice_).all():
                raise FloatingPointError('Nonfinite unlabeled image')
            images.append(slice_[None])
            identities.append([pid, z])
        batch = torch.stack(images, 0)
        record = {
            'step': step,
            'epoch': epoch,
            'identities': identities,
            'indices': batch_picks,
            'indices_sha256': p.json_sha(batch_picks),
            'raw_image_fingerprint': tensor_fingerprint(batch),
            'mode': 'unused_train_image_only',
        }
        yield batch, record


class NullSink:
    """No-network sink for local tests; never creates W&B runs."""

    def __init__(self, out, config):
        self.out = Path(out)
        self.config = config
        p.atomic_write_json(self.out / 'wandb.json', {
            'id': None, 'mode': 'null_sink', 'network': False,
            'note': 'No W&B creation; production wrapper must inject a real sink later.',
        })

    def log(self, row):
        pass

    def finish(self, out, summary, best, rows):
        pass

    def fail(self):
        pass


def save_checkpoint(path, student, teacher, optimizer, cfg, epoch, best_epoch, best_dice,
                    completed_updates, labeled_rows, unlabeled_rows, *, artifact_digests=None):
    payload = {
        'student': student.state_dict(),
        'teacher': None if teacher is None else teacher.state_dict(),
        'optimizer': deep_optimizer_state(optimizer.state_dict()),
        'rng': capture_full_rng(),
        'config': cfg,
        'epoch': epoch,
        'next_epoch': epoch + 1,
        'best_epoch': best_epoch,
        'best_dice': best_dice,
        'completed_updates': completed_updates,
        'data_stream': {
            'mode': 'keyed_epoch_batch_plus_unused_image',
            'next_epoch': epoch + 1,
            'labeled_sha256': p.json_sha(labeled_rows),
            'unlabeled_sha256': p.json_sha(unlabeled_rows),
        },
        'initialization_sha256': cfg['initialization_sha256'],
        'bn_mode': cfg['bn_mode'],
        'primary_endpoint': cfg['primary_endpoint'],
        'resume_policy': 'last_only',
        'artifact_digests': artifact_digests,
    }
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def _validate_state_dict(state, reference, label):
    if state is None:
        raise RuntimeError(f'{label} state absent')
    if set(state) != set(reference):
        raise RuntimeError(f'{label} schema mismatch')
    for key, tensor in state.items():
        ref = reference[key]
        if tuple(tensor.shape) != tuple(ref.shape) or tensor.dtype != ref.dtype:
            raise RuntimeError(f'{label} tensor schema invalid: {key}')
        if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
            raise RuntimeError(f'{label} nonfinite tensor: {key}')


def _as_number(value):
    if torch.is_tensor(value):
        if value.numel() != 1 or not torch.isfinite(value).all():
            raise RuntimeError('Resume optimizer step invalid')
        return float(value.item())
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError('Resume optimizer step type invalid')
    if not np.isfinite(value):
        raise RuntimeError('Resume optimizer step nonfinite')
    return float(value)


def validate_optimizer_for_resume(opt, cfg, completed_updates, n_parameters):
    """Reject missing params, wrong LR, fractional/unequal steps, nonfinite moments."""
    if 'state' not in opt or 'param_groups' not in opt:
        raise RuntimeError('Resume optimizer schema invalid')
    if not opt['param_groups']:
        raise RuntimeError('Resume optimizer missing param_groups')
    for group in opt['param_groups']:
        if float(group['lr']) != float(cfg['lr']):
            raise RuntimeError('Resume optimizer lr mismatch')
        if float(group.get('weight_decay', -1)) != float(cfg['weight_decay']):
            raise RuntimeError('Resume optimizer weight_decay mismatch')
    state = opt['state']
    keys = set(state.keys())
    expected = set(range(n_parameters))
    if keys != expected:
        raise RuntimeError('Resume optimizer missing parameter state')
    if completed_updates == 0:
        if state:
            raise RuntimeError('Epoch0 optimizer unexpectedly has state')
        return
    for row in state.values():
        if 'step' not in row:
            raise RuntimeError('Resume optimizer missing step')
        sval = _as_number(row['step'])
        if not float(sval).is_integer():
            raise RuntimeError('Resume optimizer fractional step')
        if int(sval) != completed_updates:
            raise RuntimeError('Resume optimizer step count mismatch')
        for moment_key in ('exp_avg', 'exp_avg_sq'):
            if moment_key not in row:
                raise RuntimeError(f'Resume optimizer missing {moment_key}')
            moment = row[moment_key]
            if not torch.is_tensor(moment) or not torch.isfinite(moment).all():
                raise RuntimeError('Resume optimizer nonfinite moment')


def _file_sha(path):
    return p.file_sha256(path)


def write_resume_manifest(out, manifest):
    p.atomic_write_json(Path(out) / 'resume_manifest.json', manifest)


def _require_int_count(value, label):
    if type(value) is not int or isinstance(value, bool) or value < 0:
        raise RuntimeError(f'Invalid forward count: {label}')
    return value


def recompute_forward_totals_from_validated_history(history, out, cfg, through_epoch):
    """Exact cumulative labeled/unlabeled forwards from hash-validated history+streams.

    Manifest totals are never trusted alone. Zero-weight/control epochs must show
    unlabeled_path_active false and zero unlabeled student/teacher counts, with
    stream rows agreeing.
    """
    out = Path(out)
    if type(through_epoch) is not int or through_epoch < 0:
        raise RuntimeError('Invalid through_epoch for forward recompute')
    if through_epoch == 0:
        empty = {'labeled_student': 0, 'unlabeled_student': 0, 'unlabeled_teacher': 0}
        return empty, {}
    if len(history) < through_epoch:
        raise RuntimeError('History shorter than through_epoch')
    totals = {'labeled_student': 0, 'unlabeled_student': 0, 'unlabeled_teacher': 0}
    per_epoch = {}
    steps = cfg['steps_per_epoch']
    for i, row in enumerate(history[:through_epoch], start=1):
        disclosed = row.get('extra_forwards_disclosed')
        if not isinstance(disclosed, dict):
            raise RuntimeError(f'Missing extra_forwards_disclosed epoch {i}')
        labeled = _require_int_count(disclosed.get('labeled_student'), f'labeled epoch {i}')
        u_student = _require_int_count(
            disclosed.get('unlabeled_student'), f'unlabeled_student epoch {i}')
        u_teacher = _require_int_count(
            disclosed.get('unlabeled_teacher'), f'unlabeled_teacher epoch {i}')
        active = row.get('train/unlabeled_path_active')
        if type(active) is not bool:
            raise RuntimeError(f'Missing unlabeled_path_active epoch {i}')
        if labeled != steps:
            raise RuntimeError(f'Labeled forward count mismatch epoch {i}')
        unlabeled_path = out / 'streams' / f'unlabeled_epoch_{i:02d}.json'
        if not unlabeled_path.is_file():
            raise RuntimeError(f'Missing unlabeled stream epoch {i}')
        urows = json.loads(unlabeled_path.read_text())
        if len(urows) != steps:
            raise RuntimeError(f'Unlabeled stream length mismatch epoch {i}')
        active_rows = sum(1 for r in urows if r.get('unlabeled_path_active') is True)
        inactive_rows = sum(1 for r in urows if r.get('unlabeled_path_active') is False)
        if active_rows + inactive_rows != steps:
            raise RuntimeError(f'Unlabeled stream activity flags incomplete epoch {i}')
        if active:
            if u_student != steps or u_teacher != steps:
                raise RuntimeError(f'Active unlabeled forward count mismatch epoch {i}')
            if active_rows != steps:
                raise RuntimeError(f'Active unlabeled stream evidence mismatch epoch {i}')
        else:
            if u_student != 0 or u_teacher != 0:
                raise RuntimeError(f'Inactive unlabeled forwards must be zero epoch {i}')
            if active_rows != 0:
                raise RuntimeError(f'Inactive unlabeled stream must not be active epoch {i}')
        totals = {
            'labeled_student': totals['labeled_student'] + labeled,
            'unlabeled_student': totals['unlabeled_student'] + u_student,
            'unlabeled_teacher': totals['unlabeled_teacher'] + u_teacher,
        }
        per_epoch[i] = dict(totals)
    if totals['labeled_student'] != through_epoch * steps:
        raise RuntimeError('Cumulative labeled forward mismatch')
    return totals, per_epoch


def build_epoch_zero_manifest(out, cfg, best_student, best_epoch, best_dice):
    return {
        'config_sha256': p.json_sha(cfg),
        'epoch_zero_sha256': _file_sha(Path(out) / 'epoch_zero.json'),
        'best_file_sha256': _file_sha(Path(out) / 'best.pt'),
        'best_student_digest': parameter_digest(best_student),
        'best_epoch': best_epoch,
        'best_dice': best_dice,
        'epochs': {},
        'forward_totals': {
            'labeled_student': 0,
            'unlabeled_student': 0,
            'unlabeled_teacher': 0,
        },
    }


def update_manifest_after_epoch(
        manifest, out, cfg, epoch, history_row, student, teacher, *,
        best_student, best_epoch, best_dice, completed_updates, forward_totals):
    out = Path(out)
    entry = {
        'epoch_report_sha256': _file_sha(out / f'epoch_{epoch:02d}.json'),
        'labeled_stream_sha256': history_row['labeled_stream_sha256'],
        'unlabeled_stream_sha256': history_row['unlabeled_stream_sha256'],
        'history_row_sha256': p.json_sha(history_row),
        'last_file_sha256': _file_sha(out / 'last.pt'),
        'last_student_digest': parameter_digest(student.state_dict()),
        'last_teacher_digest': (
            None if teacher is None else parameter_digest(teacher.state_dict())),
        'best_file_sha256': _file_sha(out / 'best.pt'),
        'best_student_digest': parameter_digest(best_student),
        'best_epoch': best_epoch,
        'best_dice': best_dice,
        'completed_updates': completed_updates,
        'forward_totals': dict(forward_totals),
    }
    manifest = copy.deepcopy(manifest)
    manifest['epochs'][str(epoch)] = entry
    manifest['best_file_sha256'] = entry['best_file_sha256']
    manifest['best_student_digest'] = entry['best_student_digest']
    manifest['best_epoch'] = best_epoch
    manifest['best_dice'] = best_dice
    manifest['forward_totals'] = dict(forward_totals)
    write_resume_manifest(out, manifest)
    return manifest, entry


def validate_resume_artifacts(path, cfg, *, reference_student, reference_teacher=None,
                              n_parameters=None):
    """Validate full last-only resume provenance BEFORE any output mutation."""
    path = Path(path)
    out = path.parent
    if not path.is_file():
        raise RuntimeError('Resume checkpoint missing')
    if path.name != 'last.pt':
        raise RuntimeError('Resume policy is last_only; refuse best/other checkpoints')
    if (out / 'COMPLETE.json').is_file() or (out / 'TRAINING_COMPLETE.json').is_file():
        raise RuntimeError('Refusing resume into a completed output root')
    config_path = out / 'config.json'
    if not config_path.is_file():
        raise RuntimeError('Resume missing config.json')
    disk_cfg = json.loads(config_path.read_text())
    if disk_cfg != cfg:
        raise RuntimeError('Resume config.json mismatch')
    manifest_path = out / 'resume_manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError('Resume missing resume_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('config_sha256') != p.json_sha(cfg):
        raise RuntimeError('Resume manifest config digest mismatch')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if ckpt.get('config') != cfg:
        raise RuntimeError('Resume config mismatch')
    if ckpt.get('resume_policy', 'last_only') != 'last_only':
        raise RuntimeError('Unsupported resume policy')
    if ckpt.get('next_epoch') != ckpt.get('epoch', -1) + 1:
        raise RuntimeError('Resume epoch cursor invalid')
    if ckpt.get('initialization_sha256') != cfg['initialization_sha256']:
        raise RuntimeError('Resume initialization digest mismatch')
    epoch = ckpt['epoch']
    if type(epoch) is not int or epoch < 0 or epoch > cfg['epochs']:
        raise RuntimeError('Resume epoch out of range')
    if type(ckpt.get('completed_updates')) is not int:
        raise RuntimeError('Resume completed_updates invalid')
    if ckpt['completed_updates'] != epoch * cfg['steps_per_epoch']:
        raise RuntimeError('Resume completed_updates provenance mismatch')
    if ckpt['next_epoch'] > cfg['epochs'] + 1 or (
            epoch >= cfg['epochs'] and ckpt['next_epoch'] != cfg['epochs'] + 1):
        raise RuntimeError('Resume already complete or cursor invalid')
    if epoch >= cfg['epochs']:
        raise RuntimeError('Resume already complete')
    required = ('student', 'optimizer', 'rng', 'completed_updates', 'best_epoch', 'best_dice')
    for key in required:
        if key not in ckpt:
            raise RuntimeError(f'Resume missing {key}')
    if 'python' not in ckpt['rng']:
        raise RuntimeError('Resume RNG missing Python state')
    for key in ('torch', 'numpy'):
        if key not in ckpt['rng']:
            raise RuntimeError(f'Resume RNG missing {key}')
    _validate_state_dict(ckpt['student'], reference_student, 'student')
    if cfg['arm'] == 'mean_teacher':
        if ckpt.get('teacher') is None or reference_teacher is None:
            raise RuntimeError('Mean Teacher resume requires teacher state')
        _validate_state_dict(ckpt['teacher'], reference_teacher, 'teacher')
    elif ckpt.get('teacher') is not None:
        raise RuntimeError('Supervised control resume must not carry teacher weights')
    if type(n_parameters) is not int or n_parameters < 1:
        raise RuntimeError('n_parameters required for optimizer resume validation')
    validate_optimizer_for_resume(
        ckpt['optimizer'], cfg, ckpt['completed_updates'], n_parameters)
    best_path = out / 'best.pt'
    if not best_path.is_file():
        raise RuntimeError('Resume missing best.pt')
    best = torch.load(best_path, map_location='cpu', weights_only=False)
    if best.get('config') != cfg:
        raise RuntimeError('Best checkpoint config mismatch')
    if best.get('best_epoch') != ckpt['best_epoch'] or best.get('best_dice') != ckpt['best_dice']:
        raise RuntimeError('Best checkpoint provenance mismatch with last')
    if type(ckpt['best_epoch']) is not int or not (0 <= ckpt['best_epoch'] <= epoch):
        raise RuntimeError('best_epoch out of range for last-only resume')
    if not np.isfinite(ckpt['best_dice']):
        raise RuntimeError('best_dice nonfinite')
    _validate_state_dict(best['student'], reference_student, 'best_student')
    if not (out / 'epoch_zero.json').is_file():
        raise RuntimeError('Resume missing epoch_zero.json')
    if _file_sha(out / 'epoch_zero.json') != manifest.get('epoch_zero_sha256'):
        raise RuntimeError('Resume epoch_zero digest mismatch')
    if _file_sha(best_path) != manifest.get('best_file_sha256'):
        raise RuntimeError('Resume best checkpoint file digest mismatch')
    if parameter_digest(best['student']) != manifest.get('best_student_digest'):
        raise RuntimeError('Resume best student weight digest mismatch')
    if (manifest.get('best_epoch') != ckpt['best_epoch']
            or manifest.get('best_dice') != ckpt['best_dice']):
        raise RuntimeError('Resume manifest best cursor mismatch')
    history_path = out / 'history.json'
    if epoch == 0:
        if history_path.is_file() and json.loads(history_path.read_text()):
            raise RuntimeError('Epoch0 resume must not carry nonzero history')
        labeled_rows, unlabeled_rows = [], []
        recomputed_totals, _per_epoch = recompute_forward_totals_from_validated_history(
            [], out, cfg, 0)
        if manifest.get('forward_totals') != recomputed_totals:
            raise RuntimeError('Resume manifest top-level forward_totals mismatch')
    else:
        if not history_path.is_file():
            raise RuntimeError('Resume missing history.json')
        history = json.loads(history_path.read_text())
        if len(history) != epoch:
            raise RuntimeError('Resume history length mismatch')
        for i, row in enumerate(history, start=1):
            if row.get('epoch') != i:
                raise RuntimeError('Resume history not contiguous')
            report = out / f'epoch_{i:02d}.json'
            if not report.is_file():
                raise RuntimeError(f'Resume missing epoch report {i}')
            labeled_path = out / 'streams' / f'epoch_{i:02d}.json'
            unlabeled_path = out / 'streams' / f'unlabeled_epoch_{i:02d}.json'
            if not labeled_path.is_file() or not unlabeled_path.is_file():
                raise RuntimeError(f'Resume missing streams for epoch {i}')
            entry = manifest.get('epochs', {}).get(str(i))
            if entry is None:
                raise RuntimeError(f'Resume manifest missing epoch {i}')
            if _file_sha(report) != entry.get('epoch_report_sha256'):
                raise RuntimeError(f'Resume epoch report digest mismatch epoch {i}')
            if row.get('labeled_stream_sha256') != p.json_sha(json.loads(labeled_path.read_text())):
                raise RuntimeError(f'Resume labeled stream hash mismatch epoch {i}')
            if row.get('unlabeled_stream_sha256') != p.json_sha(json.loads(unlabeled_path.read_text())):
                raise RuntimeError(f'Resume unlabeled stream hash mismatch epoch {i}')
            if row.get('labeled_stream_sha256') != entry.get('labeled_stream_sha256'):
                raise RuntimeError(f'Resume manifest labeled stream mismatch epoch {i}')
            if row.get('unlabeled_stream_sha256') != entry.get('unlabeled_stream_sha256'):
                raise RuntimeError(f'Resume manifest unlabeled stream mismatch epoch {i}')
            if p.json_sha(row) != entry.get('history_row_sha256'):
                raise RuntimeError(f'Resume history row digest mismatch epoch {i}')
            if row.get('completed_updates') != i * cfg['steps_per_epoch']:
                raise RuntimeError(f'Resume history update cursor mismatch epoch {i}')
            if row.get('epoch_report_sha256') != entry.get('epoch_report_sha256'):
                raise RuntimeError(f'Resume history epoch report digest mismatch epoch {i}')
        # Recompute from validated history+streams; refuse trusted-but-wrong manifest counts.
        recomputed_totals, per_epoch_totals = recompute_forward_totals_from_validated_history(
            history, out, cfg, epoch)
        for i in range(1, epoch + 1):
            entry = manifest['epochs'][str(i)]
            stored = entry.get('forward_totals')
            if stored != per_epoch_totals[i]:
                raise RuntimeError(
                    f'Resume manifest epoch forward_totals mismatch epoch {i}')
        if manifest.get('forward_totals') != recomputed_totals:
            raise RuntimeError('Resume manifest top-level forward_totals mismatch')
        for newer in range(epoch + 1, cfg['epochs'] + 1):
            for rel in (
                f'epoch_{newer:02d}.json',
                f'streams/epoch_{newer:02d}.json',
                f'streams/unlabeled_epoch_{newer:02d}.json',
            ):
                if (out / rel).exists():
                    raise RuntimeError('Refuse resume rewind over newer epoch artifacts')
            if str(newer) in manifest.get('epochs', {}):
                raise RuntimeError('Refuse resume rewind over newer manifest epochs')
        labeled_rows = json.loads((out / 'streams' / f'epoch_{epoch:02d}.json').read_text())
        unlabeled_rows = json.loads(
            (out / 'streams' / f'unlabeled_epoch_{epoch:02d}.json').read_text())
        if ckpt['data_stream']['labeled_sha256'] != p.json_sha(labeled_rows):
            raise RuntimeError('Resume labeled stream changed')
        if ckpt['data_stream']['unlabeled_sha256'] != p.json_sha(unlabeled_rows):
            raise RuntimeError('Resume unlabeled stream changed')
        entry = manifest['epochs'][str(epoch)]
        if _file_sha(path) != entry.get('last_file_sha256'):
            raise RuntimeError('Resume last checkpoint file digest mismatch')
        if parameter_digest(ckpt['student']) != entry.get('last_student_digest'):
            raise RuntimeError('Resume last student digest mismatch')
        if cfg['arm'] == 'mean_teacher':
            if parameter_digest(ckpt['teacher']) != entry.get('last_teacher_digest'):
                raise RuntimeError('Resume last teacher digest mismatch')
        if entry.get('completed_updates') != ckpt['completed_updates']:
            raise RuntimeError('Resume manifest completed_updates mismatch')
        if entry.get('best_file_sha256') != manifest.get('best_file_sha256'):
            raise RuntimeError('Resume manifest best digest inconsistency')
    # Authoritative totals are recomputed; never continue from unchecked manifest counts.
    manifest = copy.deepcopy(manifest)
    manifest['forward_totals'] = recomputed_totals
    return ckpt, labeled_rows, unlabeled_rows, manifest


def restore_checkpoint(path, student, teacher, optimizer, cfg):
    ref_teacher = None if teacher is None else teacher.state_dict()
    n_parameters = sum(1 for _ in student.parameters())
    ckpt, labeled_rows, unlabeled_rows, manifest = validate_resume_artifacts(
        path, cfg, reference_student=student.state_dict(), reference_teacher=ref_teacher,
        n_parameters=n_parameters)
    student.load_state_dict(ckpt['student'])
    if teacher is not None:
        teacher.load_state_dict(ckpt['teacher'])
        teacher.requires_grad_(False)
        teacher.eval()
    optimizer.load_state_dict(deep_optimizer_state(ckpt['optimizer']))
    restore_full_rng(ckpt['rng'])
    return ckpt, manifest


def _collapse_flags(diagnostics, weight, *, unlabeled_path_active):
    """Teacher/confidence flags only when the unlabeled teacher path actually ran."""
    if not unlabeled_path_active or weight <= 0:
        return []
    flags = []
    if diagnostics['accepted_fraction'] == 0:
        flags.append('empty_confident_set')
    if diagnostics['teacher_foreground_fraction'] == 0:
        flags.append('teacher_foreground_collapse')
    if diagnostics['accepted_foreground_pixels'] == 0 and diagnostics['accepted_fraction'] > 0:
        flags.append('no_accepted_foreground')
    return flags


def _write_failure_record(out, payload, *, write_historical=False):
    """Always write a unique per-attempt record; historical FAILED.json only if allowed."""
    out = Path(out)
    stamp = time.strftime('%Y%m%dT%H%M%S')
    attempt = out / f'FAILED_attempt_{stamp}_{uuid.uuid4().hex[:8]}.json'
    p.atomic_write_json(attempt, payload)
    if write_historical:
        p.atomic_write_json(out / 'FAILED.json', payload)
    return attempt


def train_arm(train, val, unlabeled, initial, out, cfg, *, device='cpu',
              sink_factory=NullSink, resume_from=None, stop_after_epoch=None):
    """Shared production-shaped loop; tiny CPU fixtures via explicit config.

    stop_after_epoch is a local-test pause hook only; forbidden under
    enforce_production_identity. Paused runs write PAUSED.json, not COMPLETE.
    Resume is last.pt only; complete/invalid/missing provenance fails before writes.
    """
    caller_rng = capture_full_rng()
    owned_output_root = False
    may_write_failure = False
    out = Path(out)
    sink = None
    history = []
    completed_updates = 0
    total_labeled_forwards = 0
    total_unlabeled_student_forwards = 0
    total_unlabeled_teacher_forwards = 0

    try:
        check_membership(train, val, unlabeled, cfg)
        validate_protocol_config(cfg, initial)
        if cfg.get('enforce_production_identity') and stop_after_epoch is not None:
            raise RuntimeError('Production identity forbids stop_after_epoch')
        if stop_after_epoch is not None:
            if (type(stop_after_epoch) is not int or stop_after_epoch < 1
                    or stop_after_epoch > cfg['epochs']):
                raise ValueError('Invalid stop_after_epoch')

        explicit_resume = resume_from is not None
        # Build reference schemas without seeding global RNG yet.
        schema_student = UNet(1, channels=tuple(cfg['model_channels']))
        schema_teacher = mt.make_teacher(schema_student) if cfg['arm'] == 'mean_teacher' else None
        n_parameters = sum(1 for _ in schema_student.parameters())
        manifest = None

        if explicit_resume:
            resume_path = Path(resume_from)
            if not out.exists():
                raise RuntimeError('Resume requires existing output root')
            if resume_path.resolve().parent != out.resolve():
                raise RuntimeError('Resume path must live under the output root')
            # Full provenance validation BEFORE seeding, restore, logging or writes.
            validate_resume_artifacts(
                resume_path, cfg,
                reference_student=schema_student.state_dict(),
                reference_teacher=None if schema_teacher is None else schema_teacher.state_dict(),
                n_parameters=n_parameters)
        else:
            if out.exists():
                raise RuntimeError('No overwrite or implicit resume')
            out.mkdir(parents=True)
            (out / 'streams').mkdir()
            owned_output_root = True
            may_write_failure = True
            p.atomic_write_json(out / 'config.json', cfg)

        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        student = UNet(1, channels=tuple(cfg['model_channels'])).to(device)
        student.load_state_dict(initial, strict=True)
        teacher = mt.make_teacher(student) if cfg['arm'] == 'mean_teacher' else None
        optimizer = torch.optim.AdamW(
            student.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        criterion = p.DiceBCELoss()
        best_dice = None
        best_epoch = 0
        start_epoch = 1
        initial_dice = None

        if explicit_resume:
            ckpt, manifest = restore_checkpoint(resume_from, student, teacher, optimizer, cfg)
            completed_updates = int(ckpt['completed_updates'])
            best_dice = float(ckpt['best_dice'])
            best_epoch = int(ckpt['best_epoch'])
            start_epoch = int(ckpt['next_epoch'])
            history = json.loads((out / 'history.json').read_text()) if (out / 'history.json').is_file() else []
            zero = json.loads((out / 'epoch_zero.json').read_text())
            initial_dice = float(np.mean([r['dice'] for r in zero['patients']]))
            totals = manifest.get('forward_totals') or {}
            total_labeled_forwards = int(totals.get('labeled_student', 0))
            total_unlabeled_student_forwards = int(totals.get('unlabeled_student', 0))
            total_unlabeled_teacher_forwards = int(totals.get('unlabeled_teacher', 0))
            # First allowed disk mutation for a validated resume.
            may_write_failure = True
            if (out / 'PAUSED.json').is_file():
                (out / 'PAUSED.json').unlink()
        else:
            first = evaluate(student, val, train, device, 'val')
            best_dice = float(np.mean([r['dice'] for r in first['patients']]))
            initial_dice = best_dice
            best_epoch = 0
            p.atomic_write_json(out / 'epoch_zero.json', p.serial_report(first))
            save_checkpoint(out / 'best.pt', student, teacher, optimizer, cfg,
                            0, 0, best_dice, 0, [], [])
            manifest = build_epoch_zero_manifest(
                out, cfg, student.state_dict(), best_epoch, best_dice)
            write_resume_manifest(out, manifest)
            # Refresh best digest after manifest exists; best.pt already on disk.
            with isolated_full_rng():
                sink = sink_factory(out, cfg)
                sink.log({'epoch': 0, **p.numeric_summary(first), 'val/dice': initial_dice,
                          'train/supervised_loss': 0.0, 'train/consistency_loss': 0.0,
                          'train/consistency_weight': 0.0, 'completed_updates': 0})

        if sink is None:
            with isolated_full_rng():
                sink = sink_factory(out, cfg)

        final_report = None
        dice = best_dice
        for epoch in range(start_epoch, cfg['epochs'] + 1):
            start = time.monotonic()
            student.train()
            labeled_rows = []
            unlabeled_rows = []
            supervised_total = 0.0
            consistency_total = 0.0
            weight_total = 0.0
            accepted_fg = 0
            accepted_bg = 0
            accepted_frac_sum = 0.0
            teacher_fg_sum = 0.0
            collapse_events = []
            labeled_fps = []
            unlabeled_view_fps = []
            unlabeled_path_active = False

            labeled_iter = p.batches(
                train, 1, cfg['batch_size'], epoch, cfg['seed'], cfg['steps_per_epoch'])
            use_unlabeled = (
                cfg['arm'] == 'mean_teacher' and cfg['consistency_max_weight'] > 0)
            if use_unlabeled:
                if not unlabeled:
                    raise RuntimeError('Mean Teacher requires unused-TRAIN images')
                unlabeled_iter = unlabeled_batches(
                    unlabeled, cfg['batch_size'], epoch, cfg['seed'],
                    cfg['steps_per_epoch'], cfg['unused_training_ids'])
                unlabeled_path_active = True
            else:
                unlabeled_iter = None

            epoch_unlabeled_student = 0
            epoch_unlabeled_teacher = 0
            for step_i, (images, targets, row) in enumerate(labeled_iter):
                if any(pid not in cfg['train_ids'] for pid, z in row['identities']):
                    raise RuntimeError('Non-subset labeled training example')
                weight = consistency_weight(
                    completed_updates, cfg['steps_per_epoch'],
                    max_weight=cfg['consistency_max_weight'],
                    ramp_epochs=cfg['consistency_ramp_epochs'])
                optimizer.zero_grad(set_to_none=True)
                logits = student(images.to(device))
                total_labeled_forwards += 1
                supervised = criterion(logits, targets[:, :1].to(device))
                if not torch.isfinite(logits).all() or not torch.isfinite(supervised):
                    raise FloatingPointError('Nonfinite supervised forward')
                consistency = logits.new_zeros(())
                diagnostics = None
                u_record = {
                    'step': step_i,
                    'epoch': epoch,
                    'unlabeled_path_active': False,
                    'consistency_weight': weight,
                }
                if unlabeled_iter is not None:
                    u_images, raw_record = next(unlabeled_iter)
                    view_seed = int(cfg['seed'] * 1_000_000 + epoch * 10_000 + step_i)
                    student_view, teacher_view, common = mt.paired_unlabeled_views(
                        u_images.cpu(), seed=view_seed, noise_std=cfg['noise_std'])
                    with torch.no_grad():
                        teacher_logits = teacher(teacher_view.to(device))
                        teacher_prob = teacher_logits.sigmoid()
                    with mt.fixed_bn_stats(student):
                        consistency, diagnostics = mt.consistency_loss(
                            student(student_view.to(device)), teacher_prob,
                            confidence=cfg['confidence'])
                    if not torch.isfinite(consistency):
                        raise FloatingPointError('Nonfinite consistency')
                    epoch_unlabeled_student += 1
                    epoch_unlabeled_teacher += 1
                    total_unlabeled_student_forwards += 1
                    total_unlabeled_teacher_forwards += 1
                    u_record = {
                        **raw_record,
                        'unlabeled_path_active': True,
                        'view_seed': view_seed,
                        'student_view_fingerprint': tensor_fingerprint(student_view),
                        'teacher_view_fingerprint': tensor_fingerprint(teacher_view),
                        'common_geometry_fingerprint': tensor_fingerprint(common),
                        'teacher_probability_fingerprint': tensor_fingerprint(teacher_prob),
                        'consistency_weight': weight,
                        'diagnostics': diagnostics,
                    }
                    unlabeled_rows.append(u_record)
                    unlabeled_view_fps.append({
                        'raw': raw_record['raw_image_fingerprint'],
                        'student_view': u_record['student_view_fingerprint'],
                        'teacher_view': u_record['teacher_view_fingerprint'],
                        'common_geometry': u_record['common_geometry_fingerprint'],
                        'teacher_probability': u_record['teacher_probability_fingerprint'],
                    })
                else:
                    unlabeled_rows.append(u_record)

                if unlabeled_path_active:
                    loss = supervised + weight * consistency
                else:
                    loss = supervised
                loss.backward()
                p.assert_finite_gradients(student, f'epoch{epoch}')
                optimizer.step()
                p.assert_finite_parameters(student, f'epoch{epoch}')
                completed_updates += 1
                if teacher is not None:
                    mt.update_teacher(
                        student, teacher, completed_updates=completed_updates,
                        decay=cfg['ema_decay'])
                    if teacher.training or any(param.requires_grad for param in teacher.parameters()):
                        raise RuntimeError('Teacher left train-mode or requires_grad')
                    if any(param.grad is not None and torch.is_tensor(param.grad)
                           and param.grad.abs().sum() > 0 for param in teacher.parameters()):
                        raise RuntimeError('Teacher accumulated gradients')

                labeled_rows.append(row)
                labeled_fps.append(tensor_fingerprint(images))
                supervised_total += float(supervised.detach())
                consistency_total += float(consistency.detach()) if unlabeled_path_active else 0.0
                weight_total += weight if unlabeled_path_active else 0.0
                if unlabeled_path_active and diagnostics is not None:
                    accepted_fg += diagnostics['accepted_foreground_pixels']
                    accepted_bg += diagnostics['accepted_background_pixels']
                    accepted_frac_sum += diagnostics['accepted_fraction']
                    teacher_fg_sum += diagnostics['teacher_foreground_fraction']
                    for flag in _collapse_flags(
                            diagnostics, weight, unlabeled_path_active=True):
                        collapse_events.append({
                            'epoch': epoch, 'step': step_i, 'flag': flag,
                            'consistency_weight': weight, **diagnostics,
                        })

            if len(labeled_rows) != cfg['steps_per_epoch']:
                raise RuntimeError('Unequal labeled update budget')
            if unlabeled_path_active and len(unlabeled_rows) != cfg['steps_per_epoch']:
                raise RuntimeError('Unequal unlabeled update budget')
            if (not unlabeled_path_active
                    and len(unlabeled_rows) not in (0, cfg['steps_per_epoch'])):
                raise RuntimeError('Unexpected inactive unlabeled row count')

            p.atomic_write_json(out / 'streams' / f'epoch_{epoch:02d}.json', labeled_rows)
            p.atomic_write_json(
                out / 'streams' / f'unlabeled_epoch_{epoch:02d}.json', unlabeled_rows)

            report = evaluate(student, val, train, device, 'val')
            final_report = report
            dice = float(np.mean([r['dice'] for r in report['patients']]))
            p.atomic_write_json(out / f'epoch_{epoch:02d}.json', p.serial_report(report))
            if dice > best_dice:
                best_dice, best_epoch = dice, epoch
                save_checkpoint(
                    out / 'best.pt', student, teacher, optimizer, cfg,
                    epoch, best_epoch, best_dice, completed_updates,
                    labeled_rows, unlabeled_rows)
            save_checkpoint(
                out / 'last.pt', student, teacher, optimizer, cfg,
                epoch, best_epoch, best_dice, completed_updates,
                labeled_rows, unlabeled_rows)
            best_student_state = torch.load(
                out / 'best.pt', map_location='cpu', weights_only=False)['student']

            n_steps = len(labeled_rows)
            forward_totals = {
                'labeled_student': total_labeled_forwards,
                'unlabeled_student': total_unlabeled_student_forwards,
                'unlabeled_teacher': total_unlabeled_teacher_forwards,
            }
            row = {
                'epoch': epoch,
                'train/supervised_loss': supervised_total / n_steps,
                'train/consistency_loss': (
                    consistency_total / n_steps if unlabeled_path_active else 0.0),
                'train/consistency_weight_mean': (
                    weight_total / n_steps if unlabeled_path_active else 0.0),
                'train/accepted_foreground_pixels': accepted_fg if unlabeled_path_active else 0,
                'train/accepted_background_pixels': accepted_bg if unlabeled_path_active else 0,
                'train/accepted_fraction_mean': (
                    accepted_frac_sum / n_steps if unlabeled_path_active else 0.0),
                'train/teacher_foreground_fraction_mean': (
                    teacher_fg_sum / n_steps if unlabeled_path_active else 0.0),
                'train/collapse_events': len(collapse_events),
                'train/unlabeled_path_active': unlabeled_path_active,
                'val/dice': dice,
                'best/val_dice': best_dice,
                'best/epoch': best_epoch,
                'steps': n_steps,
                'completed_updates': completed_updates,
                'labeled_stream_sha256': p.json_sha(labeled_rows),
                'unlabeled_stream_sha256': p.json_sha(unlabeled_rows),
                'epoch_report_sha256': _file_sha(out / f'epoch_{epoch:02d}.json'),
                'labeled_input_fingerprint_sha256': p.json_sha(labeled_fps),
                'unlabeled_view_fingerprint_sha256': p.json_sha(unlabeled_view_fps),
                'extra_forwards_disclosed': {
                    'labeled_student': n_steps,
                    'unlabeled_student': epoch_unlabeled_student,
                    'unlabeled_teacher': epoch_unlabeled_teacher,
                    'note': 'Counts are actual forwards this epoch, not arm-name implications',
                },
                'seconds': time.monotonic() - start,
                **p.numeric_summary(report),
            }
            if collapse_events:
                p.atomic_write_json(
                    out / f'collapse_epoch_{epoch:02d}.json', collapse_events)
            history.append(row)
            p.atomic_write_json(out / 'history.json', history)
            if manifest is None:
                raise RuntimeError('Resume manifest missing during training')
            manifest, _entry = update_manifest_after_epoch(
                manifest, out, cfg, epoch, row, student, teacher,
                best_student=best_student_state, best_epoch=best_epoch,
                best_dice=best_dice, completed_updates=completed_updates,
                forward_totals=forward_totals)
            with isolated_full_rng():
                sink.log(row)
            print(json.dumps({k: v for k, v in row.items() if k != 'extra_forwards_disclosed'}),
                  flush=True)
            if stop_after_epoch is not None and epoch >= stop_after_epoch:
                pause = {
                    'status': 'paused',
                    'arm': cfg['arm'],
                    'paused_after_epoch': epoch,
                    'completed_updates': completed_updates,
                    'next_epoch': epoch + 1,
                    'best_epoch': best_epoch,
                    'best_student_dice': best_dice,
                    'note': 'Test-only pause; not a completed training endpoint',
                }
                p.atomic_write_json(out / 'PAUSED.json', pause)
                restore_full_rng(caller_rng)
                return pause

        expected_updates = cfg['epochs'] * cfg['steps_per_epoch']
        if completed_updates != expected_updates:
            raise RuntimeError('Update count mismatch')

        p.atomic_write_json(out / 'final_metrics.json', p.serial_report(final_report))
        p.export_qualitative(out, val, final_report, 'final')
        best_payload = torch.load(out / 'best.pt', map_location=device, weights_only=False)
        student.load_state_dict(best_payload['student'])
        best = evaluate(student, val, train, device, 'best')
        p.atomic_write_json(out / 'best_metrics.json', p.serial_report(best))
        qualitative = p.export_qualitative(out, val, best, 'best')
        summary = {
            'status': 'complete',
            'arm': cfg['arm'],
            'completed_epochs': cfg['epochs'],
            'completed_updates': completed_updates,
            'expected_updates': expected_updates,
            'best_epoch': best_epoch,
            'best_student_dice': best_dice,
            'final_student_dice': dice,
            'initial_random_dice': initial_dice,
            'primary_endpoint': 'final_student',
            'secondary_endpoint': 'best_student_epoch0_eligible',
            'teacher_is_not_sole_efficacy_endpoint': True,
            'initialization_sha256': cfg['initialization_sha256'],
            'train_patients': len(train),
            'unused_train_patients': len(unlabeled),
            'test_pixels_loaded': 0,
            'qualitative_slices': len(qualitative),
            'config_sha256': p.json_sha(cfg),
            'compute_disclosure': {
                'equal_optimizer_updates': True,
                'labeled_student_forwards': total_labeled_forwards,
                'unlabeled_student_forwards': total_unlabeled_student_forwards,
                'unlabeled_teacher_forwards': total_unlabeled_teacher_forwards,
                'extra_unlabeled_student_forwards_per_update':
                    total_unlabeled_student_forwards > 0,
                'extra_unlabeled_teacher_forwards_per_update':
                    total_unlabeled_teacher_forwards > 0,
            },
            'comparison_status': 'pending independent audit; not launch approval',
            'production_preprocessing_review': 'pending; synthetic tests do not certify preprocessing',
        }
        p.atomic_write_json(out / 'TRAINING_COMPLETE.json', summary)
        with isolated_full_rng():
            sink.finish(out, summary, best, qualitative)
        p.atomic_write_json(out / 'COMPLETE.json', summary)
        restore_full_rng(caller_rng)
        return summary
    except BaseException as exc:
        if may_write_failure and out.exists():
            _write_failure_record(out, {
                'error': f'{type(exc).__name__}: {exc}',
                'history_epochs': len(history),
                'completed_updates': completed_updates,
                'owned_output_root': owned_output_root,
            }, write_historical=owned_output_root)
        if sink:
            try:
                with isolated_full_rng():
                    sink.fail()
            except Exception:
                pass
        restore_full_rng(caller_rng)
        raise

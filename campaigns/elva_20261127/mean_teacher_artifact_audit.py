"""Independent READ-ONLY Mean Teacher completed-artifact audit.

Local synthetic preparation only. Not a trainer, launcher, or acceptance
marker. Expected config/init/split/count bindings are supplied by a future
separately reviewed entrypoint — this auditor never trusts digests declared
only inside the artifacts under audit. No writes to training outputs.

Evidence limits (disclosed in every result): final checkpoints plus saved
per-step hashes do NOT independently reconstruct every historical EMA teacher
state or teacher probability trajectory. Available buffers/steps/finite
states and source-bound real-loop fingerprints are checked; full EMA
trajectory proof is NOT claimed from JSON alone.

See MEAN_TEACHER_PRODUCTION_PLAN.md and CURSOR_MEAN_TEACHER_AUDIT_TASK.md.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if (REPO / 'fibroid').is_dir():
    sys.path.insert(0, str(REPO))

from fibroid import paired_continuation as p
from fibroid.model import UNet
from fibroid.validation_report import patient_record, summarize_records, training_size_cutoff

try:
    from campaigns.elva_20261127 import mean_teacher_core as mt
    from campaigns.elva_20261127 import mean_teacher_runner as mtr
    from campaigns.elva_20261127.efficiency_runner import parameter_digest
except ModuleNotFoundError:
    import mean_teacher_core as mt
    import mean_teacher_runner as mtr
    from efficiency_runner import parameter_digest

PRODUCTION_COUNTS = {
    'labeled': mtr.PRODUCTION_LABELED,
    'unused': mtr.PRODUCTION_UNUSED,
    'validation': mtr.PRODUCTION_VALIDATION,
    'test': mtr.PRODUCTION_TEST,
}
PRODUCTION_BUDGET = {
    'epochs': mtr.PRODUCTION_DEFAULTS['epochs'],
    'steps_per_epoch': mtr.PRODUCTION_DEFAULTS['steps_per_epoch'],
}
# Same-runtime float policy bound; infinity/large values must not bypass checks.
MAX_PROBABILITY_ATOL = 1e-5
SHARED_PROTOCOL_KEYS = (
    'train_ids', 'validation_ids', 'test_not_loaded', 'unused_training_ids',
    'pretrained', 'initialization', 'initialization_sha256', 'seed',
    'model_channels', 'lr', 'weight_decay', 'epochs', 'batch_size',
    'steps_per_epoch', 'consistency_ramp_epochs', 'confidence', 'ema_decay',
    'noise_std', 'threshold', 'primary_endpoint', 'bn_mode',
)
# Scientifically fixed AdamW settings from reviewed runner construction
# ``AdamW(..., lr=cfg['lr'], weight_decay=cfg['weight_decay'])``.
# Runtime implementation flags (foreach/fused/capturable/differentiable) are
# recorded but not treated as scientific protocol knobs.
REVIEWED_ADAMW_SETTINGS = {
    'betas': (0.9, 0.999),
    'eps': 1e-8,
    'amsgrad': False,
    'maximize': False,
}

MISSING_PRODUCTION_GATES = (
    'immutable production review/manifest binding',
    'production mount-contract wiring for /runs and /data',
    'private own W&B sink with both best/final tables',
    'bounded wrapper/launcher and resource/budget reservation',
    'paid-launch authorization after native_detail settles',
)

EMA_TEACHER_LIMITATION = (
    'Final checkpoints and saved per-step hashes do not independently '
    'reconstruct every historical EMA teacher state or teacher probability '
    'volume. Auditor checks available teacher buffers at best/last, per-step '
    'view/probability fingerprints, optimizer/BN labeled-forward consistency, '
    'and source-bound loop evidence — not a full EMA trajectory proof.'
)


class AuditError(RuntimeError):
    """Fail-closed artifact audit error."""


def _read_json(path: Path):
    return json.loads(Path(path).read_text())


def _require(cond, message):
    if not cond:
        raise AuditError(message)


def _file_sha(path: Path) -> str:
    return p.file_sha256(path)


def _bn_buffers(state: dict):
    return {k: v for k, v in state.items()
            if 'running_' in k or 'num_batches_tracked' in k}


def _finite_state_dict(state: dict, label: str):
    _require(isinstance(state, dict) and state, f'{label} missing')
    for key, tensor in state.items():
        _require(torch.is_tensor(tensor), f'{label} non-tensor: {key}')
        if torch.is_floating_point(tensor):
            _require(torch.isfinite(tensor).all(), f'{label} nonfinite: {key}')


def validate_probability_atol(probability_atol) -> float:
    """Finite, nonnegative, and bounded same-runtime tolerance only."""
    _require(isinstance(probability_atol, (int, float)) and not isinstance(probability_atol, bool),
             'probability_atol type invalid')
    value = float(probability_atol)
    _require(np.isfinite(value), 'probability_atol must be finite')
    _require(value >= 0, 'probability_atol must be nonnegative')
    _require(value <= MAX_PROBABILITY_ATOL,
             f'probability_atol exceeds trusted same-runtime bound {MAX_PROBABILITY_ATOL}')
    return value


def _validate_optimizer_for_audit(opt, cfg, completed_updates, n_parameters, reference_params):
    """Audit-side AdamW check.

    Do NOT call runner ``validate_optimizer_for_resume``: it rejects completed
    runs and checks state keys before its epoch-zero empty-state branch, so a
    genuine eligible best.pt at epoch0 would be rejected incorrectly.
    """
    _require(isinstance(opt, dict) and 'state' in opt and 'param_groups' in opt,
             'optimizer schema invalid')
    _require(opt['param_groups'], 'optimizer missing param_groups')
    mapped = []
    for group in opt['param_groups']:
        _require(float(group['lr']) == float(cfg['lr']), 'optimizer lr mismatch')
        _require(float(group.get('weight_decay', -1)) == float(cfg['weight_decay']),
                 'optimizer weight_decay mismatch')
        betas = group.get('betas')
        _require(tuple(float(x) for x in betas) == REVIEWED_ADAMW_SETTINGS['betas'],
                 'optimizer betas mismatch vs reviewed AdamW defaults')
        _require(float(group.get('eps')) == float(REVIEWED_ADAMW_SETTINGS['eps']),
                 'optimizer eps mismatch vs reviewed AdamW defaults')
        _require(bool(group.get('amsgrad')) is REVIEWED_ADAMW_SETTINGS['amsgrad'],
                 'optimizer amsgrad mismatch vs reviewed AdamW defaults')
        _require(bool(group.get('maximize')) is REVIEWED_ADAMW_SETTINGS['maximize'],
                 'optimizer maximize mismatch vs reviewed AdamW defaults')
        _require('params' in group and isinstance(group['params'], list),
                 'optimizer param_groups missing params')
        mapped.extend(group['params'])
    _require(mapped == list(range(n_parameters)),
             'optimizer param_groups mapping incomplete')
    state = opt['state']
    if completed_updates == 0:
        _require(not state, 'epoch0 optimizer unexpectedly has state')
        return
    _require(set(state.keys()) == set(range(n_parameters)),
             'optimizer missing parameter state')
    _require(len(reference_params) == n_parameters, 'reference param count mismatch')
    for idx, row in state.items():
        ref = reference_params[idx]
        _require('step' in row, 'optimizer missing step')
        sval = mtr._as_number(row['step'])
        _require(float(sval).is_integer(), 'optimizer fractional step')
        _require(int(sval) == completed_updates, 'optimizer step count mismatch')
        for moment_key in ('exp_avg', 'exp_avg_sq'):
            _require(moment_key in row, f'optimizer missing {moment_key}')
            moment = row[moment_key]
            _require(torch.is_tensor(moment) and torch.isfinite(moment).all(),
                     'optimizer nonfinite moment')
            _require(tuple(moment.shape) == tuple(ref.shape),
                     f'optimizer {moment_key} shape mismatch')
            _require(moment.dtype == ref.dtype,
                     f'optimizer {moment_key} dtype mismatch')


def distinguish_fixture_mode(cfg: dict, expected: dict) -> str:
    mode = expected.get('fixture_mode')
    _require(mode in ('synthetic', 'production'), 'expected.fixture_mode required')
    counts = {
        'labeled': len(cfg['train_ids']),
        'unused': len(cfg['unused_training_ids']),
        'validation': len(cfg['validation_ids']),
        'test': len(cfg['test_not_loaded']),
    }
    budget = {'epochs': cfg['epochs'], 'steps_per_epoch': cfg['steps_per_epoch']}
    if mode == 'production':
        _require(counts == PRODUCTION_COUNTS, 'Production counts mismatch')
        _require(budget == PRODUCTION_BUDGET, 'Production update budget mismatch')
    else:
        if counts == PRODUCTION_COUNTS and budget == PRODUCTION_BUDGET:
            raise AuditError(
                'Synthetic fixture_mode cannot claim full production counts/budget')
    return mode


def validate_expected_bindings(expected: dict, initial_state: dict):
    """Trusted expected bindings — never inferred from artifacts under audit."""
    _require(isinstance(expected, dict), 'expected bindings required')
    for key in ('fixture_mode', 'initialization_sha256', 'initialization', 'pretrained',
                'control_config', 'mean_teacher_config', 'forbid_w0'):
        _require(key in expected, f'Missing expected binding: {key}')
    _require(expected['initialization'] == 'random', 'Expected init must be random')
    _require(expected['pretrained'] is False, 'Expected pretrained must be false')
    _require(expected['forbid_w0'] is True, 'Expected must forbid full-data W0')
    digest = parameter_digest(initial_state)
    _require(digest == expected['initialization_sha256'],
             'Provided initial_state digest mismatch vs expected binding')
    if expected.get('forbidden_w0_sha256'):
        _require(digest != expected['forbidden_w0_sha256'],
                 'Initial state matches forbidden full-data W0 digest')
    control = expected['control_config']
    mean_teacher = expected['mean_teacher_config']
    for arm_key, cfg, arm_name in (
            ('control_config', control, 'supervised_control'),
            ('mean_teacher_config', mean_teacher, 'mean_teacher')):
        _require(cfg.get('arm') == arm_name, f'{arm_key} arm identity')
        _require(cfg.get('initialization') == 'random', f'{arm_key} init')
        _require(cfg.get('pretrained') is False, f'{arm_key} pretrained')
        _require(cfg.get('initialization_sha256') == digest, f'{arm_key} init digest')
        distinguish_fixture_mode(cfg, expected)
    for key in SHARED_PROTOCOL_KEYS:
        _require(control.get(key) == mean_teacher.get(key),
                 f'Arm protocol drift on controlled factor: {key}')
    # Explicit disjoint memberships (identity sets, not inferred from artifacts).
    labeled = list(control['train_ids'])
    unused = list(control['unused_training_ids'])
    validation = list(control['validation_ids'])
    test_ids = list(control['test_not_loaded'])
    flat = labeled + unused + validation + test_ids
    _require(len(set(flat)) == len(flat), 'Expected memberships must be disjoint')
    _require(not (set(labeled) & set(unused)), 'Labeled/unused overlap in expected')
    if expected['fixture_mode'] == 'production':
        _require(expected.get('parent_labeled_streams') is not None,
                 'Production requires immutable parent labeled-stream bindings')
    return digest


def _assert_complete_arm(root: Path, cfg: dict, arm: str):
    root = Path(root)
    for banned in ('FAILED.json', 'PAUSED.json'):
        _require(not (root / banned).is_file(), f'{arm} has {banned}')
    for name in ('COMPLETE.json', 'TRAINING_COMPLETE.json'):
        _require((root / name).is_file(), f'{arm} missing {name}')
    complete = _read_json(root / 'COMPLETE.json')
    training = _read_json(root / 'TRAINING_COMPLETE.json')
    _require(complete == training, f'{arm} COMPLETE/TRAINING_COMPLETE diverge')
    _require(complete.get('status') == 'complete', f'{arm} not complete')
    _require(complete.get('arm') == arm, f'{arm} COMPLETE arm mismatch')
    _require(complete.get('completed_epochs') == cfg['epochs'], f'{arm} epoch budget')
    expected_updates = cfg['epochs'] * cfg['steps_per_epoch']
    _require(complete.get('completed_updates') == expected_updates, f'{arm} updates')
    _require(complete.get('expected_updates') == expected_updates, f'{arm} expected_updates')
    _require(complete.get('test_pixels_loaded') == 0, f'{arm} test pixels')
    _require(complete.get('primary_endpoint') == 'final_student', f'{arm} primary')
    _require(complete.get('initialization_sha256') == cfg['initialization_sha256'],
             f'{arm} COMPLETE init digest')
    disk_cfg = _read_json(root / 'config.json')
    _require(disk_cfg == cfg, f'{arm} config.json != expected config binding')
    _require(complete.get('config_sha256') == p.json_sha(cfg), f'{arm} config sha')
    return complete


def _check_checkpoint(path: Path, cfg: dict, *, arm: str, reference_student,
                      reference_params, n_parameters: int, root: Path,
                      expected_epoch=None, expected_updates=None):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    required = {'student', 'teacher', 'optimizer', 'rng', 'config', 'epoch',
                'next_epoch', 'best_epoch', 'best_dice', 'completed_updates',
                'data_stream', 'initialization_sha256', 'artifact_digests'}
    _require(required <= set(ckpt), f'{path.name} schema incomplete')
    _require(ckpt['config'] == cfg, f'{path.name} config drift')
    _require(ckpt['initialization_sha256'] == cfg['initialization_sha256'],
             f'{path.name} init digest')
    # Reviewed runner currently writes artifact_digests=None; reject invented claims.
    _require(ckpt['artifact_digests'] is None,
             f'{path.name} artifact_digests must be None (reviewed runner schema)')
    _require(ckpt['next_epoch'] == ckpt['epoch'] + 1, f'{path.name} next_epoch')
    _require(type(ckpt['best_epoch']) is int and 0 <= ckpt['best_epoch'] <= cfg['epochs'],
             f'{path.name} best_epoch')
    _require(ckpt['best_epoch'] <= ckpt['epoch'] or ckpt['epoch'] == 0,
             f'{path.name} best_epoch vs epoch')
    _require(np.isfinite(ckpt['best_dice']), f'{path.name} best_dice')
    _finite_state_dict(ckpt['student'], f'{path.name} student')
    try:
        mtr._validate_state_dict(ckpt['student'], reference_student, f'{path.name} student')
    except RuntimeError as exc:
        raise AuditError(str(exc)) from exc
    if arm == 'supervised_control':
        _require(ckpt['teacher'] is None, f'{path.name} control must lack teacher')
    else:
        _require(ckpt['teacher'] is not None, f'{path.name} MT teacher missing')
        _finite_state_dict(ckpt['teacher'], f'{path.name} teacher')
        try:
            mtr._validate_state_dict(
                ckpt['teacher'], reference_student, f'{path.name} teacher')
        except RuntimeError as exc:
            raise AuditError(str(exc)) from exc
        sb, tb = _bn_buffers(ckpt['student']), _bn_buffers(ckpt['teacher'])
        _require(set(sb) == set(tb), f'{path.name} teacher BN key mismatch')
        for key in sb:
            _require(torch.equal(sb[key].cpu(), tb[key].cpu()),
                     f'{path.name} teacher BN mismatch: {key}')
    completed = int(ckpt['completed_updates'])
    _validate_optimizer_for_audit(
        ckpt['optimizer'], cfg, completed, n_parameters, reference_params)
    for key, tensor in ckpt['student'].items():
        if 'num_batches_tracked' in key:
            _require(int(tensor.item()) == completed,
                     f'{path.name} BN num_batches_tracked != labeled updates')
    if expected_epoch is not None:
        _require(ckpt['epoch'] == expected_epoch, f'{path.name} epoch binding')
    if expected_updates is not None:
        _require(completed == expected_updates, f'{path.name} update binding')
    if completed == 0:
        _require(parameter_digest(ckpt['student']) == cfg['initialization_sha256'],
                 f'{path.name} epoch0 student must remain RANDOM init')
        _require(ckpt['epoch'] == 0, f'{path.name} zero updates requires epoch0')
    else:
        _require(completed == ckpt['epoch'] * cfg['steps_per_epoch'],
                 f'{path.name} epoch/update binding')
    # Data-stream bindings against on-disk streams for this checkpoint epoch.
    stream = ckpt['data_stream']
    _require(isinstance(stream, dict), f'{path.name} data_stream missing')
    epoch = int(ckpt['epoch'])
    if epoch == 0:
        labeled_rows, unlabeled_rows = [], []
    else:
        labeled_rows = _read_json(root / 'streams' / f'epoch_{epoch:02d}.json')
        unlabeled_rows = _read_json(root / 'streams' / f'unlabeled_epoch_{epoch:02d}.json')
    _require(stream.get('labeled_sha256') == p.json_sha(labeled_rows),
             f'{path.name} labeled data_stream mismatch')
    _require(stream.get('unlabeled_sha256') == p.json_sha(unlabeled_rows),
             f'{path.name} unlabeled data_stream mismatch')
    return ckpt


def _validate_final_manifest_vs_last(root: Path, cfg: dict, manifest: dict, last_ckpt: dict):
    """Final-endpoint provenance: declared last.* digests must match actual last.pt."""
    final_key = str(cfg['epochs'])
    entry = manifest.get('epochs', {}).get(final_key)
    _require(entry is not None, 'manifest missing final epoch entry')
    last_path = root / 'last.pt'
    _require(entry.get('last_file_sha256') == _file_sha(last_path),
             'manifest last_file_sha256 mismatch vs last.pt')
    _require(entry.get('last_student_digest') == parameter_digest(last_ckpt['student']),
             'manifest last_student_digest mismatch vs last.pt')
    if cfg['arm'] == 'supervised_control':
        _require(entry.get('last_teacher_digest') is None,
                 'control manifest last_teacher_digest must be None')
        _require(last_ckpt['teacher'] is None, 'control last.pt teacher present')
    else:
        _require(last_ckpt['teacher'] is not None, 'MT last.pt teacher missing')
        _require(entry.get('last_teacher_digest')
                 == parameter_digest(last_ckpt['teacher']),
                 'manifest last_teacher_digest mismatch vs last.pt')
    _require(entry.get('completed_updates') == last_ckpt['completed_updates'],
             'manifest final completed_updates mismatch')
    _require(entry.get('best_epoch') == last_ckpt['best_epoch'],
             'manifest final best_epoch mismatch')
    _require(entry.get('best_file_sha256') == _file_sha(root / 'best.pt'),
             'manifest final best_file_sha256 mismatch')


def _recompute_history_and_manifest(root: Path, cfg: dict, complete: dict):
    root = Path(root)
    history = _read_json(root / 'history.json')
    _require([r['epoch'] for r in history] == list(range(1, cfg['epochs'] + 1)),
             'history epoch sequence')
    for i, row in enumerate(history, start=1):
        labeled = _read_json(root / 'streams' / f'epoch_{i:02d}.json')
        unlabeled = _read_json(root / 'streams' / f'unlabeled_epoch_{i:02d}.json')
        _require(len(labeled) == cfg['steps_per_epoch'], f'labeled stream len epoch {i}')
        _require(len(unlabeled) == cfg['steps_per_epoch'], f'unlabeled stream len epoch {i}')
        _require(row['labeled_stream_sha256'] == p.json_sha(labeled),
                 f'history labeled stream hash epoch {i}')
        _require(row['unlabeled_stream_sha256'] == p.json_sha(unlabeled),
                 f'history unlabeled stream hash epoch {i}')
        _require(row['epoch_report_sha256'] == _file_sha(root / f'epoch_{i:02d}.json'),
                 f'history epoch report hash epoch {i}')
        _require(all(np.isfinite(v) for v in row.values() if isinstance(v, (int, float))),
                 f'nonfinite history epoch {i}')
    try:
        totals, per_epoch = mtr.recompute_forward_totals_from_validated_history(
            history, root, cfg, cfg['epochs'])
    except RuntimeError as exc:
        raise AuditError(str(exc)) from exc
    manifest = _read_json(root / 'resume_manifest.json')
    _require(manifest.get('config_sha256') == p.json_sha(cfg), 'manifest config sha')
    _require(manifest.get('epoch_zero_sha256') == _file_sha(root / 'epoch_zero.json'),
             'manifest epoch_zero_sha256 mismatch')
    _require(manifest.get('forward_totals') == totals, 'manifest forward_totals mismatch')
    for i in range(1, cfg['epochs'] + 1):
        entry = manifest.get('epochs', {}).get(str(i))
        row = history[i - 1]
        _require(entry is not None, f'manifest missing epoch {i}')
        _require(entry.get('forward_totals') == per_epoch[i],
                 f'manifest epoch forward_totals {i}')
        _require(entry.get('labeled_stream_sha256') == row['labeled_stream_sha256'],
                 f'manifest labeled stream {i}')
        _require(entry.get('unlabeled_stream_sha256') == row['unlabeled_stream_sha256'],
                 f'manifest unlabeled stream {i}')
        _require(entry.get('epoch_report_sha256') == row['epoch_report_sha256'],
                 f'manifest epoch_report_sha256 {i}')
        _require(entry.get('epoch_report_sha256')
                 == _file_sha(root / f'epoch_{i:02d}.json'),
                 f'manifest epoch report file hash {i}')
        _require(entry.get('history_row_sha256') == p.json_sha(row),
                 f'manifest history_row_sha256 mismatch epoch {i}')
        _require(entry.get('completed_updates') == row['completed_updates'],
                 f'manifest completed_updates vs history epoch {i}')
    disclosure = complete.get('compute_disclosure') or {}
    _require(disclosure.get('labeled_student_forwards') == totals['labeled_student'],
             'COMPLETE labeled forwards')
    _require(disclosure.get('unlabeled_student_forwards') == totals['unlabeled_student'],
             'COMPLETE unlabeled student forwards')
    _require(disclosure.get('unlabeled_teacher_forwards') == totals['unlabeled_teacher'],
             'COMPLETE unlabeled teacher forwards')
    return history, manifest, totals


def _replay_labeled_streams(root: Path, cfg: dict, train_cases, history,
                            *, peer_streams=None, parent_streams=None):
    evidence = []
    for epoch, row in enumerate(history, start=1):
        saved = _read_json(root / 'streams' / f'epoch_{epoch:02d}.json')
        fps = []
        rebuilt = []
        for images, _targets, record in p.batches(
                train_cases, 1, cfg['batch_size'], epoch, cfg['seed'],
                cfg['steps_per_epoch']):
            rebuilt.append(record)
            fps.append(mtr.tensor_fingerprint(images))
            _require(all(pid in cfg['train_ids'] for pid, _z in record['identities']),
                     f'labeled identity leakage epoch {epoch}')
        _require(len(rebuilt) == len(saved) == cfg['steps_per_epoch'],
                 f'labeled replay length epoch {epoch}')
        for a, b in zip(rebuilt, saved):
            for key in ('step', 'epoch', 'indices', 'identities', 'indices_sha256',
                        'gate_hash'):
                _require(a.get(key) == b.get(key),
                         f'labeled sampler mismatch epoch {epoch} key {key}')
        _require(p.json_sha(fps) == row['labeled_input_fingerprint_sha256'],
                 f'labeled input fingerprint mismatch epoch {epoch}')
        if peer_streams is not None:
            peer = peer_streams[epoch - 1]
            _require(p.json_sha(saved) == p.json_sha(peer),
                     f'contemporaneous labeled stream mismatch epoch {epoch}')
        if parent_streams is not None:
            parent = parent_streams[str(epoch)]
            _require(p.json_sha(saved) == p.json_sha(parent),
                     f'parent labels25 labeled stream mismatch epoch {epoch}')
        evidence.append({
            'epoch': epoch,
            'labeled_stream_sha256': p.json_sha(saved),
            'labeled_input_fingerprint_sha256': row['labeled_input_fingerprint_sha256'],
        })
    return evidence


def _replay_unlabeled_streams(root: Path, cfg: dict, unlabeled_cases, history):
    if cfg['arm'] != 'mean_teacher' or cfg['consistency_max_weight'] <= 0:
        for epoch in range(1, cfg['epochs'] + 1):
            rows = _read_json(root / 'streams' / f'unlabeled_epoch_{epoch:02d}.json')
            _require(all(r.get('unlabeled_path_active') is False for r in rows),
                     f'control/zero-weight unlabeled activity epoch {epoch}')
        return {'active': False, 'epochs_checked': cfg['epochs']}

    evidence = []
    for epoch, hist_row in enumerate(history, start=1):
        saved = _read_json(root / 'streams' / f'unlabeled_epoch_{epoch:02d}.json')
        view_fps = []
        for (batch, raw_record), saved_row in zip(
                mtr.unlabeled_batches(
                    unlabeled_cases, cfg['batch_size'], epoch, cfg['seed'],
                    cfg['steps_per_epoch'], cfg['unused_training_ids']),
                saved):
            _require(saved_row.get('unlabeled_path_active') is True,
                     f'inactive unlabeled row epoch {epoch}')
            for key in ('step', 'epoch', 'indices', 'identities', 'indices_sha256',
                        'raw_image_fingerprint', 'mode'):
                _require(raw_record.get(key) == saved_row.get(key),
                         f'unlabeled raw field mismatch epoch {epoch} key {key}')
            _require(all(pid in cfg['unused_training_ids']
                         for pid, _z in saved_row['identities']),
                     f'unlabeled identity not unused epoch {epoch}')
            view_seed = int(cfg['seed'] * 1_000_000 + epoch * 10_000 + saved_row['step'])
            _require(saved_row.get('view_seed') == view_seed,
                     f'unlabeled view_seed mismatch epoch {epoch}')
            student_view, teacher_view, common = mt.paired_unlabeled_views(
                batch.cpu(), seed=view_seed, noise_std=cfg['noise_std'])
            _require(mtr.tensor_fingerprint(student_view)
                     == saved_row['student_view_fingerprint'],
                     f'student view fp epoch {epoch}')
            _require(mtr.tensor_fingerprint(teacher_view)
                     == saved_row['teacher_view_fingerprint'],
                     f'teacher view fp epoch {epoch}')
            _require(mtr.tensor_fingerprint(common)
                     == saved_row['common_geometry_fingerprint'],
                     f'geometry fp epoch {epoch}')
            # Teacher probability fingerprint is retained evidence only — historical
            # teacher states are not reconstructed here (see EMA_TEACHER_LIMITATION).
            tp = saved_row.get('teacher_probability_fingerprint')
            _require(isinstance(tp, str) and len(tp) == 64, 'teacher probability fp')
            view_fps.append({
                'raw': raw_record['raw_image_fingerprint'],
                'student_view': saved_row['student_view_fingerprint'],
                'teacher_view': saved_row['teacher_view_fingerprint'],
                'common_geometry': saved_row['common_geometry_fingerprint'],
                'teacher_probability': tp,
            })
        _require(p.json_sha(view_fps) == hist_row['unlabeled_view_fingerprint_sha256'],
                 f'unlabeled view fingerprint hash epoch {epoch}')
        evidence.append({
            'epoch': epoch,
            'steps': len(saved),
            'teacher_probability_fingerprints_checked_not_recomputed': True,
        })
    return {'active': True, 'epochs': evidence}


def _metric_prefix(summary: dict, phase: str) -> str:
    candidates = [phase] + (['val'] if phase == 'final' else [])
    matches = [prefix for prefix in candidates if f'{prefix}/patient_dice' in summary]
    _require(len(matches) == 1, f'{phase}: missing or ambiguous metric namespace')
    return matches[0]


def _check_aggregate_metrics(summary: dict, records: list, cutoff, phase: str):
    prefix = _metric_prefix(summary, phase)
    expected = summarize_records(records, cutoff)
    for key, value in expected.items():
        if not (value is None or isinstance(value, (int, float))):
            continue
        suffix = key.removeprefix('val_best/')
        actual = summary.get(f'{prefix}/{suffix}')
        if value is None:
            _require(actual is None, f'{phase}: aggregate {suffix} expected None')
        else:
            _require(actual is not None and abs(actual - value) < 1e-9,
                     f'{phase}: aggregate {suffix} mismatch')
    for suffix in ('foreground_fraction_gt', 'foreground_fraction_pred'):
        expected_mean = float(np.mean([r[suffix] for r in records]))
        _require(abs(summary[f'{prefix}/mean_{suffix}'] - expected_mean) < 1e-9,
                 f'{phase}: mean_{suffix} mismatch')


def _audit_phase_outputs(root: Path, cfg: dict, complete: dict, val_cases, train_cases,
                         *, phase: str, device: str, probability_atol: float):
    root = Path(root)
    metrics = _read_json(root / f'{phase}_metrics.json')
    qual = _read_json(root / f'qualitative_{phase}.json')
    _require(metrics['patient_ids'] == cfg['validation_ids'], f'{phase} patient_ids')
    _require([r['id'] for r in metrics['patients']] == cfg['validation_ids'],
             f'{phase} patient order')
    expected_slices = [(c['id'], z) for c in val_cases for z in range(len(c['image']))]
    row_keys = [(r['patient'], r['slice']) for r in qual['rows']]
    _require(len(qual['rows']) == len(expected_slices), f'{phase} slice cardinality')
    _require(len(row_keys) == len(set(row_keys)), f'{phase} duplicate slice rows')
    _require(set(row_keys) == set(expected_slices), f'{phase} slice inventory')
    _require(qual['n_patients'] == len(val_cases), f'{phase} n_patients')
    _require(qual['n_slices'] == len(expected_slices), f'{phase} n_slices')
    rows = {(r['patient'], r['slice']): r for r in qual['rows']}
    for row in qual['rows']:
        montage = (root / row['image']).resolve()
        _require(montage.is_relative_to(root.resolve()), f'{phase} montage escape')
        _require(montage.is_file(), f'{phase} missing montage')
        _require(montage.stat().st_size > 0, f'{phase} empty montage')
        with Image.open(montage) as image:
            image.verify()
        with Image.open(montage) as image:
            width, height = image.size
            _require(width >= 8 and height >= 8, f'{phase} invalid montage geometry')

    ckpt_name = 'best.pt' if phase == 'best' else 'last.pt'
    ckpt = torch.load(root / ckpt_name, map_location='cpu', weights_only=False)
    student = UNet(1, channels=tuple(cfg['model_channels']))
    student.load_state_dict(ckpt['student'], strict=True)
    student.to(device)
    student.eval()
    report = mtr.evaluate(student, val_cases, train_cases, device, phase)
    cutoff = training_size_cutoff(train_cases)
    recomputed_patients = []
    for case, saved_patient, inferred_prob in zip(
            val_cases, metrics['patients'], report['probabilities']):
        npz_path = root / 'qualitative' / phase / f"{case['id']}.npz"
        with np.load(npz_path, allow_pickle=False) as archive:
            _require('probability' in archive, f'{phase} probability member')
            saved_prob = archive['probability']
        _require(np.isfinite(saved_prob).all(), f'{phase} nonfinite probability')
        _require(float(saved_prob.min()) >= 0 and float(saved_prob.max()) <= 1,
                 f'{phase} probability range')
        _require(saved_prob.shape == case['myoma'].numpy().shape,
                 f'{phase} probability geometry')
        if probability_atol == 0:
            _require(np.array_equal(saved_prob, inferred_prob),
                     f'{phase} re-inference exact mismatch: {case["id"]}')
        else:
            _require(np.allclose(saved_prob, inferred_prob, atol=probability_atol, rtol=0),
                     f'{phase} re-inference tolerance mismatch: {case["id"]}')
        gt = case['myoma'].numpy()
        actual = patient_record(case['id'], saved_prob, gt, cutoff)
        actual['foreground_fraction_gt'] = float(gt.mean())
        actual['foreground_fraction_pred'] = float((saved_prob >= 0.5).mean())
        recomputed_patients.append(actual)
        _require(abs(actual['dice'] - saved_patient['dice']) < 1e-9,
                 f'{phase} dice recompute {case["id"]}')
        _require(actual['lesions'] == saved_patient['lesions'],
                 f'{phase} lesions {case["id"]}')
        _require(actual['false_positives'] == saved_patient['false_positives'],
                 f'{phase} FP {case["id"]}')
        pred = saved_prob >= 0.5
        labels = case['labels'].numpy()
        for z in range(len(gt)):
            r = rows[(case['id'], z)]
            _require(r['tp'] == int((gt[z] & pred[z]).sum()), f'{phase} tp')
            _require(r['fp'] == int((~gt[z] & pred[z]).sum()), f'{phase} fp')
            _require(r['fn'] == int((gt[z] & ~pred[z]).sum()), f'{phase} fn')
            _require(r['fp_wall'] == int((pred[z] & ~gt[z] & (labels[z] == 1)).sum()),
                     f'{phase} fp_wall')
            _require(r['fp_background']
                     == int((pred[z] & ~gt[z] & (labels[z] == 0)).sum()),
                     f'{phase} fp_background')
    _check_aggregate_metrics(metrics['summary'], recomputed_patients, cutoff, phase)
    mean_dice = float(np.mean([r['dice'] for r in metrics['patients']]))
    if phase == 'best':
        _require(abs(mean_dice - complete['best_student_dice']) < 1e-8, 'best summary')
        _require(abs(mean_dice - ckpt['best_dice']) < 1e-8, 'best ckpt dice')
    else:
        _require(abs(mean_dice - complete['final_student_dice']) < 1e-8, 'final summary')
    return {
        'phase': phase,
        'mean_dice': mean_dice,
        'n_slices': len(expected_slices),
        'reinference': 'exact' if probability_atol == 0 else f'atol={probability_atol}',
        'checkpoint_student_digest': parameter_digest(ckpt['student']),
        'checkpoint_epoch': ckpt['epoch'],
        'completed_updates': ckpt['completed_updates'],
    }


def _check_best_cursor(root: Path, cfg: dict, complete: dict, history, best, last):
    zero = _read_json(root / 'epoch_zero.json')
    d0 = float(np.mean([r['dice'] for r in zero['patients']]))
    _require(abs(d0 - complete['initial_random_dice']) < 1e-9, 'epoch0 dice binding')
    curve = [d0] + [float(r['val/dice']) for r in history]
    best_dice = max(curve)
    best_epoch = int(np.argmax(curve))  # epoch0 eligible: index 0 => epoch 0
    _require(abs(best_dice - complete['best_student_dice']) < 1e-9, 'best dice from curve')
    _require(best_epoch == complete['best_epoch'], 'best epoch from curve')
    _require(complete['secondary_endpoint'] == 'best_student_epoch0_eligible',
             'epoch0-eligible secondary endpoint')
    _require(best['best_epoch'] == complete['best_epoch'], 'best.pt best_epoch')
    _require(best['epoch'] == best_epoch, 'best.pt actual epoch != selected best')
    expected_updates = best_epoch * cfg['steps_per_epoch']
    _require(best['completed_updates'] == expected_updates,
             'best.pt updates != selected best epoch * steps')
    _require(abs(best['best_dice'] - complete['best_student_dice']) < 1e-9, 'best.pt dice')
    _require(last['epoch'] == cfg['epochs'], 'last.pt final epoch')
    _require(last['completed_updates'] == cfg['epochs'] * cfg['steps_per_epoch'],
             'last.pt final updates')
    _require(last['best_epoch'] == complete['best_epoch'], 'last.pt best cursor')
    manifest = _read_json(root / 'resume_manifest.json')
    _require(manifest['best_epoch'] == complete['best_epoch'], 'manifest best_epoch')
    _require(abs(manifest['best_dice'] - complete['best_student_dice']) < 1e-9,
             'manifest best_dice')
    _require(_file_sha(root / 'best.pt') == manifest['best_file_sha256'],
             'manifest best file sha')
    _require(parameter_digest(best['student']) == manifest['best_student_digest'],
             'manifest best student digest')
    return {'initial_dice': d0, 'best_epoch': best_epoch, 'best_dice': best_dice,
            'best_completed_updates': expected_updates}


def audit_arm_artifacts(
        root,
        *,
        cfg: dict,
        expected: dict,
        train_cases,
        val_cases,
        unlabeled_cases,
        initial_state: dict,
        parent_labeled_streams=None,
        peer_labeled_streams=None,
        device='cpu',
        probability_atol=0.0):
    """Audit one completed arm against immutable expected bindings."""
    root = Path(root)
    probability_atol = validate_probability_atol(probability_atol)
    digest = parameter_digest(initial_state)
    _require(digest == expected['initialization_sha256'], 'arm init binding')
    _require(cfg['initialization_sha256'] == digest, 'cfg init binding')
    mode = distinguish_fixture_mode(cfg, expected)
    arm = cfg['arm']
    # Exact case identity/order before any pixel/path decode beyond membership.
    _require([c['id'] for c in train_cases] == cfg['train_ids'], 'train case order')
    _require([c['id'] for c in val_cases] == cfg['validation_ids'], 'val case order')
    _require([c['id'] for c in unlabeled_cases] == cfg['unused_training_ids'],
             'unused case order')
    complete = _assert_complete_arm(root, cfg, arm)

    probe = UNet(1, channels=tuple(cfg['model_channels']))
    reference = probe.state_dict()
    reference_params = list(probe.parameters())
    n_parameters = len(reference_params)
    history, manifest, totals = _recompute_history_and_manifest(root, cfg, complete)
    # Pending best_epoch from COMPLETE before validating checkpoint epoch/updates.
    best_epoch = int(complete['best_epoch'])
    best = _check_checkpoint(
        root / 'best.pt', cfg, arm=arm, reference_student=reference,
        reference_params=reference_params, n_parameters=n_parameters, root=root,
        expected_epoch=best_epoch,
        expected_updates=best_epoch * cfg['steps_per_epoch'])
    last = _check_checkpoint(
        root / 'last.pt', cfg, arm=arm, reference_student=reference,
        reference_params=reference_params, n_parameters=n_parameters, root=root,
        expected_epoch=cfg['epochs'],
        expected_updates=cfg['epochs'] * cfg['steps_per_epoch'])
    _validate_final_manifest_vs_last(root, cfg, manifest, last)
    best_cursor = _check_best_cursor(root, cfg, complete, history, best, last)
    labeled_ev = _replay_labeled_streams(
        root, cfg, train_cases, history,
        peer_streams=peer_labeled_streams,
        parent_streams=parent_labeled_streams)
    unlabeled_ev = _replay_unlabeled_streams(root, cfg, unlabeled_cases, history)
    if arm == 'supervised_control' or cfg['consistency_max_weight'] <= 0:
        _require(totals['unlabeled_student'] == 0 and totals['unlabeled_teacher'] == 0,
                 'control/zero-weight unlabeled forwards')
        _require(best['teacher'] is None and last['teacher'] is None,
                 'control teacher absent')
    else:
        expected_u = cfg['epochs'] * cfg['steps_per_epoch']
        _require(totals['unlabeled_student'] == expected_u, 'MT unlabeled student totals')
        _require(totals['unlabeled_teacher'] == expected_u, 'MT unlabeled teacher totals')
        # Nonzero-consistency arms must show actual nonzero consistency evidence.
        if expected.get('require_nonzero_consistency'):
            _require(any(float(r['train/consistency_loss']) > 0 for r in history),
                     'expected nonzero consistency_loss absent')
            _require(any(int(r['train/accepted_foreground_pixels']) > 0 for r in history),
                     'expected accepted foreground absent')

    phase_ev = {
        phase: _audit_phase_outputs(
            root, cfg, complete, val_cases, train_cases, phase=phase,
            device=device, probability_atol=probability_atol)
        for phase in ('best', 'final')
    }
    _require(abs(history[-1]['val/dice'] - complete['final_student_dice']) < 1e-8,
             'final vs history')

    return {
        'arm': arm,
        'fixture_mode': mode,
        'root': str(root),
        'complete': {
            'best_epoch': complete['best_epoch'],
            'best_student_dice': complete['best_student_dice'],
            'final_student_dice': complete['final_student_dice'],
            'completed_updates': complete['completed_updates'],
        },
        'forward_totals': totals,
        'best_cursor': best_cursor,
        'labeled_stream_evidence': labeled_ev,
        'unlabeled_stream_evidence': unlabeled_ev,
        'phases': phase_ev,
        'best_student_digest': parameter_digest(best['student']),
        'last_student_digest': parameter_digest(last['student']),
        'manifest_best_file_sha256': manifest['best_file_sha256'],
        'writes': False,
        'acceptance_marker': False,
    }


def audit_mean_teacher_study(
        *,
        control_root,
        mean_teacher_root,
        expected: dict,
        train_cases,
        val_cases,
        unlabeled_cases,
        initial_state: dict,
        parent_labeled_streams=None,
        device='cpu',
        probability_atol=0.0):
    """Audit contemporaneous supervised_control + mean_teacher completed artifacts.

    Pure function: returns checked evidence and missing production gates.
    Does not overwrite training outputs or create acceptance/launch markers.
    """
    probability_atol = validate_probability_atol(probability_atol)
    init_digest = validate_expected_bindings(expected, initial_state)
    test_ids = set(expected['control_config']['test_not_loaded'])
    for case in list(train_cases) + list(val_cases) + list(unlabeled_cases):
        _require(case['id'] not in test_ids, f'test id present in audit cases: {case["id"]}')
    for case in unlabeled_cases:
        _require(set(case) == {'id', 'image'}, 'unlabeled case must be image-only')

    control_cfg = expected['control_config']
    mt_cfg = expected['mean_teacher_config']
    peer_streams = [
        _read_json(Path(control_root) / 'streams' / f'epoch_{i:02d}.json')
        for i in range(1, control_cfg['epochs'] + 1)
    ]
    parent = parent_labeled_streams
    if parent is None:
        parent = expected.get('parent_labeled_streams')
    _require(parent is not None, 'immutable parent labeled-stream binding required')
    for banned_root in (Path(control_root), Path(mean_teacher_root)):
        for banned in ('FAILED.json', 'PAUSED.json'):
            _require(not (banned_root / banned).is_file(),
                     f'{banned_root.name} has failure/partial marker {banned}')

    control = audit_arm_artifacts(
        control_root, cfg=control_cfg, expected=expected,
        train_cases=train_cases, val_cases=val_cases, unlabeled_cases=unlabeled_cases,
        initial_state=initial_state, parent_labeled_streams=parent,
        device=device, probability_atol=probability_atol)
    mean_teacher = audit_arm_artifacts(
        mean_teacher_root, cfg=mt_cfg, expected=expected,
        train_cases=train_cases, val_cases=val_cases, unlabeled_cases=unlabeled_cases,
        initial_state=initial_state, parent_labeled_streams=parent,
        peer_labeled_streams=peer_streams,
        device=device, probability_atol=probability_atol)

    _require(control['best_cursor']['initial_dice'] == mean_teacher['best_cursor']['initial_dice']
             or abs(control['best_cursor']['initial_dice']
                    - mean_teacher['best_cursor']['initial_dice']) < 1e-9,
             'arms must share identical epoch0 predictions from RANDOM init')

    return {
        'status': 'mean_teacher_artifacts_checked',
        'comparison_status': 'local synthetic audit only; not launch approval',
        'initialization_sha256': init_digest,
        'fixture_mode': expected['fixture_mode'],
        'control': control,
        'mean_teacher': mean_teacher,
        'ema_teacher_reconstruction_limit': EMA_TEACHER_LIMITATION,
        'missing_production_gates': list(MISSING_PRODUCTION_GATES),
        'writes': False,
        'network': False,
        'acceptance_marker': False,
        'launch_approval': False,
    }

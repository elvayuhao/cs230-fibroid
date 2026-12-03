"""Full ordinary-Dropout artifact auditor — local preparation only.

Composes independent checkpoint and mask auditors. Does NOT import the training
runner or matched_dropout to verify their own assertions. Performs no optimizer
construction/updates, no automatic acceptance marker, no network, and no file
writes. Production worker marker/mount/deadline work is a separate future task.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from campaigns.elva_20261127.dropout_checkpoint_audit import inspect_checkpoint
from campaigns.elva_20261127.dropout_mask_audit import verify_batch_masks
from campaigns.elva_20261127.audit_pilot import check_aggregate, metric_prefix
from campaigns.elva_20261127.dropout_parent_binding import (
    SOURCE as LEGACY_SOURCE_SHA256,
    case_tensor_inventory,
    load_production_data,
    tensor_digest,
)
from fibroid import paired_continuation as p
from fibroid.experiment import file_sha256
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet
from fibroid.paired_augmentation import MATCHED_KEYS, VERSION, numerical_environment
from fibroid.train import capture_rng, predict_volume, restore_rng
from fibroid.train_rsc5 import W0_EXPECTED_SHA256
from fibroid.validation_report import patient_record, summarize_records, training_size_cutoff


EXECUTION = 'ordinary_dropout_v1'
ARMS = ('control', 'ordinary_dropout')
ARM_P = {'control': 0.0, 'ordinary_dropout': 0.1}
PRODUCTION_W0_DICE = 0.5170988943
PRODUCTION_W0_DICE_TOL = 1e-4
# Absolute intended Dropout production protocol (archived parent + Dropout spec).
PRODUCTION_FIXED = {
    'additional_epochs': 12,
    'steps_per_epoch': 291,
    'batch_size': 16,
    'lr': 1e-4,
    'weight_decay': 1e-4,
    'threshold': 0.5,
    'fold': 0,
    'seed': 0,
    'matched_dropout_seed': 0,
    'slices': 1,
    'auxiliary_weight': 0.0,
    'frozen_bn_running_stats': True,
    'bn_affine_trainable': True,
    'model_channels': [32, 64, 128, 256],
    'sampling': 'slice_uniform_replacement',
    'augmentation': VERSION,
    'test_pixels_loaded': 0,
    'w0_sha256': W0_EXPECTED_SHA256,
    'source_sha256': LEGACY_SOURCE_SHA256,
}
PARENT_BOUND_KEYS = (
    'fold', 'seed', 'slices', 'model_channels', 'additional_epochs',
    'batch_size', 'steps_per_epoch', 'lr', 'weight_decay', 'auxiliary_weight',
    'threshold', 'frozen_bn_running_stats', 'bn_affine_trainable', 'sampling',
    'augmentation', 'test_pixels_loaded', 'split_hash', 'cache_inventory_sha256',
    'w0_sha256', 'source_sha256', 'environment', 'compute',
)
# Common stream fields (suppression_* excluded). Defined here — not imported from runner.
STREAM_GEOMETRY_KEYS = ('channels', 'relative_noise', 'full_augmented_input')
COMMON_STREAM_KEYS = MATCHED_KEYS + STREAM_GEOMETRY_KEYS + (
    'step', 'epoch', 'indices', 'identities', 'indices_sha256', 'gate_hash')
DROPOUT_ONLY_KEYS = frozenset({
    'arm', 'dropout_p', 'matched_dropout_seed', 'dropout_kind', 'execution',
    'fixture_mode', 'primary_endpoint', 'selection_limit', 'comparison_note',
    'initialization_sha256',
})
FAILURE_MARKERS = ('FAILED.json', 'PAIR_FAILED.json')
REQUIRED_ARM_FILES = (
    'config.json', 'split_ids.json', 'preflight_binding.json',
    'epoch_zero.json', 'history.json', 'final_metrics.json', 'best_metrics.json',
    'COMPLETE.json', 'TRAINING_COMPLETE.json', 'best.pt', 'last.pt',
    'qualitative_best.json', 'qualitative_final.json', 'wandb.json',
)
ALLOWED_STUDY_TOP_LEVEL = frozenset(ARMS) | frozenset({'pair_preflight.json'})
# Aggregate suffixes reconciled for every present namespace prefix in a summary.
AGGREGATE_SUFFIXES = frozenset({
    'patient_dice', 'lesion_recall', 'small_voxel_proxy_recall',
    'false_positives_per_patient', 'n_lesions', 'n_small_voxel_proxy',
    'mean_foreground_fraction_gt', 'mean_foreground_fraction_pred',
    'small_voxel_cutoff_from_training_q25', 'threshold',
})
OPTIMIZER_AUDIT_BOUNDARY = (
    'Checkpoint AdamW inspection validates schema, exact non-fractional steps, '
    'finite same-shaped moments, and non-negative second moments. Finite '
    'same-shaped moment +1 tampering cannot be detected without trusted prior '
    'artifact hashes or a full training replay; the auditor performs neither. '
    'Negative second-moment rejection is semantic validation only, not arbitrary '
    'tamper proof. Future immutable worker-produced optimizer-state hashes remain '
    'a separate gate.'
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f'Missing or symlink JSON: {path}')
    return json.loads(path.read_text())


def capture_full_rng():
    state = capture_rng()
    return {
        'torch': state['torch'],
        'numpy': state['numpy'],
        'cuda': state.get('cuda'),
        'python': random.getstate(),
    }


def restore_full_rng(state):
    payload = {'torch': state['torch'], 'numpy': state['numpy']}
    if 'cuda' in state:
        payload['cuda'] = state['cuda']
    restore_rng(payload)
    if 'python' in state:
        random.setstate(state['python'])


def assert_cuda_rng_equal(before, after):
    """CUDA RNG is a list of tensors; Python list== is ambiguous on tensor elems."""
    if before is None:
        require(after is None, 'Caller CUDA RNG appeared')
        return
    require(after is not None, 'Caller CUDA RNG disappeared')
    require(isinstance(before, list) and isinstance(after, list),
            'Caller CUDA RNG must be list-of-tensors or None')
    require(len(before) == len(after), 'Caller CUDA RNG length mutated')
    for left, right in zip(before, after):
        require(torch.is_tensor(left) and torch.is_tensor(right),
                'Caller CUDA RNG entries must be tensors')
        require(torch.equal(left, right), 'Caller CUDA RNG mutated')


def assert_rng_equal(before, after):
    require(torch.equal(before['torch'], after['torch']), 'Caller torch RNG mutated')
    require(before['numpy'][0] == after['numpy'][0], 'Caller numpy RNG kind mutated')
    require(np.array_equal(before['numpy'][1], after['numpy'][1]),
            'Caller numpy RNG key mutated')
    require(before['numpy'][2:] == after['numpy'][2:], 'Caller numpy RNG tail mutated')
    require(before['python'] == after['python'], 'Caller Python RNG mutated')
    assert_cuda_rng_equal(before.get('cuda'), after.get('cuda'))


def child_file(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, f'Path escape: {relative}')
    path = root
    for part in rel.parts:
        path = path / part
        require(not path.is_symlink(), f'Symlink refused: {path}')
    require(path.is_file() and path.resolve().is_relative_to(root),
            f'Missing or escaped file: {relative}')
    return path


def refuse_failure_markers(root):
    root = Path(root)
    for name in FAILURE_MARKERS:
        require(not (root / name).exists(), f'Failure marker present: {name}')
        for arm in ARMS:
            require(not (root / arm / name).exists(),
                    f'Arm failure marker present: {arm}/{name}')
            # Also refuse FAILED_attempt_* debris as incomplete study.
            attempts = list((root / arm).glob('FAILED_attempt_*.json')) if (root / arm).is_dir() else []
            require(not attempts, f'Arm failure attempt debris: {arm}')


def parameter_digest(state):
    return p.json_sha({
        k: (v.detach().cpu().contiguous().numpy().tobytes().hex()
            if torch.is_tensor(v) else v)
        for k, v in sorted(state.items())
    })


def common_record(row):
    missing = [k for k in COMMON_STREAM_KEYS if k not in row]
    require(not missing, f'Missing common stream fields: {missing}')
    for banned in ('suppression_active', 'suppression_stats'):
        require(banned not in row or row.get('suppression_active') is False,
                'Unexpected suppression in ordinary-dropout stream')
    return {k: row[k] for k in COMMON_STREAM_KEYS}


def assert_common_equal(left, right, label):
    for key in COMMON_STREAM_KEYS:
        require(key in left and key in right and left[key] == right[key],
                f'{label}: common stream mismatch on {key}')


def assert_explicit_zero_test_pixels(cfg, label):
    require('test_pixels_loaded' in cfg,
            f'{label}: test_pixels_loaded must be explicit')
    require(cfg['test_pixels_loaded'] == 0,
            f'{label}: test_pixels_loaded must be 0')


def assert_fixed_production_protocol(cfg, label):
    for key, expected in PRODUCTION_FIXED.items():
        require(key in cfg, f'{label}: missing production fixed field {key}')
        actual = cfg[key]
        if key == 'model_channels':
            require(list(actual) == list(expected),
                    f'{label}: production fixed mismatch {key}')
        else:
            require(actual == expected, f'{label}: production fixed mismatch {key}')


def assert_bound_to_archived_parent(cfg, parent_cfg, label):
    for key in PARENT_BOUND_KEYS:
        if key == 'matched_dropout_seed':
            continue
        require(key in parent_cfg, f'{label}: archived parent missing {key}')
        require(key in cfg, f'{label}: config missing parent-bound {key}')
        if key == 'model_channels':
            require(list(cfg[key]) == list(parent_cfg[key]),
                    f'{label}: parent bind drift {key}')
        else:
            require(cfg[key] == parent_cfg[key],
                    f'{label}: parent bind drift {key}')


def assert_protocol_pair(control_cfg, dropout_cfg, *, fixture_mode):
    require(control_cfg['execution'] == dropout_cfg['execution'] == EXECUTION,
            'Wrong execution identity')
    require(control_cfg['arm'] == 'control' and dropout_cfg['arm'] == 'ordinary_dropout',
            'Wrong arm identities')
    require(control_cfg['dropout_p'] == 0.0 and dropout_cfg['dropout_p'] == 0.1,
            'Wrong arm dropout probabilities')
    require(control_cfg['fixture_mode'] == dropout_cfg['fixture_mode'] == fixture_mode,
            'Fixture mode mismatch')
    assert_explicit_zero_test_pixels(control_cfg, 'control')
    assert_explicit_zero_test_pixels(dropout_cfg, 'ordinary_dropout')
    # Only allowed intervention / identity keys may differ.
    for key in set(control_cfg) | set(dropout_cfg):
        if key in DROPOUT_ONLY_KEYS:
            continue
        require(key in control_cfg and key in dropout_cfg,
                f'Missing shared protocol key: {key}')
        require(control_cfg[key] == dropout_cfg[key],
                f'Disallowed protocol drift between arms: {key}')


def first_strict_best_epoch(initial_dice, history):
    """Runner rule: epoch0 eligible; update only on strict improvement (ties keep earlier)."""
    best_dice = float(initial_dice)
    best_epoch = 0
    for row in history:
        dice = float(row['val/dice'])
        require(math.isfinite(dice), 'Nonfinite history dice during selection')
        if dice > best_dice:
            best_dice = dice
            best_epoch = int(row['epoch'])
    return best_epoch, best_dice


def is_valid_sha256_hex(value):
    return (isinstance(value, str)
            and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def assert_safe_source_path(name):
    """Refuse absolute/traversal/empty reviewed execution-source paths."""
    require(isinstance(name, str) and name.strip() == name and name,
            f'Reviewed execution source path must be a non-empty string: {name!r}')
    require('\x00' not in name, f'Reviewed execution source path has NUL: {name!r}')
    rel = Path(name)
    require(not rel.is_absolute(),
            f'Reviewed execution source must be relative: {name}')
    require('..' not in rel.parts,
            f'Reviewed execution source path traversal refused: {name}')
    require(rel.parts and all(part not in ('', '.', '..') for part in rel.parts),
            f'Reviewed execution source path malformed: {name}')


def assert_reviewed_execution_sources(manifest):
    """NONEMPTY mapping of safe relative paths -> lowercase SHA256 hex digests.

    An empty mapping binds no execution files and is refused. File existence and
    byte equality are checked later during production bind; this entry guard only
    validates manifest shape. Future workers still supply the canonical allowlist.
    """
    require(isinstance(manifest, dict),
            'Production audit requires reviewed execution-source manifest')
    require(len(manifest) > 0,
            'reviewed_execution_sources must be a nonempty mapping '
            '(empty binds no execution files)')
    for name, sha in manifest.items():
        assert_safe_source_path(name)
        require(is_valid_sha256_hex(sha),
                f'Reviewed execution source SHA256 must be 64 lowercase hex: {name}')


def validate_expected(expected):
    require(type(expected) is dict, 'Trusted expected binding required')
    mode = expected.get('fixture_mode')
    require(mode in ('synthetic', 'production'), 'Unknown fixture_mode')
    for key in ('control_config', 'ordinary_dropout_config', 'parent_streams',
                'split', 'initial_state', 'initialization_sha256'):
        require(key in expected, f'Missing trusted expectation: {key}')
    require(expected['initialization_sha256']
            == parameter_digest(expected['initial_state']),
            'Trusted initialization digest does not match actual state')
    assert_protocol_pair(expected['control_config'], expected['ordinary_dropout_config'],
                         fixture_mode=mode)
    if mode == 'synthetic':
        require(expected.get('production_status') is not True,
                'Synthetic fixture cannot claim production status')
        require(expected['control_config']['additional_epochs'] != 12
                or expected['control_config']['steps_per_epoch'] != 291,
                'Synthetic cannot claim full production budget')
    else:
        require(expected.get('w0_path'), 'Production audit requires trusted W0 path')
        assert_reviewed_execution_sources(expected.get('reviewed_execution_sources'))
        require(expected.get('legacy_source_sha256') == LEGACY_SOURCE_SHA256,
                'Production legacy source identity mismatch')
        require(expected.get('parent_binding_root'),
                'Production audit requires parent_binding_root')
        require(expected.get('cache_root'),
                'Production audit requires cache_root for load_production_data')
        require('production_cache_loader' not in expected,
                'Production must call known load_production_data; '
                'arbitrary production_cache_loader injection refused')
        assert_fixed_production_protocol(expected['control_config'], 'trusted control')
        assert_fixed_production_protocol(
            expected['ordinary_dropout_config'], 'trusted ordinary_dropout')
    return mode


def compare_case_tensors(left, right, label):
    require(len(left) == len(right), f'{label}: case count mismatch')
    for a, b in zip(left, right):
        require(a['id'] == b['id'], f'{label}: patient order/id mismatch')
        require(tensor_digest(a['image']) == tensor_digest(b['image']),
                f'{label}: image tensor mismatch {a["id"]}')
        require(tensor_digest(a['labels']) == tensor_digest(b['labels']),
                f'{label}: labels tensor mismatch {a["id"]}')
        require(tensor_digest(a['myoma']) == tensor_digest(b['myoma']),
                f'{label}: myoma tensor mismatch {a["id"]}')
        require(float(a['voxel_ml']) == float(b['voxel_ml']),
                f'{label}: voxel_ml mismatch {a["id"]}')
        require(tuple(a['image'].shape) == tuple(b['image'].shape),
                f'{label}: geometry mismatch {a["id"]}')


def bind_production_trust(expected, train_cases, val_cases):
    """Immutable parent/W0/source/cache binding for production entry.

    Always calls the known hash-bound ``load_production_data`` implementation.
    Local synthetic tests may monkeypatch that function at the module boundary;
    production has no callable-injection argument that can echo supplied tensors.
    """
    parent_root = expected.get('parent_binding_root')
    cache_root = expected.get('cache_root')
    require(parent_root, 'Production requires parent_binding_root')
    require(cache_root, 'Production requires cache_root')
    loaded = load_production_data(
        parent_root,
        cache_root,
        environment=numerical_environment(),
        compute=measured_compute(),
    )
    binding = loaded['binding']
    w0_path = Path(expected['w0_path'])
    require(w0_path.is_file() and not w0_path.is_symlink(), 'Trusted W0 missing')
    digest = file_sha256(w0_path)
    require(digest == W0_EXPECTED_SHA256, 'Trusted W0 file digest mismatch')
    payload = torch.load(w0_path, map_location='cpu', weights_only=False)
    require(parameter_digest(payload['model'])
            == parameter_digest(expected['initial_state']),
            'W0 file tensors differ from trusted initial_state')
    assert_reviewed_execution_sources(expected['reviewed_execution_sources'])
    source_root = Path(expected.get('source_root', '.')).resolve()
    for name, sha in expected['reviewed_execution_sources'].items():
        assert_safe_source_path(name)
        path = source_root.joinpath(*Path(name).parts)
        require(path.is_file() and not path.is_symlink(),
                f'Missing reviewed execution source: {name}')
        require(path.resolve().is_relative_to(source_root),
                f'Reviewed execution source escaped source_root: {name}')
        require(file_sha256(path) == sha,
                f'Reviewed execution-source hash mismatch: {name}')
    require(expected['parent_streams'] == binding['parent_streams'],
            'Trusted parent_streams differ from immutable parent binding')
    require(expected['split'] == binding['split'],
            'Trusted split differs from immutable parent binding')
    assert_bound_to_archived_parent(
        expected['control_config'], binding['config'], 'control')
    assert_bound_to_archived_parent(
        expected['ordinary_dropout_config'], binding['config'], 'ordinary_dropout')

    require(isinstance(loaded, dict)
            and 'train' in loaded and 'validation' in loaded,
            'load_production_data must return train/validation case groups')
    compare_case_tensors(loaded['train'], train_cases, 'production cache train')
    compare_case_tensors(loaded['validation'], val_cases, 'production cache validation')
    inventory = {
        'train': case_tensor_inventory(loaded['train']),
        'validation': case_tensor_inventory(loaded['validation']),
    }
    require(inventory['train'] == case_tensor_inventory(train_cases),
            'Train tensor inventory mismatch vs load_production_data')
    require(inventory['validation'] == case_tensor_inventory(val_cases),
            'Validation tensor inventory mismatch vs load_production_data')
    if 'actual_tensor_inventory' in loaded:
        require(loaded['actual_tensor_inventory']['train'] == inventory['train'],
                'load_production_data train inventory drift')
        require(loaded['actual_tensor_inventory']['validation'] == inventory['validation'],
                'load_production_data validation inventory drift')
    return {
        'parent_binding': {
            'parent_campaign_complete': binding['parent_campaign_complete'],
            'parent_control_complete': binding['parent_control_complete'],
            'parent_files': binding['parent_files'],
        },
        'w0_file_sha256': digest,
        'cache_tensor_inventory': inventory,
        'cache_binding': (
            'Supplied TRAIN/validation tensors revalidated against known '
            'load_production_data output (geometry/labels/myoma/voxel/hashes). '
            'Local preparation monkeypatches load_production_data with synthetic '
            'data only; no real MRI decode and no arbitrary echo callback.'),
    }


def measured_compute():
    return {
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def audit_arm_streams(folder, cfg, train_cases, split, parent_streams, arm):
    """Replay every batch vs parent + live p.batches; recompute every mask.

    Batches are streamed one-at-a-time: mask verification for step k happens
    before materializing step k+1 (no full-epoch tensor list).
    """
    epochs = cfg['additional_epochs']
    steps = cfg['steps_per_epoch']
    seed = cfg['seed']
    channels = tuple(cfg['model_channels'])
    checked_batches = 0
    checked_masks = 0
    actual_streams = {}
    for epoch in range(1, epochs + 1):
        path = child_file(folder, f'streams/epoch_{epoch:02d}.json')
        rows = read_json(path)
        require(len(rows) == steps, f'{arm}: incomplete stream epoch {epoch}')
        parent_rows = parent_streams[str(epoch)]
        require(len(parent_rows) == steps, f'{arm}: parent stream length epoch {epoch}')
        live_iter = p.batches(train_cases, cfg['slices'], cfg['batch_size'],
                              epoch, seed, steps)
        for step, (saved, parent_row) in enumerate(zip(rows, parent_rows)):
            try:
                images, targets, live_row = next(live_iter)
            except StopIteration as exc:
                raise ValueError(f'{arm}: live replay short epoch {epoch}') from exc
            assert_common_equal(common_record(saved), common_record(parent_row),
                                f'{arm} parent e{epoch}s{step}')
            assert_common_equal(common_record(saved), common_record(live_row),
                                f'{arm} live e{epoch}s{step}')
            require(len(saved['identities']) == cfg['batch_size'],
                    f'{arm}: batch identity count')
            require(all(pid in split['train'] for pid, _z in saved['identities']),
                    f'{arm}: non-TRAIN identity in stream')
            require(saved['dropout_p'] == ARM_P[arm]
                    and saved['dropout_arm'] == arm,
                    f'{arm}: stream dropout identity')
            verify_batch_masks(
                saved['dropout_mask_records'],
                arm=arm,
                seed=cfg['matched_dropout_seed'],
                epoch=epoch,
                step=step,
                model_channels=channels,
                input_shape=tuple(images.shape),
            )
            checked_batches += 1
            checked_masks += 1
        # Full epoch consumed; refuse trailing live batches.
        try:
            next(live_iter)
        except StopIteration:
            pass
        else:
            raise ValueError(f'{arm}: live replay longer than stream epoch {epoch}')
        actual_streams[epoch] = rows
    return {
        'checked_batches': checked_batches,
        'checked_mask_batches': checked_masks,
        'actual_streams': actual_streams,
        'stream_sha256': {
            str(epoch): p.json_sha(rows) for epoch, rows in actual_streams.items()
        },
    }


def patient_probability_loss(probability, truth):
    """Same soft Dice+BCE patient loss as fibroid.continuation.evaluate."""
    p = torch.from_numpy(np.asarray(probability)).float().clamp(1e-7, 1 - 1e-7)
    y = truth.float() if torch.is_tensor(truth) else torch.from_numpy(
        np.asarray(truth)).float()
    return float(
        F.binary_cross_entropy(p, y)
        + 1
        - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1))


def records_from_report_patients(patients):
    """Build summarize_records-compatible rows from saved patient evidence."""
    records = []
    for row in patients:
        require('false_positives' in row and 'lesions' in row,
                'Patient row missing component fields for aggregate reconcile')
        require('foreground_fraction_gt' in row and 'foreground_fraction_pred' in row,
                'Patient row missing foreground fractions for aggregate reconcile')
        records.append({
            'id': row['id'],
            'dice': row['dice'],
            'false_positives': row['false_positives'],
            'lesions': row['lesions'],
            'foreground_fraction_gt': row['foreground_fraction_gt'],
            'foreground_fraction_pred': row['foreground_fraction_pred'],
        })
    return records


def reconcile_summary_aggregates(summary, records, cutoff, phase, label):
    """Reconcile aggregates to patient evidence; catch wrong-prefix corruption too."""
    try:
        check_aggregate(summary, records, cutoff, phase)
    except AssertionError as exc:
        raise ValueError(f'{label}: aggregate mismatch: {exc}') from exc
    expected = summarize_records(records, cutoff)
    by_suffix = {}
    for key, value in expected.items():
        if value is None or isinstance(value, (int, float)):
            by_suffix[key.removeprefix('val_best/')] = value
    by_suffix['mean_foreground_fraction_gt'] = float(
        np.mean([r['foreground_fraction_gt'] for r in records]))
    by_suffix['mean_foreground_fraction_pred'] = float(
        np.mean([r['foreground_fraction_pred'] for r in records]))
    for key, actual in summary.items():
        if '/' not in str(key):
            continue
        _prefix, suffix = str(key).split('/', 1)
        if suffix not in AGGREGATE_SUFFIXES or suffix not in by_suffix:
            continue
        if not (actual is None or isinstance(actual, (int, float))):
            continue
        expected_value = by_suffix[suffix]
        if expected_value is None:
            require(actual is None, f'{label}: aggregate {key} should be null')
        else:
            require(actual is not None and abs(float(actual) - float(expected_value)) < 1e-9,
                    f'{label}: aggregate {key} mismatch vs patient evidence')


def reconcile_epoch_report(report, *, cfg, split, history_row, epoch, cutoff, label):
    require(report.get('split') == 'validation', f'{label}: wrong split')
    require([r['id'] for r in report['patients']] == list(split['validation']),
            f'{label}: patient coverage')
    dice = float(np.mean([row['dice'] for row in report['patients']]))
    require(math.isfinite(dice), f'{label}: nonfinite mean dice')
    if history_row is not None:
        require(abs(dice - float(history_row['val/dice'])) < 1e-12,
                f'{label}: report dice != history')
        require(int(history_row['epoch']) == epoch, f'{label}: history epoch cursor')
        require(int(history_row['steps']) == cfg['steps_per_epoch'],
                f'{label}: history steps')
    loss_key = None
    for candidate in (f'val/loss_patient_mean',
                      f'{report.get("phase", "val")}/loss_patient_mean'):
        if candidate in report.get('summary', {}):
            loss_key = candidate
            break
    require(loss_key is not None, f'{label}: missing finite loss field')
    loss = report['summary'][loss_key]
    require(isinstance(loss, (int, float)) and math.isfinite(loss),
            f'{label}: nonfinite loss')
    for row in report['patients']:
        require(math.isfinite(row['dice']), f'{label}: nonfinite patient dice')
        require(math.isfinite(row['foreground_fraction_gt'])
                and math.isfinite(row['foreground_fraction_pred']),
                f'{label}: nonfinite foreground fractions')
    records = records_from_report_patients(report['patients'])
    reconcile_summary_aggregates(
        report['summary'], records, cutoff, report.get('phase', 'val'), label)
    return {'dice': dice, 'loss': float(loss)}


def audit_preflight(folder, cfg, digest, stream_batches, arm):
    """Reconcile preflight fields to actual evidence, not mere presence."""
    preflight = read_json(child_file(folder, 'preflight_binding.json'))
    require(preflight.get('status') == 'passed', f'{arm}: preflight status')
    require(preflight.get('test_files_opened') == 0,
            f'{arm}: preflight test_files_opened must be 0')
    require(preflight.get('test_pixels_loaded') == 0,
            f'{arm}: preflight test_pixels_loaded must be 0')
    require(preflight.get('w0_parameter_digest') == digest,
            f'{arm}: preflight w0_parameter_digest != actual W0 digest')
    require(preflight.get('batches') == stream_batches,
            f'{arm}: preflight batches != additional_epochs*steps')
    require(preflight.get('additional_epochs') == cfg['additional_epochs'],
            f'{arm}: preflight additional_epochs drift')
    require(preflight.get('split_hash') == cfg['split_hash'],
            f'{arm}: preflight split_hash drift')
    require(preflight.get('fixture_mode') == cfg['fixture_mode'],
            f'{arm}: preflight fixture_mode drift')
    return preflight


def audit_completion_identity(done, cfg, digest, qualitative_slices, arm):
    """COMPLETE/TRAINING_COMPLETE must match actual config/W0/qual/endpoint."""
    require(done.get('config_sha256') == p.json_sha(cfg),
            f'{arm}: COMPLETE config_sha256 != actual config hash')
    require(done.get('w0_parameter_digest') == digest,
            f'{arm}: COMPLETE w0_parameter_digest != actual W0 digest')
    require(done.get('qualitative_slices') == qualitative_slices,
            f'{arm}: COMPLETE qualitative_slices != actual montage count')
    require(cfg.get('fixture_mode') in ('synthetic', 'production'),
            f'{arm}: unknown completion fixture mode')
    primary_endpoint = ('final_epoch_12' if cfg['fixture_mode'] == 'production'
                        else 'final')
    require(done.get('primary_endpoint') == cfg['primary_endpoint'] == primary_endpoint,
            f'{arm}: primary endpoint must match fixed mode-specific final endpoint')
    require(done.get('secondary_endpoint') == 'best_including_epoch0',
            f'{arm}: secondary endpoint drift')


def audit_history_and_completion(folder, cfg, done, stream_info, split, cutoff, digest):
    history = read_json(child_file(folder, 'history.json'))
    epochs = cfg['additional_epochs']
    steps = cfg['steps_per_epoch']
    require([h['epoch'] for h in history] == list(range(1, epochs + 1)),
            'History epoch coverage')
    require(done['completed_epochs'] == epochs
            and done['completed_updates'] == epochs * steps
            and done['expected_updates'] == epochs * steps,
            'Completion update counts')
    assert_explicit_zero_test_pixels(done, 'completion')
    require(done['acceptance_marker'] is False
            and done['launch_approval'] is False,
            'Completion must not claim acceptance/launch')
    require(done['secondary_endpoint'] == 'best_including_epoch0',
            'Best must remain epoch0-eligible secondary')
    epoch0 = read_json(child_file(folder, 'epoch_zero.json'))
    initial = float(np.mean([row['dice'] for row in epoch0['patients']]))
    require(math.isfinite(initial) and abs(initial - done['initial_w0_dice']) < 1e-12,
            'Epoch0 / completion W0 dice mismatch')
    require([r['id'] for r in epoch0['patients']] == list(split['validation']),
            'Epoch0 validation coverage')
    epoch0_info = reconcile_epoch_report(
        epoch0, cfg=cfg, split=split, history_row=None, epoch=0, cutoff=cutoff,
        label='epoch_zero')
    selected_epoch, selected_dice = first_strict_best_epoch(initial, history)
    require(done['best_epoch'] == selected_epoch,
            'Selected best epoch != first strict maximum under epoch0-eligible rule')
    require(abs(selected_dice - done['best_student_dice']) < 1e-12,
            'Selected best dice mismatch')
    epoch_reports = {0: epoch0_info}
    for hist, epoch in zip(history, range(1, epochs + 1)):
        require(hist['steps'] == steps
                and hist['completed_updates'] == epoch * steps,
                f'History update count epoch {epoch}')
        require(all(math.isfinite(v) for v in hist.values()
                    if isinstance(v, (int, float))),
                f'Nonfinite history epoch {epoch}')
        rows = stream_info['actual_streams'][epoch]
        require(hist['center_stream_sha256'] == p.json_sha(
            [{k: r[k] for k in MATCHED_KEYS} for r in rows]),
            f'History center digest epoch {epoch}')
        require(hist['index_stream_sha256'] == p.json_sha([r['indices'] for r in rows]),
                f'History index digest epoch {epoch}')
        require(hist['dropout_stream_sha256'] == p.json_sha(
            [r['dropout_mask_records'] for r in rows]),
            f'History dropout digest epoch {epoch}')
        report = read_json(child_file(folder, f'epoch_{epoch:02d}.json'))
        epoch_reports[epoch] = reconcile_epoch_report(
            report, cfg=cfg, split=split, history_row=hist, epoch=epoch,
            cutoff=cutoff, label=f'epoch_{epoch:02d}')
        running_best_epoch, running_best_dice = first_strict_best_epoch(
            initial, history[:epoch])
        require(int(hist['best/epoch']) == running_best_epoch,
                f'History best/epoch cursor wrong at epoch {epoch}')
        require(abs(float(hist['best/val_dice']) - running_best_dice) < 1e-12,
                f'History best/val_dice != running best at epoch {epoch}')
        # Logged history numeric fields must match the epoch report summary.
        for key, value in hist.items():
            if not isinstance(value, (int, float)):
                continue
            if key in report.get('summary', {}):
                require(abs(float(value) - float(report['summary'][key])) < 1e-12,
                        f'History {key} != epoch_{epoch:02d} summary')
            elif key.startswith('val/') and key != 'val/dice':
                require(key in report.get('summary', {}),
                        f'History {key} missing from epoch_{epoch:02d} summary')
    return {
        'initial_w0_dice': initial,
        'history_epochs': epochs,
        'selected_best_epoch': selected_epoch,
        'selected_best_dice': selected_dice,
        'epoch_reports': epoch_reports,
        'w0_parameter_digest': digest,
    }


def audit_checkpoints(folder, cfg, done, initial_state, stream_info):
    results = {}
    epochs = cfg['additional_epochs']
    for phase, name in (('best', 'best'), ('final', 'last')):
        epoch = done['best_epoch'] if phase == 'best' else epochs
        payload = torch.load(child_file(folder, f'{name}.pt'),
                             map_location='cpu', weights_only=False)
        stream_sha = None if epoch == 0 else p.json_sha(
            stream_info['actual_streams'][epoch])
        results[phase] = inspect_checkpoint(
            payload,
            initial_state=initial_state,
            expected_config=cfg,
            expected_epoch=epoch,
            expected_best_epoch=done['best_epoch'],
            expected_best_dice=done['best_student_dice'],
            expected_stream_sha256=stream_sha,
        )
    return results


@torch.no_grad()
def audit_probabilities_and_qualitative(folder, cfg, val_cases, train_cases, device):
    """Re-infer every best/final volume in eval mode with NO dropout; exact match."""
    cutoff = training_size_cutoff(train_cases)
    out = {}
    for phase, ckpt_name in (('best', 'best.pt'), ('final', 'last.pt')):
        metrics = read_json(child_file(folder, f'{phase}_metrics.json'))
        qual = read_json(child_file(folder, f'qualitative_{phase}.json'))
        require(metrics.get('split') == 'validation', f'{phase}: wrong split')
        require(qual.get('phase') == phase,
                f'{phase}: qualitative phase identity mismatch')
        require(qual.get('split') == 'validation' and qual.get('threshold') == 0.5,
                f'{phase}: qualitative identity')
        require(metrics['patient_ids'] == [c['id'] for c in val_cases]
                and [r['id'] for r in metrics['patients']] == [c['id'] for c in val_cases],
                f'{phase}: validation coverage')
        expected_slices = {(c['id'], z) for c in val_cases for z in range(len(c['image']))}
        require({(r['patient'], r['slice']) for r in qual['rows']} == expected_slices,
                f'{phase}: incomplete montage coverage')
        require(qual['n_patients'] == len(val_cases)
                and qual['n_slices'] == len(expected_slices) == len(qual['rows']),
                f'{phase}: qualitative counts')
        image_paths = [row['image'] for row in qual['rows']]
        require(len(image_paths) == len(set(image_paths)),
                f'{phase}: duplicate qualitative image paths')

        payload = torch.load(child_file(folder, ckpt_name),
                             map_location=device, weights_only=False)
        model = UNet(1, channels=tuple(cfg['model_channels']), variant='standard')
        model.load_state_dict(payload['model'])
        model.to(device)
        bn = FrozenBNRunningStats(model)
        model.eval()
        bn.enforce(model)
        # Explicit: no MatchedDropout / no training mode — eval only.
        require(not model.training, f'{phase}: model must stay in eval')

        volumes = 0
        montages = 0
        recomputed_patients = []
        recomputed_losses = []
        for case, saved_row in zip(val_cases, metrics['patients']):
            fresh = predict_volume(model, case, cfg['slices'], device)
            require(np.isfinite(fresh).all() and fresh.min() >= 0 and fresh.max() <= 1,
                    f'{phase}: nonfinite or out-of-range probability')
            require(fresh.shape == case['myoma'].shape,
                    f'{phase}: probability geometry')
            npz = child_file(folder, f"qualitative/{phase}/{case['id']}.npz")
            with np.load(npz, allow_pickle=False) as values:
                saved = values['probability']
            # Exact same-runtime equality — no tolerance to hide mismatch.
            require(np.array_equal(fresh, saved),
                    f'{phase}: saved/fresh probability mismatch for {case["id"]}')
            truth = case['myoma'].numpy()
            labels = case['labels'].numpy()
            pred = saved >= 0.5
            loss = patient_probability_loss(saved, case['myoma'])
            require(math.isfinite(loss), f'{phase}: nonfinite recomputed loss')
            recomputed_losses.append(loss)
            rec = patient_record(case['id'], saved, truth, cutoff)
            rec['foreground_fraction_gt'] = float(truth.mean())
            rec['foreground_fraction_pred'] = float(pred.mean())
            for key, value in rec.items():
                require(key in saved_row, f'{phase}: missing patient field {key}')
                if isinstance(value, float):
                    require(abs(saved_row[key] - value) < 1e-12,
                            f'{phase}: patient metric {key}')
                else:
                    require(saved_row[key] == value,
                            f'{phase}: patient field {key}')
            recomputed_patients.append(rec)
            volumes += 1
            for row in qual['rows']:
                if row['patient'] != case['id']:
                    continue
                z = row['slice']
                image_path = child_file(folder, row['image'])
                with Image.open(image_path) as image:
                    image.verify()
                # Re-open after verify (verify closes exclusive access on some PIL).
                with Image.open(image_path) as image:
                    require(image.size[0] > 0 and image.size[1] > 0,
                            f'{phase}: empty montage')
                gt, pd = truth[z], pred[z]
                tp = int((gt & pd).sum())
                fp = int((~gt & pd).sum())
                fn = int((gt & ~pd).sum())
                require(row['tp'] == tp and row['fp'] == fp and row['fn'] == fn,
                        f'{phase}: slice TP/FP/FN {case["id"]}:{z}')
                require(row['gt_pixels'] == int(gt.sum()),
                        f'{phase}: slice gt_pixels {case["id"]}:{z}')
                expected_slice_dice = (
                    2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0)
                require(abs(float(row['slice_dice']) - expected_slice_dice) < 1e-12,
                        f'{phase}: slice_dice {case["id"]}:{z}')
                require(row['fp_wall'] == int((pd & ~gt & (labels[z] == 1)).sum())
                        and row['fp_background'] == int(
                            (pd & ~gt & (labels[z] == 0)).sum()),
                        f'{phase}: wall/background FP {case["id"]}:{z}')
                require(row['patient'] == case['id'] and row['slice'] == z,
                        f'{phase}: slice identity')
                montages += 1
        bn.assert_unchanged(model, label=phase)
        # Full aggregate component/small/FP/foreground reconciliation, all prefixes.
        reconcile_summary_aggregates(
            metrics['summary'], recomputed_patients, cutoff, phase, phase)
        prefix = metric_prefix(metrics['summary'], phase)
        loss_key = f'{prefix}/loss_patient_mean'
        # final_metrics may retain val/loss_patient_mean from evaluate phase.
        if loss_key not in metrics['summary'] and phase == 'final':
            loss_key = 'val/loss_patient_mean'
        require(loss_key in metrics['summary'], f'{phase}: missing loss aggregate')
        require(math.isfinite(metrics['summary'][loss_key]),
                f'{phase}: nonfinite loss aggregate')
        expected_loss = float(np.mean(recomputed_losses))
        require(abs(float(metrics['summary'][loss_key]) - expected_loss) < 1e-12,
                f'{phase}: loss_patient_mean != recomputed from saved probabilities')
        # Also catch wrong-prefix loss corruption (e.g. val/ on best report).
        for key, actual in metrics['summary'].items():
            if not str(key).endswith('/loss_patient_mean'):
                continue
            if not isinstance(actual, (int, float)):
                continue
            require(abs(float(actual) - expected_loss) < 1e-12,
                    f'{phase}: loss field {key} != recomputed from probabilities')
        mean_dice = float(np.mean([r['dice'] for r in recomputed_patients]))
        require(math.isfinite(mean_dice), f'{phase}: nonfinite mean dice')
        expected_summary = summarize_records(recomputed_patients, cutoff)
        out[phase] = {
            'volumes': volumes,
            'montages': montages,
            'mean_dice': mean_dice,
            'patients': recomputed_patients,
            'aggregate_prefix': prefix,
            'loss_patient_mean': float(metrics['summary'][loss_key]),
            'recomputed_loss_patient_mean': expected_loss,
            'recomputed_aggregate': {
                k: expected_summary[k] for k in expected_summary
                if isinstance(expected_summary[k], (int, float)) or expected_summary[k] is None
            },
            'dropout_active_during_eval': False,
        }
    return out


def refuse_unbound_execution_sources(root, inventory):
    """Unexpected execution sources must fail closed, not merely be hashed."""
    root = Path(root)
    top = {path.name for path in root.iterdir()}
    unexpected_top = top - ALLOWED_STUDY_TOP_LEVEL
    require(not unexpected_top,
            f'Unexpected unbound study top-level artifacts: {sorted(unexpected_top)}')
    for rel in inventory:
        path = Path(rel)
        suffix = path.suffix.lower()
        if suffix in {'.py', '.sh', '.bash', '.ipynb'} or path.name.endswith('.py'):
            raise ValueError(
                f'Unexpected unbound execution source (not merely inventoried): {rel}')


def inventory_study(root):
    root = Path(root).resolve()
    require(root.is_dir() and not root.is_symlink(), 'Study root must be a real directory')
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlink in study tree refused: {path}')
        if path.is_file():
            rel = str(path.relative_to(root))
            require('..' not in Path(rel).parts, f'Traversal in inventory: {rel}')
            files[rel] = {
                'sha256': file_sha256(path),
                'bytes': path.stat().st_size,
            }
    refuse_unbound_execution_sources(root, files)
    return files


def audit_dropout_study(study_root, *, expected, train_cases, val_cases, device='cpu'):
    """Read-only full artifact audit. Returns evidence dict; writes nothing."""
    caller_rng = capture_full_rng()
    initial_snapshot = copy.deepcopy(expected['initial_state'])
    train_ids_before = [c['id'] for c in train_cases]
    val_ids_before = [c['id'] for c in val_cases]
    started = time.monotonic()
    try:
        mode = validate_expected(expected)
        root = Path(study_root)
        require(root.is_dir() and not root.is_symlink(), 'Study root invalid')
        refuse_failure_markers(root)
        require(not (root / 'AUDIT_PASSED.json').exists()
                and not (root / 'DROPOUT_AUDIT.json').exists(),
                'Pre-existing acceptance/audit marker refused')

        production_binding = None
        if mode == 'production':
            production_binding = bind_production_trust(
                expected, train_cases, val_cases)

        split = expected['split']
        require(p.validate_split(split) == expected['control_config']['split_hash'],
                'Trusted split_hash binding failed')
        require([c['id'] for c in train_cases] == list(split['train']),
                'Train membership mismatch')
        require([c['id'] for c in val_cases] == list(split['validation']),
                'Validation membership mismatch')
        flat = list(split['train']) + list(split['validation']) + list(
            split['test_not_loaded'])
        require(len(set(flat)) == len(flat), 'Split not disjoint')

        # Reproduce original W0 evaluation (eval, no dropout) on the requested device.
        device_obj = torch.device(device)
        model = UNet(1, channels=tuple(expected['control_config']['model_channels']),
                     variant='standard')
        model.load_state_dict(expected['initial_state'])
        model.to(device_obj)
        bn = FrozenBNRunningStats(model)
        model.eval()
        bn.enforce(model)
        w0_probs = [predict_volume(model, case, expected['control_config']['slices'],
                                   device_obj) for case in val_cases]
        cutoff = training_size_cutoff(train_cases)
        w0_dice = float(np.mean([
            patient_record(case['id'], prob, case['myoma'].numpy(), cutoff)['dice']
            for case, prob in zip(val_cases, w0_probs)
        ]))
        require(math.isfinite(w0_dice), 'Nonfinite W0 dice')
        if mode == 'production':
            require(abs(w0_dice - PRODUCTION_W0_DICE) < PRODUCTION_W0_DICE_TOL,
                    'Production resized-grid W0 Dice mismatch')

        arm_results = {}
        for arm in ARMS:
            folder = root / arm
            require(folder.is_dir() and not folder.is_symlink(), f'Missing arm: {arm}')
            for name in REQUIRED_ARM_FILES:
                child_file(folder, name)
            cfg = read_json(child_file(folder, 'config.json'))
            trusted = expected['control_config'] if arm == 'control' else expected[
                'ordinary_dropout_config']
            require(cfg == trusted, f'{arm}: config differs from trusted expectation')
            require(read_json(child_file(folder, 'split_ids.json')) == split,
                    f'{arm}: split_ids drift')
            done = read_json(child_file(folder, 'COMPLETE.json'))
            training_done = read_json(child_file(folder, 'TRAINING_COMPLETE.json'))
            require(done == training_done, f'{arm}: COMPLETE/TRAINING_COMPLETE drift')
            require(done['execution'] == EXECUTION and done['arm'] == arm,
                    f'{arm}: completion identity')
            require(abs(done['initial_w0_dice'] - w0_dice) < 1e-12,
                    f'{arm}: epoch0 W0 dice != reproduced W0')

            assert_explicit_zero_test_pixels(cfg, f'{arm} config')
            if mode == 'production':
                assert_fixed_production_protocol(cfg, arm)
            w0_digest = parameter_digest(expected['initial_state'])
            require(w0_digest == expected['initialization_sha256'],
                    f'{arm}: trusted initialization digest drift')
            expected_batches = cfg['additional_epochs'] * cfg['steps_per_epoch']
            preflight = audit_preflight(
                folder, cfg, w0_digest, expected_batches, arm)
            stream_info = audit_arm_streams(
                folder, cfg, train_cases, split, expected['parent_streams'], arm)
            require(stream_info['checked_batches'] == expected_batches,
                    f'{arm}: checked batch count != config budget')
            hist_info = audit_history_and_completion(
                folder, cfg, done, stream_info, split, cutoff, w0_digest)
            ckpt_info = audit_checkpoints(
                folder, cfg, done, expected['initial_state'], stream_info)
            qual_info = audit_probabilities_and_qualitative(
                folder, cfg, val_cases, train_cases, device_obj)
            # Runner records qualitative_slices from the best-phase export length.
            audit_completion_identity(
                done, cfg, w0_digest, qual_info['best']['montages'], arm)
            require(abs(qual_info['final']['mean_dice'] - done['final_student_dice']) < 1e-12,
                    f'{arm}: final dice mismatch')
            require(abs(qual_info['best']['mean_dice'] - done['best_student_dice']) < 1e-12,
                    f'{arm}: best dice mismatch')
            if done['best_epoch'] == 0:
                require(abs(qual_info['best']['mean_dice'] - w0_dice) < 1e-12,
                        f'{arm}: best@0 must equal W0')

            if mode == 'production':
                require(cfg['additional_epochs'] == 12
                        and cfg['steps_per_epoch'] == 291
                        and stream_info['checked_batches'] == 291 * 12,
                        f'{arm}: production 291x12 batch count')

            arm_results[arm] = {
                'complete': done,
                'preflight': {
                    'test_files_opened': preflight['test_files_opened'],
                    'test_pixels_loaded': preflight['test_pixels_loaded'],
                    'batches': preflight['batches'],
                    'w0_parameter_digest': preflight['w0_parameter_digest'],
                },
                'streams': {
                    'checked_batches': stream_info['checked_batches'],
                    'checked_mask_batches': stream_info['checked_mask_batches'],
                    'stream_sha256': stream_info['stream_sha256'],
                },
                'history': hist_info,
                'checkpoints': ckpt_info,
                'phases': {
                    phase: {k: v for k, v in info.items() if k != 'patients'}
                    for phase, info in qual_info.items()
                },
                'patients': {
                    phase: info['patients'] for phase, info in qual_info.items()
                },
            }

        # Equal arm epoch0.
        require(abs(arm_results['control']['complete']['initial_w0_dice']
                    - arm_results['ordinary_dropout']['complete']['initial_w0_dice'])
                < 1e-12,
                'Arm epoch0 W0 dice unequal')
        require(parameter_digest(expected['initial_state'])
                == parameter_digest(initial_snapshot),
                'Trusted initial_state mutated during audit')

        inventory = inventory_study(root)
        # Unbound unexpected top-level execution markers.
        for banned in ('AUDIT_PASSED.json', 'DROPOUT_AUDIT.json', 'MEAN_TEACHER_AUDIT.json'):
            require(banned not in inventory, f'Unexpected acceptance artifact: {banned}')

        elapsed = time.monotonic() - started
        return {
            'status': 'dropout_artifacts_checked_local_preparation',
            'execution': EXECUTION,
            'fixture_mode': mode,
            'study_root': str(root.resolve()),
            'arms': ARMS,
            'arm_results': arm_results,
            'w0_dice_reproduced': w0_dice,
            'production_w0_dice_target': (
                PRODUCTION_W0_DICE if mode == 'production' else None),
            'production_binding': production_binding,
            'artifact_inventory': inventory,
            'artifact_inventory_sha256': p.json_sha(
                {k: v['sha256'] for k, v in inventory.items()}),
            'test_pixels_loaded': 0,
            'optimizer_updates_performed_by_auditor': 0,
            'acceptance_marker_written': False,
            'launch_approval': False,
            'writes': False,
            'network': False,
            'optimizer_audit_boundary': OPTIMIZER_AUDIT_BOUNDARY,
            'timings': {
                'audit_seconds': elapsed,
                'resource_measurement': (
                    'synthetic_fixture_audit_timings_not_production'
                    if mode == 'synthetic'
                    else 'local_wall_clock_not_budget_authority'),
            },
            'limitations': [
                'One fold/seed; repeated validation selection',
                'Best is secondary; final primary; epoch0 eligible; '
                'first strict maximum tie rule',
                'Synthetic fixtures are not production resource estimates',
                OPTIMIZER_AUDIT_BOUNDARY,
                'Production cache binding calls known load_production_data; '
                'local prep monkeypatches that function only (no echo callback); '
                'canonical volume mounts remain a future worker gate',
                'Cancelled historical parent remains incomplete',
                'No clinical or external-generalization claim',
            ],
            'scope': (
                'Full local artifact audit of saved Dropout study outputs; not '
                'launch approval, publication, or paid-job authority'),
        }
    finally:
        restore_full_rng(caller_rng)
        after = capture_full_rng()
        assert_rng_equal(caller_rng, after)
        require([c['id'] for c in train_cases] == train_ids_before, 'Train cases mutated')
        require([c['id'] for c in val_cases] == val_ids_before, 'Val cases mutated')
        require(parameter_digest(expected['initial_state'])
                == parameter_digest(initial_snapshot),
                'Initial state mutated')

"""Ordinary Dropout vs matched control — local preparation loop only.

Two arms: control p=0 and ordinary_dropout p=0.1 with MatchedDropout after every
standard-UNet ReLU. Not a production launcher, auditor, or paid-job authority.

Parent compatibility note
-------------------------
Archived ``p.make_config`` uses ``additional_epochs`` (not ``epochs``) and does
not embed train/validation/test membership lists. Membership is a separately
verified ``split`` dict ``{train, validation, test_not_loaded}`` whose digest
must equal ``config['split_hash']``. This module never invents a conflicting
``epochs`` key; runtime budget always reads ``additional_epochs``.
"""
from __future__ import annotations

import copy
import json
import random
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from fibroid import paired_continuation as p
from fibroid.continuation import evaluate, export_qualitative, serial_report, numeric_summary
from fibroid.frozen_bn import FrozenBNRunningStats, is_bn_running_buffer_name
from fibroid.losses import DiceBCELoss
from fibroid.model import UNet
from fibroid.paired_augmentation import MATCHED_KEYS, VERSION, numerical_environment
from fibroid.train import capture_rng, restore_rng
from fibroid.train_rsc5 import (
    W0_EXPECTED_SHA256, assert_finite_gradients, assert_finite_parameters)
from campaigns.elva_20261127.matched_dropout import MatchedDropout, keyed_mask


EXECUTION = 'ordinary_dropout_v2'
ARMS = ('control', 'ordinary_dropout')
ARM_P = {'control': 0.0, 'ordinary_dropout': 0.1}
# Exact legacy fibroid source identity (not a live rehash substitute).
LEGACY_SOURCE_SHA256 = (
    '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540')
PRODUCTION_SPATIAL = (256, 256)
# AnatomySlices yields myoma + wall + cavity binary channels.
PRODUCTION_TARGET_CHANNELS = 3

# Center MATCHED_KEYS plus one-channel full-input / relative-noise / channel
# metadata from paired_augment. Parent suppression_* fields are excluded.
STREAM_GEOMETRY_KEYS = ('channels', 'relative_noise', 'full_augmented_input')
COMMON_RECORD_KEYS = MATCHED_KEYS + STREAM_GEOMETRY_KEYS + (
    'step', 'epoch', 'indices', 'identities', 'indices_sha256', 'gate_hash')
EXCLUDED_PARENT_STREAM_KEYS = ('suppression_active', 'suppression_stats')

# Keys this module may set or change relative to an archived parent control.
DROPOUT_ONLY_KEYS = frozenset({
    'arm', 'dropout_p', 'matched_dropout_seed', 'dropout_kind', 'execution',
    'fixture_mode', 'primary_endpoint', 'selection_limit', 'comparison_note',
    'initialization_sha256',  # synthetic only
})

# Absolute production scalars — validated in builder AND direct arm entry.
# Parent-identity copy alone is not sufficient if the parent itself is wrong.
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
PRODUCTION_SPLIT_COUNTS = (204, 36, 60)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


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


@contextmanager
def isolated_full_rng():
    state = capture_full_rng()
    try:
        yield
    finally:
        restore_full_rng(state)


def parameter_digest(state):
    return p.json_sha({
        k: (v.detach().cpu().contiguous().numpy().tobytes().hex()
            if torch.is_tensor(v) else v)
        for k, v in sorted(state.items())
    })


def epoch_budget(cfg):
    """Runtime epoch count from archived parent schema key ``additional_epochs``."""
    require('additional_epochs' in cfg, 'Parent schema requires additional_epochs')
    require('epochs' not in cfg,
            'Do not invent epochs; use archived additional_epochs only')
    n = cfg['additional_epochs']
    require(type(n) is int and n >= 1, 'additional_epochs must be positive int')
    return n


def assert_fixed_production_scalars(cfg):
    """Absolute fixed production protocol; wrong parent metadata must not pass."""
    for key, expected in PRODUCTION_FIXED.items():
        # test_pixels_loaded must be explicit in production metadata (not defaulted).
        require(key in cfg, f'Missing production fixed field: {key}')
        actual = cfg[key]
        if key == 'model_channels':
            require(list(actual) == list(expected),
                    f'Production fixed mismatch: {key}')
        else:
            require(actual == expected, f'Production fixed mismatch: {key}')


def assert_exact_nonfractional_int(value, expected, label):
    """Reject fractional optimizer steps; do not int()-truncate."""
    if torch.is_tensor(value):
        require(value.numel() == 1, f'{label}: step must be scalar')
        if value.is_floating_point():
            item = float(value.item())
            require(item == int(item), f'{label}: fractional step {item}')
            value = item
        else:
            value = int(value.item())
    require(isinstance(value, (int, float)) and not isinstance(value, bool),
            f'{label}: non-numeric step')
    require(float(value) == int(value), f'{label}: fractional step {value}')
    require(value == expected and int(value) == expected,
            f'{label}: step {value!r} != {expected}')


class NullSink:
    """Offline default sink; no network."""
    def __init__(self, out, cfg):
        self.out = Path(out)
        p.atomic_write_json(self.out / 'wandb.json', {
            'mode': 'null_sink', 'execution': EXECUTION, 'arm': cfg['arm']})

    def log(self, row):
        return None

    def finish(self, out, summary, best, rows):
        return None

    def fail(self):
        return None


def assert_output_root_absent(out):
    root = Path(out)
    require(not root.is_symlink() and not root.exists(),
            'Output root already exists')


def clone_state(state):
    return {k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v))
            for k, v in state.items()}


def assert_finite_state_dict(state, label):
    for name, value in state.items():
        if torch.is_tensor(value) and value.is_floating_point():
            require(torch.isfinite(value).all(),
                    f'Nonfinite {label}:{name}')


def assert_finite_optimizer(optimizer, label):
    for i, state in enumerate(optimizer.state.values()):
        for key, value in state.items():
            if torch.is_tensor(value) and value.is_floating_point():
                require(torch.isfinite(value).all(),
                        f'Nonfinite optimizer {label}:{i}:{key}')


def common_record(record):
    for banned in EXCLUDED_PARENT_STREAM_KEYS:
        require(banned not in record or record.get('suppression_active') is False,
                'Unexpected parent suppression in ordinary-dropout stream')
    missing = [k for k in COMMON_RECORD_KEYS if k not in record]
    require(not missing, f'Missing common stream fields: {missing}')
    return {k: record[k] for k in COMMON_RECORD_KEYS}


def assert_common_stream_match(reference, actual):
    try:
        p.assert_batch_match(reference, actual)
    except AssertionError as exc:
        raise RuntimeError(f'Common stream mismatch: {exc}') from exc
    for key in COMMON_RECORD_KEYS:
        require(key in reference and key in actual,
                f'Missing common stream key during match: {key}')
        require(reference[key] == actual[key],
                f'Common stream mismatch: {key}')


def build_parent_streams_from_cases(train_cases, cfg):
    """Independent parent labeled streams before training (synthetic fixtures)."""
    streams = {}
    epochs = epoch_budget(cfg)
    for epoch in range(1, epochs + 1):
        rows = []
        for _images, _targets, record in p.batches(
                train_cases, cfg['slices'], cfg['batch_size'], epoch,
                cfg['seed'], cfg['steps_per_epoch']):
            rows.append(json.loads(json.dumps(common_record(record), sort_keys=True)))
        require(len(rows) == cfg['steps_per_epoch'],
                f'Incomplete synthetic parent stream epoch {epoch}')
        streams[str(epoch)] = rows
    return streams


def _assert_parent_fields_preserved(base, cfg):
    """Every unchanged parent field must match; only DROPOUT_ONLY_KEYS may differ."""
    for key, value in base.items():
        if key in DROPOUT_ONLY_KEYS:
            continue
        require(key in cfg, f'Missing preserved parent field: {key}')
        require(cfg[key] == value, f'Parent identity drift: {key}')
    # Child must not invent non-dropout keys absent from parent (except documented).
    for key in cfg:
        if key in DROPOUT_ONLY_KEYS or key in base:
            continue
        raise RuntimeError(f'Unexpected non-parent config key: {key}')


def build_dropout_config(parent_control, *, arm, fixture_mode='synthetic',
                         synthetic_overrides=None):
    """Pure copy of archived parent control; only dropout identity metadata differ.

    Parent must follow ``p.make_config`` schema (``additional_epochs``, no embedded
    membership lists). Split evidence is supplied separately to training entry.
    """
    require(arm in ARMS, f'Unknown dropout arm: {arm!r}')
    require(fixture_mode in ('synthetic', 'production'), 'Unknown fixture_mode')
    base = copy.deepcopy(parent_control)
    require(base.get('arm') in (None, 'control'),
            'Parent control config required')
    require('additional_epochs' in base, 'Parent requires additional_epochs')
    require('epochs' not in base, 'Parent must not use invented epochs key')
    cfg = copy.deepcopy(base)
    cfg.update({
        'execution': EXECUTION,
        'arm': arm,
        'dropout_p': ARM_P[arm],
        'matched_dropout_seed': int(base.get('matched_dropout_seed', base.get('seed', 0))),
        'dropout_kind': (
            'elementwise_inverted_after_every_standard_unet_relu;'
            'not_Dropout2d;not_bottleneck_RSC;not_matched_attribution_ranking'),
        'fixture_mode': fixture_mode,
        'frozen_bn_running_stats': True,
        'bn_affine_trainable': True,
        'primary_endpoint': (
            'final_epoch_12' if fixture_mode == 'production' else 'final'),
        'selection_limit': (
            'One fold/seed, repeated validation reuse. Final primary; best '
            'secondary (epoch0 eligible). No clinical/generalization claim.'),
        'comparison_note': (
            'Ordinary Dropout placement/cardinality/scaling differs from channel '
            'Dropout2d and bottleneck RSC; report separately; no combined loss.'),
    })
    # Ordinary dropout comparison uses one resized slice (matches control parent).
    require(base.get('slices', 1) == 1, 'Parent control must be one-slice')
    cfg['slices'] = 1
    if fixture_mode == 'synthetic':
        require(synthetic_overrides is not None, 'Synthetic overrides required')
        # Overrides may change budget/channels/provenance labels for tiny fixtures.
        # They are applied before identity check is skipped for synthetic.
        cfg.update(copy.deepcopy(synthetic_overrides))
        cfg['fixture_mode'] = 'synthetic'
        cfg['arm'] = arm
        cfg['dropout_p'] = ARM_P[arm]
        cfg['execution'] = EXECUTION
        require('additional_epochs' in cfg and 'epochs' not in cfg,
                'Synthetic must keep additional_epochs schema')
        require(cfg['additional_epochs'] != 12 or cfg['steps_per_epoch'] != 291,
                'Synthetic fixture cannot claim full production budget')
    else:
        require(synthetic_overrides is None,
                'Production refuses synthetic overrides')
        _assert_parent_fields_preserved(base, cfg)
        require(cfg['slices'] == 1, 'Production slices must remain 1')
        # Absolute fixed scalars: a wrong parent must not authorize drift.
        assert_fixed_production_scalars(cfg)
    require(cfg['dropout_p'] == ARM_P[arm], 'Arm dropout probability mismatch')
    require(cfg['arm'] == arm, 'Arm identity mismatch')
    epoch_budget(cfg)
    return cfg


def validate_membership(train_cases, val_cases, split, cfg, *, test_sentinel_paths=()):
    require(set(split) == {'train', 'validation', 'test_not_loaded'},
            'Split must provide train/validation/test_not_loaded')
    train_ids = [c['id'] for c in train_cases]
    val_ids = [c['id'] for c in val_cases]
    require(train_ids == list(split['train']), 'Train membership/order mismatch')
    require(val_ids == list(split['validation']), 'Validation membership/order mismatch')
    digest = p.validate_split(split)
    require(digest == cfg['split_hash'], 'split_hash does not match split evidence')
    flat = list(split['train']) + list(split['validation']) + list(split['test_not_loaded'])
    require(len(set(flat)) == len(flat), 'Split memberships must be disjoint')
    for path in test_sentinel_paths:
        require(Path(path).is_file(), f'Missing test sentinel: {path}')
        # Never open/decode test pixel payloads; existence check only.
    return {
        'test_pixels_loaded': 0,
        'test_files_opened': 0,
        'test_sentinels_present': len(list(test_sentinel_paths)),
        'split_hash': digest,
        'train_count': len(split['train']),
        'validation_count': len(split['validation']),
        'test_not_loaded_count': len(split['test_not_loaded']),
    }


def measured_compute():
    return {
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def assert_production_protocol(cfg, split, proof, w0_path, w0_state=None):
    """Fail-closed fixed production checks at every public production entry.

    Binds actual W0 file bytes and split evidence. ``source_sha256`` must equal
    the exact legacy fibroid identity (not a live rehash substitute). Cache
    proof here is only a digest-string equality check against the supplied
    proof dict — full immutable parent/cache rehash remains a separate Main
    helper / future production gate.
    """
    require(cfg.get('fixture_mode') == 'production', 'Production protocol required')
    require(cfg.get('execution') == EXECUTION and cfg.get('arm') in ARMS,
            'Unreviewed dropout execution/arm')
    require(cfg['dropout_p'] == ARM_P[cfg['arm']], 'Arm/p mismatch')
    assert_fixed_production_scalars(cfg)
    counts = (len(split['train']), len(split['validation']),
              len(split['test_not_loaded']))
    require(counts == PRODUCTION_SPLIT_COUNTS, 'Production split counts mismatch')
    require(p.validate_split(split, expected_counts=PRODUCTION_SPLIT_COUNTS)
            == cfg['split_hash'],
            'Production split_hash binding failed')
    require(proof is not None and 'inventory_sha256' in proof,
            'Production requires cache inventory proof dict')
    require(proof['inventory_sha256'] == cfg['cache_inventory_sha256'],
            'Cache inventory digest-string mismatch (not a full cache rehash)')
    require(cfg['environment'] == numerical_environment(),
            'Environment drifted from measured runtime')
    require(cfg['compute'] == measured_compute(),
            'Compute drifted from measured runtime')
    require(w0_path is not None, 'Production requires trusted immutable W0 path')
    w0_path = Path(w0_path)
    require(w0_path.is_file(), 'Trusted W0 path missing')
    file_digest = p.file_sha256(w0_path)
    require(file_digest == W0_EXPECTED_SHA256,
            'Trusted W0 file digest is not the accepted raw W0')
    require(cfg['w0_sha256'] == file_digest,
            'Config w0_sha256 does not match actual W0 file')
    payload = torch.load(w0_path, map_location='cpu', weights_only=False)
    require('model' in payload, 'W0 payload missing model state')
    bound = payload['model']
    assert_finite_state_dict(bound, 'production_w0')
    if w0_state is not None:
        require(parameter_digest(w0_state) == parameter_digest(bound),
                'Supplied state dict does not match trusted W0 file')
    return clone_state(bound)


def resolve_initialization(cfg, *, w0_state=None, w0_path=None, split=None,
                           proof=None):
    """Bind actual initialization; production refuses unchecked arbitrary tensors."""
    if cfg['fixture_mode'] == 'production':
        return assert_production_protocol(cfg, split, proof, w0_path, w0_state)
    require(w0_state is not None, 'Synthetic requires explicit w0_state')
    assert_finite_state_dict(w0_state, 'synthetic_w0')
    digest = parameter_digest(w0_state)
    require(cfg.get('initialization_sha256') == digest,
            'Synthetic W0/init digest mismatch against actual state')
    return clone_state(w0_state)


def assert_case_geometry(cases, cfg, *, label='cases'):
    """Finite/aligned case volumes; production requires actual 256x256 values."""
    production = cfg.get('fixture_mode') == 'production'
    for case in cases:
        require('image' in case and 'labels' in case and 'myoma' in case,
                f'{label} missing image/labels/myoma')
        image, labels, myoma = case['image'], case['labels'], case['myoma']
        require(torch.is_tensor(image) and torch.is_tensor(labels)
                and torch.is_tensor(myoma), f'{label} tensors required')
        require(image.ndim == 3 and labels.ndim == 3 and myoma.ndim == 3,
                f'{label} DHW volumes required')
        require(image.shape == labels.shape == myoma.shape,
                f'{label} image/labels/myoma geometry mismatch')
        require(image.shape[0] >= 1 and image.shape[1] >= 1 and image.shape[2] >= 1,
                f'{label} empty volume')
        if production:
            require(tuple(image.shape[1:]) == PRODUCTION_SPATIAL,
                    f'{label} production spatial must be 256x256, got {tuple(image.shape[1:])}')
            require(image.is_floating_point(),
                    f'{label} production image must be floating dtype')
            require(labels.dtype in (torch.uint8, torch.int64, torch.int32, torch.long),
                    f'{label} unexpected labels dtype')
            # Match frozen p.load_verified_data: labels in range(5), including 4.
            uniq = set(int(v) for v in labels.unique().tolist())
            require(uniq <= set(range(5)),
                    f'{label} production label values outside range(5): {uniq}')
            require(myoma.dtype == torch.bool,
                    f'{label} production myoma must be bool')
            require(torch.equal(myoma, labels == 3),
                    f'{label} myoma must equal labels==3')
            require('voxel_ml' in case, f'{label} missing voxel_ml')
            voxel = case['voxel_ml']
            require(isinstance(voxel, (int, float)) and not isinstance(voxel, bool)
                    and np.isfinite(voxel) and float(voxel) > 0,
                    f'{label} voxel_ml must be finite and positive')
        require(torch.isfinite(image.float()).all(), f'{label} nonfinite image')
        if not production:
            require(labels.dtype in (torch.uint8, torch.int64, torch.int32, torch.long)
                    or labels.dtype == torch.bool,
                    f'{label} unexpected labels dtype')


def assert_batch_geometry(images, targets, cfg):
    require(images.ndim == 4 and targets.ndim == 4, 'NCHW tensors required')
    require(images.dtype == torch.float32 and targets.dtype == torch.float32,
            'CPU float32 batch tensors required')
    require(images.shape[0] == cfg['batch_size'], 'Batch size mismatch')
    require(images.shape[1] == 1, 'Ordinary dropout uses one-channel input')
    require(targets.shape[0] == images.shape[0], 'Target batch mismatch')
    require(targets.shape[2:] == images.shape[2:], 'Target spatial mismatch')
    require(images.shape[2] >= 1 and images.shape[3] >= 1, 'Empty spatial geometry')
    if cfg.get('fixture_mode') == 'production':
        require(tuple(images.shape[2:]) == PRODUCTION_SPATIAL,
                f'Production batch spatial must be 256x256, got {tuple(images.shape[2:])}')
        require(targets.shape[1] == PRODUCTION_TARGET_CHANNELS,
                f'Production target channels must be {PRODUCTION_TARGET_CHANNELS}')
    else:
        require(targets.shape[1] >= 1, 'Target channel inventory missing myoma')
    require(torch.isfinite(images).all() and torch.isfinite(targets).all(),
            'Nonfinite training tensors')
    myoma = targets[:, :1]
    require(((myoma == 0) | (myoma == 1)).all(), 'Binary myoma targets required')


def replay_parent_streams(train_cases, cfg, parent_streams):
    parent = copy.deepcopy(parent_streams)
    epochs = epoch_budget(cfg)
    expected = {str(i) for i in range(1, epochs + 1)}
    require(set(parent) == expected, 'Parent stream epoch coverage mismatch')
    proofs = []
    for epoch in range(1, epochs + 1):
        saved = parent[str(epoch)]
        require(len(saved) == cfg['steps_per_epoch'],
                f'Parent stream length mismatch epoch {epoch}')
        rebuilt = []
        for images, targets, record in p.batches(
                train_cases, cfg['slices'], cfg['batch_size'], epoch,
                cfg['seed'], cfg['steps_per_epoch']):
            assert_batch_geometry(images, targets, cfg)
            assert_common_stream_match(saved[len(rebuilt)], record)
            rebuilt.append(common_record(record))
        require(len(rebuilt) == cfg['steps_per_epoch'],
                f'Parent replay short epoch {epoch}')
        require(p.json_sha(rebuilt) == p.json_sha(
            [common_record(r) for r in saved]),
            f'Parent stream digest mismatch epoch {epoch}')
        proofs.append(p.json_sha(rebuilt))
    return {'status': 'passed', 'additional_epochs': epochs,
            'batches': epochs * cfg['steps_per_epoch'],
            'stream_sha256': proofs, 'test_pixels_loaded': 0}


def load_standard_unet_from_w0_state(state, channels):
    """Strict standard UNet load; do not use AnatomyUNet load_w0."""
    model = UNet(1, channels=tuple(channels), variant='standard')
    expected_keys = set(model.state_dict())
    require(set(state) == expected_keys,
            'W0 parameter inventory mismatch for standard UNet')
    model.load_state_dict(state, strict=True)
    assert_finite_parameters(model, 'load_w0')
    return model


def _write_failure(out, payload):
    out = Path(out)
    record = {**payload, 'attempt_id': uuid.uuid4().hex,
              'acceptance_marker': False, 'launch_approval': False}
    p.atomic_write_json(out / f'FAILED_attempt_{record["attempt_id"]}.json', record)
    if not (out / 'FAILED.json').exists():
        p.atomic_write_json(out / 'FAILED.json', record)


def _checkpoint(path, model, optimizer, cfg, epoch, best_epoch, best_dice,
                completed_updates, stream_rows, bn_snapshot, rng_state,
                *, trusted_parameter_keys):
    assert_finite_parameters(model, f'checkpoint_epoch{epoch}')
    assert_finite_optimizer(optimizer, f'checkpoint_epoch{epoch}')
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    require(set(model_state) == set(trusted_parameter_keys),
            'Checkpoint parameter inventory != trusted architecture/initial keys')
    require(set(bn_snapshot).issubset(set(model_state)),
            'BN snapshot keys missing from model inventory')
    for key, value in bn_snapshot.items():
        require(torch.equal(model_state[key].cpu(), value.cpu()),
                f'BN invariance broken at checkpoint: {key}')
    torch.save({
        'model': model_state,
        'optimizer': optimizer.state_dict(),
        'rng': rng_state,
        'config': cfg,
        'epoch': epoch,
        'next_epoch': epoch + 1,
        'best_epoch': best_epoch,
        'best_dice': best_dice,
        'completed_updates': completed_updates,
        'frozen_bn': {k: v.detach().cpu() for k, v in bn_snapshot.items()},
        'stream_sha256': p.json_sha(stream_rows) if stream_rows else None,
        'dropout_p': cfg['dropout_p'],
        'matched_dropout_seed': cfg['matched_dropout_seed'],
        'parameter_inventory_sha256': p.json_sha(sorted(model_state)),
    }, path)


def preflight_dropout_pair(
        study_root,
        *,
        train_cases,
        val_cases,
        parent_control_config,
        parent_streams,
        split,
        fixture_mode='synthetic',
        synthetic_overrides=None,
        w0_state=None,
        w0_path=None,
        proof=None,
        test_sentinel_paths=()):
    """Full validation before any owned mkdir/sink/model/optimizer."""
    study_root = Path(study_root)
    assert_output_root_absent(study_root)
    control_cfg = build_dropout_config(
        parent_control_config, arm='control', fixture_mode=fixture_mode,
        synthetic_overrides=synthetic_overrides)
    dropout_cfg = build_dropout_config(
        parent_control_config, arm='ordinary_dropout', fixture_mode=fixture_mode,
        synthetic_overrides=synthetic_overrides)
    access = validate_membership(
        train_cases, val_cases, split, control_cfg,
        test_sentinel_paths=test_sentinel_paths)
    # Same split binding for both arms.
    validate_membership(
        train_cases, val_cases, split, dropout_cfg,
        test_sentinel_paths=test_sentinel_paths)
    assert_case_geometry(train_cases, control_cfg, label='train')
    assert_case_geometry(val_cases, control_cfg, label='validation')
    bound = resolve_initialization(
        control_cfg, w0_state=w0_state, w0_path=w0_path, split=split, proof=proof)
    # Dropout arm must resolve identically.
    bound_drop = resolve_initialization(
        dropout_cfg, w0_state=w0_state, w0_path=w0_path, split=split, proof=proof)
    require(parameter_digest(bound) == parameter_digest(bound_drop),
            'Arm initialization binding mismatch')
    stream_proof = replay_parent_streams(train_cases, control_cfg, parent_streams)
    # Dropout budget/stream must match control (same parent overrides).
    require(epoch_budget(dropout_cfg) == epoch_budget(control_cfg),
            'Arm epoch budget mismatch')
    require(dropout_cfg['steps_per_epoch'] == control_cfg['steps_per_epoch'],
            'Arm steps mismatch')
    replay_parent_streams(train_cases, dropout_cfg, parent_streams)
    return {
        'control_cfg': control_cfg,
        'dropout_cfg': dropout_cfg,
        'w0_state': bound,
        'access': access,
        'stream_proof': stream_proof,
    }


def train_dropout_arm(
        train_cases,
        val_cases,
        out,
        cfg,
        parent_streams,
        split,
        *,
        w0_state=None,
        w0_path=None,
        proof=None,
        sink_factory=NullSink,
        device='cpu',
        test_sentinel_paths=()):
    """Train one ordinary-dropout or control arm with matched parent streams."""
    out = Path(out)
    caller_rng = capture_full_rng()
    owned = False
    sink = None
    try:
        assert_output_root_absent(out)
        require(cfg['execution'] == EXECUTION and cfg['arm'] in ARMS,
                'Unreviewed dropout execution/arm')
        require(cfg['dropout_p'] == ARM_P[cfg['arm']], 'Arm/p mismatch')
        require(cfg['frozen_bn_running_stats'] is True
                and cfg['bn_affine_trainable'] is True,
                'BN policy mismatch')
        require(cfg['slices'] == 1, 'Ordinary dropout uses one resized slice')
        require(cfg.get('auxiliary_weight', 0.0) == 0.0,
                'Ordinary dropout forbids auxiliary head loss')
        # Production revalidates fixed protocol at this direct entry (no skip flag).
        if cfg['fixture_mode'] == 'production':
            assert_fixed_production_scalars(cfg)
            bound = assert_production_protocol(
                cfg, split, proof, w0_path, w0_state)
        else:
            bound = resolve_initialization(
                cfg, w0_state=w0_state, w0_path=w0_path, split=split, proof=proof)
        access = validate_membership(
            train_cases, val_cases, split, cfg,
            test_sentinel_paths=test_sentinel_paths)
        assert_case_geometry(train_cases, cfg, label='train')
        assert_case_geometry(val_cases, cfg, label='validation')
        digest = parameter_digest(bound)
        trusted_parameter_keys = frozenset(bound)
        preflight = replay_parent_streams(train_cases, cfg, parent_streams)

        out.mkdir(parents=True, exist_ok=False)
        owned = True
        (out / 'streams').mkdir()
        p.atomic_write_json(out / 'config.json', cfg)
        p.atomic_write_json(out / 'split_ids.json', split)
        p.atomic_write_json(out / 'preflight_binding.json', {
            'status': 'passed', **preflight, **access,
            'fixture_mode': cfg['fixture_mode'],
            'w0_parameter_digest': digest,
            'schema_note': (
                'Budget reads additional_epochs; membership from split_ids, '
                'not embedded config lists'),
        })

        seed = cfg['seed']
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        device = torch.device(device)
        model = load_standard_unet_from_w0_state(
            bound, cfg['model_channels']).to(device)
        for name, _param in model.named_parameters():
            require(not is_bn_running_buffer_name(name),
                    'BN running buffer registered as parameter')
        for name, param in model.named_parameters():
            if '.weight' in name or name.endswith('bias'):
                # Affine parameters (including BN) remain trainable.
                require(param.requires_grad, f'Expected trainable parameter: {name}')
        bn = FrozenBNRunningStats(model)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        criterion = DiceBCELoss()
        history = []
        completed_updates = 0
        timings = {
            'train_seconds': 0.0,
            'eval_seconds': 0.0,
            'export_seconds': 0.0,
            'forward_with_masks_seconds': 0.0,
            'mask_replay_seconds': 0.0,
            'timing_note': (
                'forward_with_masks_seconds includes the model forward under '
                'MatchedDropout batch context; mask_replay_seconds is independent '
                'keyed_mask verification only. Neither is pure mask overhead nor '
                'a production resource/budget estimate.'),
            'resource_measurement': (
                'synthetic_fixture_timings_not_production'
                if cfg['fixture_mode'] == 'synthetic'
                else 'local_wall_clock_not_budget_authority'),
        }
        epochs = epoch_budget(cfg)

        with MatchedDropout(model, p=cfg['dropout_p'],
                            seed=cfg['matched_dropout_seed']) as controller:
            started = time.monotonic()
            initial = evaluate(
                model, val_cases, train_cases, cfg['slices'], device, bn,
                criterion, 'val')
            timings['eval_seconds'] += time.monotonic() - started
            best_dice = initial_dice = float(
                np.mean([row['dice'] for row in initial['patients']]))
            require(np.isfinite(best_dice), 'Nonfinite initial dice')
            best_epoch = 0
            p.atomic_write_json(out / 'epoch_zero.json', serial_report(initial))
            _checkpoint(out / 'best.pt', model, optimizer, cfg, 0, best_epoch,
                        best_dice, 0, [], bn.snapshot, capture_full_rng(),
                        trusted_parameter_keys=trusted_parameter_keys)

            with isolated_full_rng():
                sink = sink_factory(out, cfg)
                sink.log({'epoch': 0, 'val/dice': initial_dice,
                          **numeric_summary(initial)})

            parent = copy.deepcopy(parent_streams)
            for epoch in range(1, epochs + 1):
                epoch_start = time.monotonic()
                model.train()
                bn.enforce(model)
                rows = []
                loss_total = 0.0
                parent_rows = parent[str(epoch)]
                require(len(parent_rows) == cfg['steps_per_epoch'],
                        'Parent stream incomplete at train time')
                for step, (images, targets, record) in enumerate(p.batches(
                        train_cases, cfg['slices'], cfg['batch_size'], epoch,
                        cfg['seed'], cfg['steps_per_epoch'])):
                    assert_common_stream_match(parent_rows[step], record)
                    assert_batch_geometry(images, targets, cfg)
                    images = images.to(device)
                    targets = targets[:, :1].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    model.train()
                    bn.enforce(model)
                    forward_t0 = time.monotonic()
                    with controller.batch(epoch=epoch, step=step):
                        logits = model(images)
                    timings['forward_with_masks_seconds'] += (
                        time.monotonic() - forward_t0)
                    loss = criterion(logits, targets)
                    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite forward')
                    loss.backward()
                    assert_finite_gradients(model, f'epoch{epoch}')
                    optimizer.step()
                    assert_finite_parameters(model, f'epoch{epoch}')
                    assert_finite_optimizer(optimizer, f'epoch{epoch}')
                    bn.assert_unchanged(model, label=f'epoch{epoch}')
                    completed_updates += 1
                    # Persist mask metadata only (no dense mask arrays).
                    mask_meta = copy.deepcopy(controller.records)
                    replay_t0 = time.monotonic()
                    for row in mask_meta:
                        require('keep_mask_sha256' in row and 'shape' in row,
                                'Incomplete dropout mask provenance')
                        _, replay = keyed_mask(
                            tuple(row['shape']), p=cfg['dropout_p'],
                            seed=cfg['matched_dropout_seed'], epoch=epoch,
                            step=step, layer=row['layer'])
                        require(replay == row, 'Dropout mask replay mismatch')
                    timings['mask_replay_seconds'] += time.monotonic() - replay_t0
                    saved = common_record(record)
                    saved.update({
                        'dropout_p': cfg['dropout_p'],
                        'dropout_arm': cfg['arm'],
                        'matched_dropout_seed': cfg['matched_dropout_seed'],
                        'dropout_layers': [r['layer'] for r in mask_meta],
                        'dropout_mask_records': mask_meta,
                        'dropout_layer_count': len(mask_meta),
                    })
                    rows.append(saved)
                    loss_total += float(loss.detach())
                require(len(rows) == cfg['steps_per_epoch'],
                        'Incorrect optimizer update count')
                require(completed_updates == epoch * cfg['steps_per_epoch'],
                        'Cumulative update mismatch')
                p.atomic_write_json(out / 'streams' / f'epoch_{epoch:02d}.json', rows)
                timings['train_seconds'] += time.monotonic() - epoch_start

                started = time.monotonic()
                report = evaluate(
                    model, val_cases, train_cases, cfg['slices'], device, bn,
                    criterion, 'val')
                timings['eval_seconds'] += time.monotonic() - started
                dice = float(np.mean([row['dice'] for row in report['patients']]))
                require(np.isfinite(dice), 'Nonfinite validation dice')
                if dice > best_dice:
                    best_dice, best_epoch = dice, epoch
                    _checkpoint(out / 'best.pt', model, optimizer, cfg, epoch,
                                best_epoch, best_dice, completed_updates, rows,
                                bn.snapshot, capture_full_rng(),
                                trusted_parameter_keys=trusted_parameter_keys)
                _checkpoint(out / 'last.pt', model, optimizer, cfg, epoch,
                            best_epoch, best_dice, completed_updates, rows,
                            bn.snapshot, capture_full_rng(),
                            trusted_parameter_keys=trusted_parameter_keys)
                hist = {
                    'epoch': epoch,
                    'train/loss': loss_total / len(rows),
                    'val/dice': dice,
                    'best/val_dice': best_dice,
                    'best/epoch': best_epoch,
                    'steps': len(rows),
                    'completed_updates': completed_updates,
                    'seconds': time.monotonic() - epoch_start,
                    'center_stream_sha256': p.json_sha(
                        [{k: r[k] for k in MATCHED_KEYS} for r in rows]),
                    'index_stream_sha256': p.json_sha([r['indices'] for r in rows]),
                    'dropout_stream_sha256': p.json_sha(
                        [r['dropout_mask_records'] for r in rows]),
                    **numeric_summary(report),
                }
                history.append(hist)
                p.atomic_write_json(out / 'history.json', history)
                p.atomic_write_json(out / f'epoch_{epoch:02d}.json',
                                   serial_report(report))
                with isolated_full_rng():
                    sink.log(hist)

            p.atomic_write_json(out / 'final_metrics.json', serial_report(report))
            started = time.monotonic()
            export_qualitative(out, val_cases, report, 'final')
            timings['export_seconds'] += time.monotonic() - started
            best_payload = torch.load(
                out / 'best.pt', map_location=device, weights_only=False)
            model.load_state_dict(best_payload['model'])
            started = time.monotonic()
            best = evaluate(
                model, val_cases, train_cases, cfg['slices'], device, bn,
                criterion, 'best')
            timings['eval_seconds'] += time.monotonic() - started
            p.atomic_write_json(out / 'best_metrics.json', serial_report(best))
            started = time.monotonic()
            qualitative = export_qualitative(out, val_cases, best, 'best')
            timings['export_seconds'] += time.monotonic() - started

            expected_updates = epochs * cfg['steps_per_epoch']
            require(completed_updates == expected_updates, 'Final update mismatch')
            for state in optimizer.state.values():
                assert_exact_nonfractional_int(
                    state['step'], expected_updates, 'AdamW step')

            summary = {
                'status': 'complete',
                'execution': EXECUTION,
                'arm': cfg['arm'],
                'dropout_p': cfg['dropout_p'],
                'fixture_mode': cfg['fixture_mode'],
                'completed_epochs': epochs,
                'additional_epochs': epochs,
                'completed_updates': completed_updates,
                'expected_updates': expected_updates,
                'best_epoch': best_epoch,
                'best_student_dice': best_dice,
                'final_student_dice': float(
                    np.mean([row['dice'] for row in report['patients']])),
                'initial_w0_dice': initial_dice,
                'primary_endpoint': cfg['primary_endpoint'],
                'secondary_endpoint': 'best_including_epoch0',
                'test_pixels_loaded': 0,
                'qualitative_slices': len(qualitative),
                'config_sha256': p.json_sha(cfg),
                'w0_parameter_digest': digest,
                'timings': timings,
                'comparison_status': (
                    'pending independent audit; not launch approval'),
                'acceptance_marker': False,
                'launch_approval': False,
            }
            p.atomic_write_json(out / 'TRAINING_COMPLETE.json', summary)
            with isolated_full_rng():
                sink.finish(out, summary, best, qualitative)
            p.atomic_write_json(out / 'COMPLETE.json', summary)
            return {
                **summary,
                'out': str(out),
                'network': {
                    'pipeline_module_opens_sockets': False,
                    'injected_sink_may_network': sink_factory is not NullSink,
                    'note': (
                        'NullSink keeps the arm offline; a real logger sink may '
                        'perform W&B/network I/O.'),
                },
            }
    except BaseException as exc:
        if owned and out.exists():
            _write_failure(out, {
                'error': f'{type(exc).__name__}: {exc}',
                'arm': cfg.get('arm'),
                'owned_output_root': True,
            })
            try:
                with isolated_full_rng():
                    if sink is not None:
                        sink.fail()
            except Exception:
                pass
        raise
    finally:
        restore_full_rng(caller_rng)


def run_dropout_pair(
        study_root,
        *,
        train_cases,
        val_cases,
        parent_control_config,
        parent_streams,
        split,
        fixture_mode='synthetic',
        synthetic_overrides=None,
        w0_state=None,
        w0_path=None,
        proof=None,
        sink_factory=NullSink,
        device='cpu',
        test_sentinel_paths=()):
    """Sequential control then ordinary_dropout; local preparation only."""
    study_root = Path(study_root)
    caller_rng = capture_full_rng()
    results = {}
    owned = False
    try:
        prepared = preflight_dropout_pair(
            study_root,
            train_cases=train_cases,
            val_cases=val_cases,
            parent_control_config=parent_control_config,
            parent_streams=parent_streams,
            split=split,
            fixture_mode=fixture_mode,
            synthetic_overrides=synthetic_overrides,
            w0_state=w0_state,
            w0_path=w0_path,
            proof=proof,
            test_sentinel_paths=test_sentinel_paths)
        # mkdir only after full config/init/membership/stream preflight.
        study_root.mkdir(parents=True, exist_ok=False)
        owned = True
        p.atomic_write_json(study_root / 'pair_preflight.json', {
            'status': 'passed',
            **prepared['access'],
            **prepared['stream_proof'],
            'fixture_mode': fixture_mode,
            'acceptance_marker': False,
            'launch_approval': False,
        })
        results['control'] = train_dropout_arm(
            train_cases, val_cases,
            study_root / 'control', prepared['control_cfg'], parent_streams, split,
            w0_state=clone_state(prepared['w0_state']),
            w0_path=w0_path, proof=proof,
            sink_factory=sink_factory, device=device,
            test_sentinel_paths=test_sentinel_paths)
        results['ordinary_dropout'] = train_dropout_arm(
            train_cases, val_cases,
            study_root / 'ordinary_dropout', prepared['dropout_cfg'],
            parent_streams, split,
            w0_state=clone_state(prepared['w0_state']),
            w0_path=w0_path, proof=proof,
            sink_factory=sink_factory, device=device,
            test_sentinel_paths=test_sentinel_paths)
    except BaseException as exc:
        if owned and study_root.exists():
            p.atomic_write_json(study_root / 'PAIR_FAILED.json', {
                'error': f'{type(exc).__name__}: {exc}',
                'completed_arms': sorted(results),
                'acceptance_marker': False,
                'launch_approval': False,
            })
        raise
    finally:
        restore_full_rng(caller_rng)
    return {
        'status': 'ordinary_dropout_pair_completed_local_preparation',
        'execution': EXECUTION,
        'fixture_mode': fixture_mode,
        'study_root': str(study_root),
        'arms': results,
        'acceptance_marker': False,
        'launch_approval': False,
        'network': {
            'pipeline_module_opens_sockets': False,
            'injected_sink_may_network': sink_factory is not NullSink,
        },
        'comparison_note': prepared['control_cfg']['comparison_note'],
        'remaining_gates': [
            'independent full checkpoint/data/probability/output audit',
            'production wrapper/launcher',
            'resource measurement',
            'immutable archive',
            'budget review',
        ],
    }

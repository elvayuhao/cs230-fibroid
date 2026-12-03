"""Measured ordinary-Dropout kernels, not a worker, launcher or efficacy study.

Profiles the actual update path, full supplied validation set, exports, and
independent input/mask/checkpoint re-inference. Production data/mount/source
binding and a bounded paid wrapper MUST precede any real-data use. The eight
update weights live only in smoke.pt and can never initialize production.
"""
from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from campaigns.elva_20261127 import dropout_runner as runner
from campaigns.elva_20261127 import dropout_checkpoint_audit as checkpoint_audit
from campaigns.elva_20261127 import dropout_mask_audit as mask_audit
from campaigns.elva_20261127.matched_dropout import MatchedDropout, keyed_mask
from fibroid import paired_continuation as p
from fibroid.continuation import evaluate, export_qualitative
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.losses import DiceBCELoss
from fibroid.train import predict_volume
from fibroid.train_rsc5 import assert_finite_gradients, assert_finite_parameters

SMOKE_EXECUTION = 'dropout_smoke_v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def timed(device, operation):
    synchronize(device)
    start = time.perf_counter()
    result = operation()
    synchronize(device)
    return result, time.perf_counter() - start


def first_epoch_preflight(train, cfg, parent_streams):
    """Measure one COMPLETE archived epoch, not a synthetic throughput guess."""
    expected = parent_streams['1']
    require(len(expected) == cfg['steps_per_epoch'], 'Parent first epoch coverage')
    count = 0
    for images, targets, record in p.batches(
            train, cfg['slices'], cfg['batch_size'], 1, cfg['seed'], cfg['steps_per_epoch']):
        runner.assert_batch_geometry(images, targets, cfg)
        runner.assert_common_stream_match(expected[count], record)
        count += 1
    require(count == cfg['steps_per_epoch'], 'Measured preflight coverage')
    return count


def update(model, optimizer, bn, controller, images, targets, cfg, step):
    """Same ordering as the frozen runner, including its in-step full mask replay."""
    optimizer.zero_grad(set_to_none=True)
    model.train()
    bn.enforce(model)
    with controller.batch(epoch=1, step=step):
        logits = model(images)
    loss = DiceBCELoss()(logits, targets[:, :1])
    require(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(loss)),
            'Nonfinite smoke forward')
    loss.backward()
    assert_finite_gradients(model, 'resource_smoke')
    optimizer.step()
    assert_finite_parameters(model, 'resource_smoke')
    runner.assert_finite_optimizer(optimizer, 'resource_smoke')
    bn.assert_unchanged(model, label='resource_smoke')
    records = copy.deepcopy(controller.records)
    for row in records:
        _, reproduced = keyed_mask(tuple(row['shape']), p=cfg['dropout_p'],
            seed=cfg['matched_dropout_seed'], epoch=1, step=step, layer=row['layer'])
        require(reproduced == row, 'In-step mask reproduction failed')
    return records


def independent_replay(train, cfg, parent_streams, rows):
    count = 0
    batches = p.batches(train, cfg['slices'], cfg['batch_size'], 1,
                        cfg['seed'], cfg['steps_per_epoch'])
    for step, (images, targets, record) in enumerate(itertools.islice(batches, len(rows))):
        runner.assert_batch_geometry(images, targets, cfg)
        runner.assert_common_stream_match(parent_streams['1'][step], record)
        runner.assert_common_stream_match(rows[step], record)
        mask_audit.verify_batch_masks(rows[step]['dropout_mask_records'],
            arm=cfg['arm'], seed=cfg['matched_dropout_seed'], epoch=1, step=step,
            model_channels=cfg['model_channels'], input_shape=list(images.shape))
        count += 1
    require(count == len(rows), 'Independent smoke replay truncated')
    return count


def audit_export(out, val, expected_report, model, cfg, device):
    """Read actual files and re-infer every probability, no optimizer calls."""
    manifest = json.loads((out / 'qualitative_final.json').read_text())
    require(manifest['n_patients'] == len(val)
            and manifest['n_slices'] == sum(len(c['image']) for c in val),
            'Smoke export counts')
    identities = [(c['id'], z) for c in val for z in range(len(c['image']))]
    require([(r['patient'], r['slice']) for r in manifest['rows']] == identities,
            'Smoke export slice identities')
    maximum = 0.0
    for case, expected in zip(val, expected_report['probabilities']):
        with np.load(out / 'qualitative' / 'final' / (case['id'] + '.npz'),
                     allow_pickle=False) as saved:
            actual = saved['probability'].copy()
        require(np.isfinite(actual).all() and np.array_equal(actual, expected),
                'Export probability changed')
        inferred = predict_volume(model, case, cfg['slices'], device)
        require(np.isfinite(inferred).all() and np.array_equal(actual, inferred),
                'Smoke checkpoint re-inference differs')
        maximum = max(maximum, float(np.max(np.abs(actual - inferred))))
    images = {}
    for row in manifest['rows']:
        require(row['image'] == f"qualitative/final/{row['patient']}_{row['slice']:03d}.jpg",
                'Unexpected smoke image path')
        file = out / row['image']
        require(file.is_file() and not file.is_symlink(), 'Invalid smoke image')
        with Image.open(file) as decoded:
            decoded.verify()
        images[row['image']] = p.file_sha256(file)
    return {'probability_volumes': len(val), 'decoded_montages': len(images),
            'maximum_reinference_error': maximum, 'image_hashes': images}


def profile_arm(out, *, train, val, initial, cfg, parent_streams, updates, device):
    """Internal kernel; caller validates membership/mode before creating root."""
    out.mkdir(exist_ok=False)
    model = runner.load_standard_unet_from_w0_state(initial, cfg['model_channels']).to(device)
    require(runner.parameter_digest(model.state_dict()) == runner.parameter_digest(initial),
            'Smoke initialization changed')
    bn = FrozenBNRunningStats(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                  weight_decay=cfg['weight_decay'])
    criterion = DiceBCELoss()
    p.atomic_write_json(out / 'production_config_reference.json', cfg)
    preflight_count, preflight_seconds = timed(device,
        lambda: first_epoch_preflight(train, cfg, parent_streams))
    _, w0_seconds = timed(device, lambda: evaluate(model, val, train, cfg['slices'],
                                                  device, bn, criterion, 'val'))
    rows, durations = [], []
    with MatchedDropout(model, p=cfg['dropout_p'], seed=cfg['matched_dropout_seed']) as controller:
        iterator = iter(p.batches(train, cfg['slices'], cfg['batch_size'], 1,
                                  cfg['seed'], cfg['steps_per_epoch']))
        for step in range(updates):
            # Includes input generation, common-stream checks, transfers, finite
            # guards and full keyed in-step mask replay, not merely GPU forward.
            synchronize(device)
            start = time.perf_counter()
            images, targets, record = next(iterator)
            runner.assert_batch_geometry(images, targets, cfg)
            runner.assert_common_stream_match(parent_streams['1'][step], record)
            masks = update(model, optimizer, bn, controller, images.to(device),
                           targets.to(device), cfg, step)
            synchronize(device)
            durations.append(time.perf_counter() - start)
            row = runner.common_record(record)
            row['dropout_mask_records'] = masks
            rows.append(row)
        report, validation_seconds = timed(device, lambda: evaluate(
            model, val, train, cfg['slices'], device, bn, criterion, 'val'))
    p.atomic_write_json(out / 'smoke_streams.json', rows)
    # Explicitly bounded smoke metadata; NEVER masquerades as epoch12 or uses
    # production best.pt/last.pt names. The original config is separately saved.
    smoke_cfg = {**cfg, 'execution': SMOKE_EXECUTION, 'fixture_mode': 'resource_smoke',
                 'additional_epochs': 1, 'steps_per_epoch': updates,
                 'smoke_weights_reused': False}
    dice = float(np.mean([r['dice'] for r in report['patients']]))
    _, checkpoint_seconds = timed(device, lambda: runner._checkpoint(
        out / 'smoke.pt', model, optimizer, smoke_cfg, 1, 1, dice, updates,
        rows, bn.snapshot, runner.capture_full_rng(), trusted_parameter_keys=set(initial)))
    payload = torch.load(out / 'smoke.pt', map_location='cpu', weights_only=False)
    checkpoint = checkpoint_audit.inspect_checkpoint(payload, initial_state=initial,
        expected_config=smoke_cfg, expected_epoch=1, expected_best_epoch=1,
        expected_best_dice=dice, expected_stream_sha256=p.json_sha(rows))
    _, export_seconds = timed(device, lambda: export_qualitative(out, val, report, 'final'))
    checked, replay_seconds = timed(device,
        lambda: independent_replay(train, cfg, parent_streams, rows))
    # Actual retained checkpoint, not the existing in-memory trained model.
    verifier = runner.load_standard_unet_from_w0_state(payload['model'], cfg['model_channels']).to(device)
    verifier.eval()
    output_audit, reinference_seconds = timed(device,
        lambda: audit_export(out, val, report, verifier, cfg, device))
    result = {'arm': cfg['arm'], 'measured_updates': updates,
        'initialization_sha256': runner.parameter_digest(initial),
        'input_preflight_epoch_seconds': preflight_seconds,
        'preflight_batches': preflight_count, 'update_seconds': max(durations),
        'update_observations_seconds': durations,
        'validation_all_supplied_seconds': validation_seconds,
        'w0_all_supplied_seconds': w0_seconds,
        'export_all_supplied_slices_seconds': export_seconds,
        'audit_input_and_mask_batch_seconds': replay_seconds / checked,
        'audit_infer_and_decode_all_supplied_seconds': reinference_seconds,
        'checkpoint_write_seconds': checkpoint_seconds,
        'checkpoint_sha256': p.file_sha256(out / 'smoke.pt'),
        'checkpoint_inspection': checkpoint, 'output_audit': output_audit,
        'smoke_weights_reused': False, 'efficacy_claim': False,
        'private_logging_measured': False}
    p.atomic_write_json(out / 'PROFILE.json', result)
    return result


def profile_pair(root, *, train, val, initial, configs, parent_streams, split,
                 mode, updates=8, device='cpu'):
    """Local kernel composition, not trusted production-data or launch approval.

    real_data requires fixed production geometry/config and eight updates; an
    immutable worker must supply known mount/hash-bound data before this call.
    Synthetic tests remain visibly synthetic and cannot pass the resource planner.
    """
    root = Path(root)
    require(mode in ('synthetic', 'real_data'), 'Explicit profile mode required')
    require(type(updates) is int and updates > 0, 'Positive integer updates required')
    require(set(configs) == set(runner.ARMS), 'Both smoke arms required')
    require(not root.exists() and not root.is_symlink(), 'No smoke overwrite/resume')
    for arm in runner.ARMS:
        cfg = configs[arm]
        require(cfg['arm'] == arm and cfg['dropout_p'] == runner.ARM_P[arm], 'Smoke arm identity')
        require(updates <= cfg['steps_per_epoch'], 'Smoke exceeds parent epoch')
        runner.validate_membership(train, val, split, cfg)
        runner.assert_case_geometry(train, cfg, label='smoke_train')
        runner.assert_case_geometry(val, cfg, label='smoke_validation')
        if mode == 'real_data':
            runner.assert_fixed_production_scalars(cfg)
            require(cfg['fixture_mode'] == 'production' and updates == 8,
                    'Real smoke requires eight updates from production configs')
            require((len(train), len(val), len(split['test_not_loaded'])) == (204, 36, 60)
                    and sum(len(c['image']) for c in val) == 824, 'Real smoke workload coverage')
        else:
            require(cfg['fixture_mode'] == 'synthetic', 'Synthetic mode cannot hide production')
    left, right = configs['control'], configs['ordinary_dropout']
    require({k: v for k, v in left.items() if k not in ('arm', 'dropout_p')}
            == {k: v for k, v in right.items() if k not in ('arm', 'dropout_p')},
            'Unmatched smoke configuration')
    original_sha = runner.parameter_digest(initial)
    root.mkdir(parents=True, exist_ok=False)
    with runner.isolated_full_rng():
        try:
            arms = {arm: profile_arm(root / arm, train=train, val=val,
                initial=runner.clone_state(initial), cfg=configs[arm],
                parent_streams=parent_streams, updates=updates, device=device)
                for arm in runner.ARMS}
            require(runner.parameter_digest(initial) == original_sha, 'Original W0 mutated')
            result = {'status': 'dropout_resource_kernels_measured_not_reviewed',
                'execution': SMOKE_EXECUTION, 'mode': mode, 'arms': arms,
                'test_pixels_loaded': 0, 'network': False, 'launch_approval': False,
                'smoke_weights_reused': False, 'efficacy_claim': False,
                'missing_worker_measurements': ['mount/source/data/W0 binding and load timing',
                    'independent cache reload timing', 'private logging timing',
                    'cloud peak RAM/GPU/storage', 'immutable bounded wrapper review']}
            p.atomic_write_json(root / 'KERNEL_PROFILE.json', result)
            return result
        except BaseException as exc:
            p.atomic_write_json(root / 'FAILED.json', {
                'type': type(exc).__name__, 'error': str(exc),
                'launch_approval': False, 'smoke_weights_reused': False})
            raise

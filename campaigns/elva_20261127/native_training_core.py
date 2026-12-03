"""Unlaunched native-detail optimization/evaluation core.

Training samples paired native-footprint patches. Only the image detail view
differs; augmentation parameters, target, noise and updates remain matched.
Evaluation slides over the FULL image with no annotation-dependent crops.
The caller still needs a reviewed raw-data store, bounded wrapper and auditor.
"""
from pathlib import Path
from contextlib import contextmanager
import json
import random
import numpy as np
import torch
import torch.nn.functional as F

from campaigns.elva_20261127 import native_patches as n
from fibroid import paired_continuation as p
from fibroid.paired_augmentation import paired_augment, tensor_digest
from fibroid.train import capture_rng, restore_rng
from fibroid.train_rsc5 import remapped_summary
from fibroid.validation_report import patient_record, summarize_records

SHARED_KEYS = ('epoch', 'step', 'plan', 'plan_sha256', 'source_native_sha256',
               'raw_targets', 'theta', 'contrast', 'brightness', 'center_noise',
               'augmented_targets', 'augmentation_seed')


@contextmanager
def isolated_rng():
    python_state = random.getstate()
    try:
        with p.isolated_rng():
            yield
    finally:
        random.setstate(python_state)


def check_scope(train_ids, validation_ids, test_ids, metadata):
    p.validate_split({'train': list(train_ids), 'validation': list(validation_ids),
                      'test_not_loaded': list(test_ids)})
    if [r['id'] for r in metadata] != list(train_ids):
        raise ValueError('Native patch metadata must contain exactly ordered TRAIN IDs')
    for row in metadata:
        shape = row['shape']
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError('Invalid native shape')
        for z, points in row['positive_centers'].items():
            if not isinstance(z, int) or not 0 <= z < shape[0] or len(points) == 0:
                raise ValueError('Invalid positive slice')
            coords = np.asarray(points)
            if (coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in 'iu'
                    or np.any(coords < 0) or np.any(coords[:, 0] >= shape[1])
                    or np.any(coords[:, 1] >= shape[2])):
                raise ValueError('Positive coordinate outside native image')


def patch_batches(store, metadata, *, arm, epoch, seed, steps, batch_size, patch_size):
    """Store supports patient-ID lookup; it may lazily load bounded native data.

    Degrade BEFORE augmentation: both arms receive identical noise and spatial
    transform parameters. Never match the deliberately different image hashes.
    """
    if arm not in n.ARMS:
        raise ValueError('Unknown detail arm')
    allowed = {r['id']: r for r in metadata}
    if len(allowed) != len(metadata) or not allowed:
        raise ValueError('Duplicate/empty TRAIN metadata')
    plan = n.plan_training_patches(metadata, seed=seed, epoch=epoch, steps=steps,
                                  batch_size=batch_size, patch_size=patch_size)
    for step in range(steps):
        rows = plan[step * batch_size:(step + 1) * batch_size]
        images, targets = [], []
        for row in rows:
            if row['patient'] not in allowed:
                raise RuntimeError('Native sampler escaped TRAIN allowlist')
            case = store[row['patient']]
            if (case['id'] != row['patient']
                    or tuple(case['image'].shape) != tuple(allowed[row['patient']]['shape'])
                    or case['image'].shape != case['labels'].shape):
                raise RuntimeError('Native store identity/geometry mismatch')
            image, target = n.crop_patch(case, row)
            images.append(image)
            targets.append(target)
        original, truth = torch.stack(images), torch.stack(targets)
        key = seed * 1000000 + epoch * 10000 + step
        viewed = n.detail_view(original, arm)
        inputs, truth, evidence = paired_augment(viewed, truth, key)
        record = {**evidence, 'epoch': epoch, 'step': step, 'plan': rows,
                  'plan_sha256': p.json_sha(rows), 'source_native_sha256': tensor_digest(original),
                  'augmentation_seed': key, 'detail_arm': arm,
                  'model_input_sha256': tensor_digest(inputs)}
        yield inputs, truth, record


def assert_pair(reference, actual):
    for key in SHARED_KEYS:
        if key not in reference or key not in actual or reference[key] != actual[key]:
            raise AssertionError('Native paired stream mismatch: ' + key)


def train_epoch(model, optimizer, bn, store, metadata, cfg, epoch, *, device='cpu', reference=None):
    """Actual optimizer loop; fail pairing BEFORE the corresponding update."""
    if (cfg['train_ids'] != [r['id'] for r in metadata]
            or cfg['arm'] not in n.ARMS or min(cfg['steps_per_epoch'], cfg['batch_size']) < 1):
        raise ValueError('Native training identity/budget mismatch')
    check_scope(cfg['train_ids'], cfg['validation_ids'], cfg['test_not_loaded'], metadata)
    if reference is not None and len(reference) != cfg['steps_per_epoch']:
        raise ValueError('Incomplete paired reference stream')
    model.train()
    bn.enforce(model)
    criterion = p.DiceBCELoss()
    loss_sum, stream = 0., []
    batches = patch_batches(store, metadata, arm=cfg['arm'], epoch=epoch, seed=cfg['seed'],
                            steps=cfg['steps_per_epoch'], batch_size=cfg['batch_size'],
                            patch_size=cfg['patch_size'])
    for inputs, targets, row in batches:
        if reference is not None:
            assert_pair(reference[len(stream)], row)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs.to(device))
        loss = criterion(logits, targets.to(device))
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite native patch forward')
        loss.backward()
        p.assert_finite_gradients(model, f'native_epoch{epoch}')
        optimizer.step()
        p.assert_finite_parameters(model, f'native_epoch{epoch}')
        bn.assert_unchanged(model, label='native optimizer step')
        loss_sum += float(loss.detach())
        stream.append(row)
    if len(stream) != cfg['steps_per_epoch']:
        raise RuntimeError('Native optimizer update budget changed')
    return {'loss': loss_sum / len(stream), 'steps': len(stream), 'rows': stream,
            'stream_sha256': p.json_sha(stream)}


@torch.no_grad()
def evaluate(model, cases, ids, cutoff, bn, cfg, *, phase, device='cpu', max_probability_bytes=2*1024**3):
    """Source-image-only inference; labels enter metrics only AFTER prediction.

    Native-grid scores are NOT interchangeable with earlier resized-grid scores.
    Probability retention is bounded; stores can load one case at a time.
    """
    if phase not in ('val', 'best', 'final') or list(ids) != cfg['validation_ids']:
        raise ValueError('Only reviewed validation evaluation allowed')
    if (set(ids) & set(cfg['train_ids'] + cfg['test_not_loaded'])
            or len(ids) != len(set(ids)) or not ids):
        raise ValueError('Validation scope overlap/duplication')
    records, probabilities, losses = [], [], []
    model.eval()
    bn.enforce(model)
    byte_count = 0
    for pid in ids:
        case = cases[pid]
        if case['id'] != pid:
            raise ValueError('Validation store identity mismatch')
        image = case['image']
        byte_count += image.numel() * 4
        if byte_count > max_probability_bytes:
            raise MemoryError('Native probability-retention budget exceeded')
        prob = n.sliding_predict(model, image, cfg['arm'], device=device, size=cfg['patch_size'],
                                 stride=cfg['stride'], batch_size=cfg['batch_size'])
        # No annotation is passed to the sliding-window predictor.
        truth = (case['labels'] == 3).numpy()
        if prob.shape != truth.shape:
            raise ValueError('Native prediction/annotation grid mismatch')
        record = patient_record(pid, prob, truth, cutoff)
        record.update(foreground_fraction_gt=float(truth.mean()),
                      foreground_fraction_pred=float((prob >= .5).mean()))
        prediction = torch.from_numpy(prob).clamp(1e-7, 1-1e-7)
        target = torch.from_numpy(truth).float()
        losses.append(float(F.binary_cross_entropy(prediction, target)
                            + 1 - (2*(prediction*target).sum()+1)/(prediction.sum()+target.sum()+1)))
        records.append(record)
        probabilities.append(prob)
    bn.assert_unchanged(model, label='native full-image evaluation')
    raw = summarize_records(records, cutoff)
    for suffix in ('gt', 'pred'):
        raw[f'val_best/mean_foreground_fraction_{suffix}'] = float(np.mean(
            [r[f'foreground_fraction_{suffix}'] for r in records]))
    summary = remapped_summary(raw, phase)
    summary[f'{phase}/loss_patient_mean'] = float(np.mean(losses))
    if any(not np.isfinite(v) for v in summary.values() if isinstance(v, (int, float))):
        raise FloatingPointError('Nonfinite native evaluation summary')
    return {'summary': summary, 'patients': records, 'patient_ids': list(ids),
            'probabilities': probabilities, 'phase': phase, 'split': 'validation',
            'grid': 'native voxel index; not resized-grid Dice',
            'inference': 'full-image sliding windows; annotation-independent coordinates',
            'model_input': cfg['arm'], 'small_voxel_cutoff_from_training_only': cutoff}


def checkpoint(path, model, optimizer, bn, cfg, epoch, best_epoch, best_dice, stream):
    bn.assert_unchanged(model)
    payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'rng': {**capture_rng(), 'python': random.getstate()}, 'config': cfg,
               'epoch': epoch, 'next_epoch': epoch+1,
               'best_epoch': best_epoch, 'best_dice': best_dice,
               'data_stream': {'next_epoch': epoch+1, 'sha256': p.json_sha(stream)},
               'frozen_bn': bn.snapshot, 'initialization_sha256': cfg['initialization_sha256']}
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def restore_checkpoint(path, model, optimizer, bn, cfg):
    path = Path(path)
    ck = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    if (ck['config'] != cfg or ck['next_epoch'] != ck['epoch']+1
            or ck['data_stream']['next_epoch'] != ck['next_epoch']
            or ck['initialization_sha256'] != cfg['initialization_sha256']):
        raise RuntimeError('Native resume provenance mismatch')
    rows = [] if ck['epoch'] == 0 else json.loads((path.parent/'streams'/f"epoch_{ck['epoch']:02d}.json").read_text())
    if ck['data_stream']['sha256'] != p.json_sha(rows) or set(ck['frozen_bn']) != set(bn.snapshot):
        raise RuntimeError('Native resume stream/BN inventory changed')
    for key, value in bn.snapshot.items():
        if not torch.equal(ck['frozen_bn'][key].cpu(), value) or not torch.equal(ck['model'][key].cpu(), value):
            raise RuntimeError('Native resume BN buffers changed')
    model.load_state_dict(ck['model'])
    optimizer.load_state_dict(ck['optimizer'])
    restore_rng(ck['rng'])
    random.setstate(ck['rng']['python'])
    bn.reject_mismatch_on_resume(model)
    return ck

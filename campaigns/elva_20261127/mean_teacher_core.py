"""Local preparation only: label-isolated binary-segmentation Mean Teacher.

No training entrypoint, network calls, GPU launch, artifact publication or
production approval. Tarvainen & Valpola: https://arxiv.org/abs/1703.01780 .
Confidence masking, shared geometry and the BN policy below are explicit
project adaptations, not a claim to reproduce that paper's experiments.
"""
from contextlib import contextmanager
import copy
import math
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F

from fibroid.paired_continuation import file_sha256, validate_split


def validate_partition(split, labeled_ids, unlabeled_ids):
    """TRAIN must be partitioned exactly; reject before opening any file."""
    validate_split(split)
    labeled, unlabeled = list(labeled_ids), list(unlabeled_ids)
    if (not labeled or not unlabeled
            or any(not isinstance(x, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', x)
                   for x in labeled + unlabeled)
            or len(set(labeled + unlabeled)) != len(labeled + unlabeled)
            or set(labeled + unlabeled) != set(split['train'])):
        raise ValueError('Labeled/unlabeled must be a disjoint exact TRAIN partition')


def load_unlabeled_images(cache, split, labeled_ids, unlabeled_ids, expected_sha):
    """Decode ONLY image from approved unused-TRAIN NPZ files, never mask.

    Archive checksums read compressed bytes, including opaque mask members;
    they do not deserialize labels or provide them to sampling/training.
    No validation/test path is opened. Cache is the existing resized cache.
    """
    validate_partition(split, labeled_ids, unlabeled_ids)
    if set(expected_sha) != set(unlabeled_ids):
        raise ValueError('Unlabeled archive inventory must match exactly')
    root = Path(cache).resolve(strict=True)
    cases, proof = [], []
    for pid in unlabeled_ids:
        path = (root / (pid + '.npz')).resolve(strict=True)
        if path.parent != root:
            raise ValueError('Cache path escaped approved root')
        before = file_sha256(path)
        if before != expected_sha[pid]:
            raise ValueError('Unlabeled archive checksum changed')
        with np.load(path, allow_pickle=False) as archive:
            image = archive['image'].copy()
        if before != file_sha256(path):
            raise ValueError('Unlabeled archive changed during load')
        if (image.ndim != 3 or min(image.shape) < 1
                or image.dtype not in (np.float16, np.float32)
                or not np.isfinite(image).all()):
            raise ValueError('Invalid unlabeled image')
        cases.append({'id': pid, 'image': torch.from_numpy(image).float()})
        proof.append({'patient': pid, 'archive_sha256': before,
                      'decoded_keys': ['image'], 'shape': list(image.shape)})
    return cases, proof


def make_teacher(student):
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    for parameter in teacher.parameters():
        parameter.grad = None
    teacher.eval()
    return teacher


@torch.no_grad()
def update_teacher(student, teacher, *, completed_updates, decay=.999):
    """EMA learned parameters AFTER optimizer step; copy student BN buffers.

    Teacher uses eval mode. Unlabeled student forwards must use fixed_bn_stats
    so only labeled supervised forwards update student running statistics.
    This avoids an extra, unacknowledged unlabeled BN adaptation intervention.
    """
    if (type(completed_updates) is not int or completed_updates < 1
            or not 0 <= decay < 1):
        raise ValueError('Invalid EMA update count/decay')
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('Teacher must be eval and gradient-disabled')
    sp, tp = dict(student.named_parameters()), dict(teacher.named_parameters())
    sb, tb = dict(student.named_buffers()), dict(teacher.named_buffers())
    if set(sp) != set(tp) or set(sb) != set(tb):
        raise ValueError('Teacher/student state schema mismatch')
    pairs = list((sp[k], tp[k]) for k in sp) + list((sb[k], tb[k]) for k in sb)
    for source, target in pairs:
        if (source.shape != target.shape or source.dtype != target.dtype
                or source.device != target.device
                or not torch.isfinite(source).all() or not torch.isfinite(target).all()):
            raise ValueError('Teacher/student state invalid')
    alpha = min(decay, 1 - 1 / (completed_updates + 1))
    for key in sp:
        tp[key].mul_(alpha).add_(sp[key], alpha=1-alpha)
    for key in sb:
        tb[key].copy_(sb[key])
    return alpha


@contextmanager
def fixed_bn_stats(model):
    """Keep affine gradients enabled; restore individual BN modes on failure."""
    modules = [(m, m.training) for m in model.modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if any(not module.track_running_stats for module, _ in modules):
        raise ValueError('Unlabeled BN policy requires stored running statistics')
    for module, _ in modules:
        module.eval()
    try:
        yield
    finally:
        for module, training in modules:
            module.train(training)


def paired_unlabeled_views(images, *, seed, noise_std=.03):
    """Same mild affine geometry, independent mild photometric noise.

    CPU N1HH data; private generators do not alter global RNG. Predictions
    share the same coordinate system without an approximate inverse warp.
    """
    if (images.ndim != 4 or images.shape[1] != 1 or images.shape[-1] != images.shape[-2]
            or min(images.shape) < 1 or images.device.type != 'cpu'
            or images.dtype != torch.float32 or images.requires_grad
            or not torch.isfinite(images).all() or not np.isfinite(noise_std) or noise_std < 0
            or type(seed) is not int or not 0 <= seed < 2**63-2):
        raise ValueError('Finite CPU float32 square images and valid seed required')
    geometry = torch.Generator().manual_seed(seed)
    batch = len(images)
    angles = (torch.rand(batch, generator=geometry)*2-1)*math.radians(10)
    scale = 1 + (torch.rand(batch, generator=geometry)*2-1)*.1
    shifts = (torch.rand(batch,2,generator=geometry)*2-1)*.1
    cosine, sine = angles.cos()*scale, angles.sin()*scale
    theta = torch.stack((torch.stack((cosine,-sine,shifts[:,0]),1),
                         torch.stack((sine,cosine,shifts[:,1]),1)),1)
    grid = F.affine_grid(theta,images.shape,align_corners=False)
    common = F.grid_sample(images,grid,mode='bilinear',padding_mode='border',align_corners=False)
    outputs = []
    for offset in (1, 2):
        generator = torch.Generator().manual_seed(seed + offset)
        shape = (len(images), 1, 1, 1)
        contrast = 1 + (2*torch.rand(shape, generator=generator)-1)*.1
        brightness = (2*torch.rand(shape, generator=generator)-1)*.1
        noise = torch.randn(common.shape, generator=generator)*noise_std
        outputs.append(common*contrast + brightness + noise)
    return outputs[0], outputs[1], common


def consistency_loss(student_logits, teacher_probabilities, *, confidence=.8):
    """Soft sigmoid-MSE on confident teacher pixels; no ground-truth input.

    Return foreground and acceptance diagnostics; empty confident sets yield
    differentiable zero, not NaN. This does NOT certify pseudo-label accuracy.
    """
    if (student_logits.ndim != 4 or student_logits.shape[1] != 1
            or min(student_logits.shape) < 1
            or student_logits.shape != teacher_probabilities.shape
            or student_logits.device != teacher_probabilities.device
            or not student_logits.is_floating_point() or not teacher_probabilities.is_floating_point()
            or not .5 <= confidence <= 1
            or not torch.isfinite(student_logits).all()
            or not torch.isfinite(teacher_probabilities).all()
            or (teacher_probabilities < 0).any() or (teacher_probabilities > 1).any()):
        raise ValueError('Invalid consistency tensors/confidence')
    target = teacher_probabilities.detach()
    accepted = torch.maximum(target, 1-target) >= confidence
    error = (student_logits.sigmoid()-target).square()
    loss = (error*accepted).sum() / accepted.sum().clamp_min(1)
    foreground = target >= .5
    return loss, {'accepted_fraction': float(accepted.float().mean()),
                  'teacher_foreground_fraction': float(foreground.float().mean()),
                  'accepted_foreground_pixels': int((accepted & foreground).sum()),
                  'accepted_background_pixels': int((accepted & ~foreground).sum())}

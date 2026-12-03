"""Isolated native-detail ablation primitives; never used by the running LR job.

The low-detail arm downsamples a NATIVE patch then interpolates back. Both arms
have the same physical footprint, tensor size and target. This is not a claim
that interpolation restores resolution or a replication of nnU-Net.
Inference takes images only: no label-dependent localization or crop selection.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from fibroid.data import read_nifti
from fibroid.paired_continuation import validate_split, json_sha

ARMS = ("reduced_detail", "native_detail")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def raw_pair(root, patient, allowed_ids):
    """Explicit allowlist is checked BEFORE any patient path is opened."""
    if patient not in allowed_ids or not patient.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Patient outside reviewed training/validation allowlist')
    root = Path(root).resolve()
    case = (root / patient).resolve()
    if not case.is_relative_to(root):
        raise ValueError('Patient path escaped input root')
    images = sorted(case.glob('*_t2.nii.gz'))
    masks = sorted([*case.glob('*_seg.nii.gz'), *case.glob('*_seq.nii.gz')])
    if len(images) != 1 or len(masks) != 1:
        raise ValueError('Native image/mask pair is not unique')
    if any(not path.resolve().is_relative_to(root) for path in images+masks):
        raise ValueError('Native file resolves outside the input root')
    return images[0], masks[0]


def normalize_native(image_xyz, labels_xyz, spacing):
    """Original UMD clipping/z-score, but NO image/target spatial resizing."""
    image, labels = np.asarray(image_xyz), np.asarray(labels_xyz)
    if (image.ndim != 3 or image.shape != labels.shape or min(image.shape) < 1
            or not np.isfinite(image).all() or not np.isfinite(labels).all()
            or not set(np.unique(labels)).issubset(range(5))
            or len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0):
        raise ValueError('Invalid native geometry/intensity/labels/spacing')
    image = image.astype(np.float32)
    low, high = np.percentile(image, [.5, 99.5])
    image = np.clip(image, low, high)
    image = (image - image.mean()) / (image.std() + 1e-6)
    return {'image': torch.from_numpy(np.ascontiguousarray(image.transpose(2, 1, 0))),
            'labels': torch.from_numpy(np.ascontiguousarray(labels.transpose(2, 1, 0)).astype(np.uint8)),
            'voxel_ml': float(np.prod(spacing) / 1000), 'spacing_xyz': list(map(float, spacing))}


def read_native(root, patient, allowed_ids, expected=None):
    im, mask = raw_pair(root, patient, allowed_ids)
    before = {'image': file_hash(im), 'mask': file_hash(mask)}
    if expected is not None and before != expected:
        raise ValueError('Native source hash changed')
    image, spacing = read_nifti(im)
    labels, _ = read_nifti(mask)
    case = normalize_native(image, labels, spacing)
    if before != {'image': file_hash(im), 'mask': file_hash(mask)}:
        raise ValueError('Native source changed during read')
    case.update(id=patient, myoma=case['labels'] == 3, source_sha256=before)
    return case


def plan_training_patches(cases, *, seed, epoch, steps, batch_size, patch_size=256):
    """50% uniform / 50% positive-center patches, TRAIN cases only.

    Patient-uniform selection; positive sampling falls back to uniform if no
    annotation. The caller must bind cases to the split's TRAIN allowlist. A
    fixed limit on a pool of positive centers is unnecessary: sample a positive
    slice then one positive pixel, so large cross-sections do not dominate.
    """
    if not cases or min(steps, batch_size, patch_size) <= 0 or epoch < 1:
        raise ValueError('Invalid patch stream budget')
    rng = np.random.default_rng(seed * 100000 + epoch)
    result = []
    for _ in range(steps * batch_size):
        case = cases[int(rng.integers(len(cases)))]
        shape = tuple(case['shape'])
        positives = case['positive_centers']  # mapping z -> predeclared candidate coordinates
        positive = bool(rng.random() < .5 and positives)
        if positive:
            z = int(rng.choice(sorted(positives)))
            centers = positives[z]
            cy, cx = centers[int(rng.integers(len(centers)))]
        else:
            z, cy, cx = [int(rng.integers(n)) for n in shape]
        y = int(np.clip(cy - patch_size // 2, 0, max(shape[1] - patch_size, 0)))
        x = int(np.clip(cx - patch_size // 2, 0, max(shape[2] - patch_size, 0)))
        result.append({'patient': case['id'], 'z': z, 'y': y, 'x': x,
                       'positive_center': positive, 'size': patch_size})
    return result


def crop_patch(case, row):
    if row['patient'] != case['id'] or row['size'] < 1:
        raise ValueError('Patch identity mismatch')
    z, y, x, size = [int(row[k]) for k in ('z', 'y', 'x', 'size')]
    image, labels = case['image'], case['labels']
    if (image.ndim != 3 or image.shape != labels.shape or z < 0 or z >= len(image)
            or y < 0 or x < 0 or y >= image.shape[1] or x >= image.shape[2]):
        raise ValueError('Patch outside image')
    im, lab = image[z:z+1, y:y+size, x:x+size], labels[z:z+1, y:y+size, x:x+size]
    pad = (0, size - im.shape[-1], 0, size - im.shape[-2])
    # Replicated intensity, background target outside the native image.
    im = F.pad(im, pad, mode='replicate')
    lab = F.pad(lab, pad, value=0)
    return im.float(), (lab == 3).float()


def detail_view(images, arm):
    if arm not in ARMS or images.ndim != 4 or min(images.shape[-2:]) < 2:
        raise ValueError('Invalid detail arm/input')
    if not torch.isfinite(images).all():
        raise ValueError('Nonfinite image')
    if arm == 'native_detail':
        return images.clone()
    coarse = F.interpolate(images, size=tuple(n // 2 for n in images.shape[-2:]), mode='area')
    return F.interpolate(coarse, size=images.shape[-2:], mode='bilinear', align_corners=False)


def axis_starts(length, size, stride):
    if min(length, size, stride) < 1 or stride > size:
        raise ValueError('Invalid sliding window coverage')
    last = max(length - size, 0)
    return sorted(set([*range(0, last + 1, stride), last]))


@torch.no_grad()
def sliding_predict(model, image, arm, *, device='cpu', size=256, stride=128, batch_size=16):
    """Full-volume inference; signature deliberately cannot accept labels.

    Uniform overlap averaging. Coordinates depend ONLY on image dimensions.
    Every native voxel must have positive coverage. Inference always uses eval.
    """
    if (image.ndim != 3 or min(image.shape) < 1 or not torch.isfinite(image).all()
            or batch_size < 1 or arm not in ARMS):
        raise ValueError('Invalid image/batch/arm')
    ys, xs = axis_starts(image.shape[1], size, stride), axis_starts(image.shape[2], size, stride)
    prediction = np.empty(tuple(image.shape), np.float32)
    model.eval()
    for z in range(len(image)):
        total = torch.zeros(image.shape[1:], dtype=torch.float32)
        coverage = torch.zeros_like(total)
        coords = [(y, x) for y in ys for x in xs]
        for start in range(0, len(coords), batch_size):
            group, tiles = coords[start:start + batch_size], []
            for y, x in group:
                tile = image[z:z+1, y:y+size, x:x+size].float()
                tiles.append(F.pad(tile, (0,size-tile.shape[-1],0,size-tile.shape[-2]), mode='replicate'))
            logits = model(detail_view(torch.stack(tiles), arm).to(device))
            if logits.shape != (len(group), 1, size, size) or not torch.isfinite(logits).all():
                raise FloatingPointError('Invalid sliding-window logits')
            probs = logits.sigmoid().cpu()[:, 0]
            for (y, x), prob in zip(group, probs):
                h, w = min(size,image.shape[1]-y), min(size,image.shape[2]-x)
                total[y:y+h, x:x+w] += prob[:h,:w]
                coverage[y:y+h, x:x+w] += 1
        if not (coverage > 0).all():
            raise RuntimeError('Inference missed native voxels')
        prediction[z] = (total / coverage).numpy()
    return prediction


def nested_training_subsets(split, seed=20261130):
    """No full-data pretrained model or nonselected labels may enter training."""
    validate_split(split, (204, 36, 60))
    order = np.random.default_rng(seed).permutation(sorted(split['train'])).tolist()
    subsets = {str(percent): sorted(order[:int(np.ceil(len(order)*percent/100))])
               for percent in (10,25,50,100)}
    return {'seed':seed,'order':order,'subsets':subsets,'split_hash':json_sha(split),
            'initialization':'identical random UNet weights; no UMD-trained W0',
            'validation_fixed':list(split['validation']),'test_not_loaded':list(split['test_not_loaded'])}

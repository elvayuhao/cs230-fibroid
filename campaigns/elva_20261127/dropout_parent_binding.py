"""Read-only immutable parent/data binding for the unlaunched Dropout pilot.

The cancelled five-arm parent stays incomplete. Only its completed control is
a reference. No parent completion marker, model training, network or writes.
Caller still needs the full stream replay, W0/worker/source binding and auditor.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fibroid import paired_continuation as p


SOURCE = '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540'
BOUND_FILES = {
    'FAILED.json': 'b0a19e12b4cb4cef1ad65646da621e2deb691428d90cd740bb395d73c7699936',
    'results/CPU_STREAM_GATE.json': '19453c3721929456ea105cbdd2b7afbf0b48082a8b4714dc177b531215f44463',
    'results/cache_inventory.json': 'ef7bca79e9fcb1b2a156e6db1c8570dd7625698e6b03f724d3f990b45038ff5d',
    'results/control/COMPLETE.json': '8b4f422ba1e6115810dbf63b6a3390ac00a6d8d132967d1a5d8ff5f16ade4355',
    'results/control/config.json': '3782291e564aa8597bb43960b21066f83fa7b139d81b5050912ec70e79070d32',
    'results/split_ids.json': '5b6885e219fc12718684a5c63a0c1c675645f1651a86a36edf7ad8c8e90c8754',
    'results/control/streams/epoch_01.json': '42e36ec663e0fb0718c9aee7f0c423c240495e1ae2e6b011328cd0ca4d67c226',
    'results/control/streams/epoch_02.json': '26065f699a5315e4a687cff315944b0dd443ecda9aaad01691ec3ebf1dbe6d03',
    'results/control/streams/epoch_03.json': 'd0dc38b4a2e34704008ee89866740260bc116c957139074af07f697ddde1941e',
    'results/control/streams/epoch_04.json': '81715d54d3619eb8d1abe0a6a127cda069a005c0e18bae580de607ba13386fe7',
    'results/control/streams/epoch_05.json': 'd053f0050975d35ecd3293a4f2a9f47548ce286cdc19741b98bb7dc6e0a4a20e',
    'results/control/streams/epoch_06.json': 'f6a1d514ae665011e93d7ac8fcfa8cc15f1401f55ac6ea64ac99d98416827338',
    'results/control/streams/epoch_07.json': 'a06a5dc62568ab2d23546eb160a6834a0391e87bf304996a3c0d71f19e4ddf3b',
    'results/control/streams/epoch_08.json': '73b1834135f075e1ac4c225926689eb36909a72ce9b14350853c24545f00d649',
    'results/control/streams/epoch_09.json': '596579e62c4b1081aa19ca7e568655216944de981696b23815b529f44ddc0a54',
    'results/control/streams/epoch_10.json': '904ee3a3fa34bac2287235b86e6c2cdfcaa7f675a0e51d8950bd9a427eacbef2',
    'results/control/streams/epoch_11.json': '96193f3e636db2e4ad6e5c8a554d85e05dca5c6c3966d0d19f9bd6e7387fd843',
    'results/control/streams/epoch_12.json': '2bf3c1dc2e81376e624ba047f360cc18e91cc4cc873fd014dc17cde134f10960',
}
MAX_JSON_BYTES = 4 * 1024 ** 2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical_directory(path):
    root = Path(path)
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and root.resolve(strict=True) == root, 'Canonical directory required')
    return root


def child_file(root, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Invalid child path')
    path = root
    for part in rel.parts:
        path = path / part
        require(not path.is_symlink(), 'Evidence/cache symlink refused')
    require(path.is_file() and path.resolve(strict=True).is_relative_to(root),
            'Missing or escaped evidence/cache file')
    return path


def load_parent_binding(parent_root):
    root = canonical_directory(parent_root)
    values = {}
    for relative, expected in BOUND_FILES.items():
        path = child_file(root, relative)
        require(path.stat().st_size <= MAX_JSON_BYTES, 'Evidence exceeds JSON size limit')
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected,
                'Immutable parent hash mismatch: ' + relative)
        values[relative] = json.loads(raw)
    cfg = values['results/control/config.json']
    split = values['results/split_ids.json']
    proof = values['results/cache_inventory.json']
    require(p.validate_split(split, (204, 36, 60)) == cfg['split_hash'], 'Parent split binding')
    require(cfg['arm'] == 'control' and cfg['additional_epochs'] == 12
            and cfg['steps_per_epoch'] == 291 and cfg['batch_size'] == 16
            and cfg['source_sha256'] == SOURCE and cfg['w0_sha256'] == p.W0_EXPECTED_SHA256,
            'Wrong archived control protocol')
    require(proof['inventory_sha256'] == cfg['cache_inventory_sha256']
            == p.json_sha(proof['files']), 'Parent cache inventory binding')
    require(proof['split_hash'] == cfg['split_hash'] and proof['test_pixels_loaded'] == 0,
            'Parent cache split/exposure mismatch')
    require([(r['split'], r['patient']) for r in proof['files']] ==
            [(group, pid) for group in ('train', 'validation') for pid in split[group]],
            'Parent cache inventory coverage/order mismatch')
    streams = {}
    for epoch in range(1, 13):
        rows = values[f'results/control/streams/epoch_{epoch:02d}.json']
        require(len(rows) == 291, 'Parent actual batch count')
        for step, row in enumerate(rows):
            require(row['epoch'] == epoch and row['step'] == step
                    and row['suppression_active'] is False, 'Parent batch cursor/intervention')
            require(len(row['identities']) == len(row['indices']) == 16
                    and all(v[0] in split['train'] for v in row['identities']),
                    'Parent includes non-TRAIN input')
        streams[str(epoch)] = rows
    return {'config': cfg, 'split': split, 'cache_inventory': proof,
            'parent_streams': streams, 'parent_files': copy.deepcopy(BOUND_FILES),
            'parent_campaign_complete': False, 'parent_control_complete': True,
            'writes': False, 'pixels_loaded': 0, 'launch_approval': False}


def require_parent_runtime(binding, environment, compute):
    require(environment == binding['config']['environment'], 'Archived environment mismatch')
    require(compute == binding['config']['compute'], 'Archived compute mismatch')


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def case_tensor_inventory(cases):
    return [{'patient': c['id'], 'image_sha256': tensor_digest(c['image']),
             'labels_sha256': tensor_digest(c['labels']),
             'myoma_sha256': tensor_digest(c['myoma']), 'voxel_ml': float(c['voxel_ml'])}
            for c in cases]


def _load_verified_cache(binding, cache_root):
    """Private data component; public production entry supplies immutable binding."""
    cache = canonical_directory(cache_root)
    proof = binding['cache_inventory']
    groups = {'train': [], 'validation': []}
    expected_ids = [(g, pid) for g in groups for pid in binding['split'][g]]
    require([(r['split'], r['patient']) for r in proof['files']] == expected_ids,
            'Cache allowlist differs from split')
    for row in proof['files']:
        pid = row['patient']
        require(type(pid) is str and pid and Path(pid).name == pid
                and pid not in ('.', '..'), 'Invalid patient filename')
        path = child_file(cache, pid + '.npz')
        require(path.stat().st_size == row['bytes'] and p.file_sha256(path) == row['sha256'],
                'Cache bytes changed before decode: ' + pid)
        with np.load(path, allow_pickle=False) as values:
            image, labels = values['image'].copy(), values['mask'].copy()
            voxel = float(values['voxel_ml'])
        require(p.file_sha256(path) == row['sha256'], 'Cache changed during decode')
        require(image.ndim == 3 and list(image.shape) == row['shape']
                and image.shape == labels.shape and image.shape[1:] == (256, 256)
                and image.shape[0] > 0, 'Invalid actual cache geometry')
        require(image.dtype in (np.float16, np.float32)
                and np.isfinite(image).all() and np.isfinite(labels).all()
                and set(np.unique(labels)).issubset(range(5))
                and np.isfinite(voxel) and voxel > 0, 'Invalid actual cache values')
        groups[row['split']].append({'id': pid, 'image': torch.from_numpy(image),
            'labels': torch.from_numpy(labels), 'myoma': torch.from_numpy(labels == 3),
            'voxel_ml': voxel})
    return groups


def load_production_data(parent_root, cache_root, *, environment, compute):
    """No test cache files opened. Mount identity must be checked by future worker."""
    binding = load_parent_binding(parent_root)
    require_parent_runtime(binding, environment, compute)
    require(p.source_digest() == SOURCE, 'Frozen legacy source mismatch')
    groups = _load_verified_cache(binding, cache_root)
    return {'binding': binding, **groups,
            'actual_tensor_inventory': {k: case_tensor_inventory(v) for k, v in groups.items()},
            'writes': False, 'test_pixels_loaded': 0, 'launch_approval': False,
            'scope': 'data binding only; W0, replay, artifact audit and launch review still required'}

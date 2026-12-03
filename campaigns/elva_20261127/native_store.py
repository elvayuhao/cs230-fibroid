"""Unlaunched, bounded native-grid cache for the later detail ablation.

Input is read-only. The caller must bind allowed_output to its own output volume.
No glob over patients: only declared TRAIN/validation pairs are inspected.
Native arrays use memory-mapped NPY, avoiding repeated full-volume decompression
on every patch batch. Labels are index-paired, NOT anatomically recertified.
"""
from collections import OrderedDict
from pathlib import Path
import json
import shutil
import numpy as np
import torch

from campaigns.elva_20261127 import native_patches as n
from fibroid.experiment import atomic_write_json
from fibroid.metrics import label_lesions
from fibroid.paired_continuation import json_sha, validate_split

GEOMETRY_CAUTION = ('Image/mask voxel-index pairing follows UMD; mask affine may be '
                    'absent. No independent physical alignment certification or resampling.')


def verify_sources(raw_root, manifest):
    """Rehash exactly the original TRAIN/validation raw files after the pilot."""
    split=manifest['split'];validate_split(split)
    ids=split['train']+split['validation']
    if ([r['id'] for r in manifest['patients']]!=ids
            or manifest['split_sha256']!=json_sha(split) or manifest['test_pixels_loaded']!=0):
        raise ValueError('Native source inventory/split changed')
    for row in manifest['patients']:
        image,mask=n.raw_pair(raw_root,row['id'],ids)
        if {'image':n.file_hash(image),'mask':n.file_hash(mask)}!=row['source_sha256']:
            raise ValueError('Native raw source changed after preprocessing')
    return {'patients':len(ids),'raw_files':2*len(ids),'test_pixels_loaded':0}


def build_cache(raw_root, output, split, *, allowed_output, max_array_bytes=24*1024**3,
                minimum_free_bytes=5*1024**3):
    """Exclusive new cache; preserve partial evidence on failure, never resume."""
    validate_split(split)
    raw_root, output, allowed_output = map(lambda p: Path(p).resolve(),
                                         (raw_root, output, allowed_output))
    if (output == allowed_output or not output.is_relative_to(allowed_output)
            or output.is_relative_to(raw_root) or raw_root.is_relative_to(output)):
        raise ValueError('Native output must be a child of own output, separate from raw input')
    if max_array_bytes <= 0 or minimum_free_bytes < 0:
        raise ValueError('Invalid native storage bound')
    ids = list(split['train']) + list(split['validation'])
    output.mkdir(parents=True, exist_ok=False)
    rows, total = [], 0
    try:
        for pid in ids:
            case = n.read_native(raw_root, pid, ids)
            # NumPy percentile/clip scalar promotion differs across runtimes.
            # Bind the processed/model storage dtype explicitly, not implicitly.
            image = case['image'].numpy().astype(np.float32, copy=False)
            labels = case['labels'].numpy().astype(np.uint8, copy=False)
            required = image.nbytes + labels.nbytes + 2048
            if total + required > max_array_bytes:
                raise MemoryError('Native processed-array disk budget exceeded')
            if shutil.disk_usage(output).free - required < minimum_free_bytes:
                raise OSError('Native cache would consume protected free-disk buffer')
            case_dir = output / pid
            case_dir.mkdir()
            files = {}
            for name, array in (('image', image), ('labels', labels)):
                path = case_dir / (name + '.npy')
                temporary = path.with_suffix('.partial')
                with temporary.open('xb') as handle:
                    np.save(handle, array, allow_pickle=False)
                temporary.replace(path)
                files[name] = {'path': str(path.relative_to(output)),
                               'sha256': n.file_hash(path), 'bytes': path.stat().st_size}
            total += sum(r['bytes'] for r in files.values())
            row = {'id': pid, 'split': 'train' if pid in split['train'] else 'validation',
                   'shape_zyx': list(image.shape), 'spacing_xyz': case['spacing_xyz'],
                   'voxel_ml': case['voxel_ml'], 'source_sha256': case['source_sha256'],
                   'processed': files, 'labels_present': np.unique(labels).tolist(),
                   'geometry_caution': GEOMETRY_CAUTION}
            rows.append(row)
            atomic_write_json(output/'PARTIAL.json', {'patients': rows, 'test_pixels_loaded': 0})
        manifest = {'schema': 'native-index-v1', 'split': split, 'split_sha256': json_sha(split),
                    'patients': rows, 'array_bytes': total, 'test_pixels_loaded': 0,
                    'normalization': 'per-volume clip .5/99.5 percentiles, z-score, float32; no resizing',
                    'geometry_caution': GEOMETRY_CAUTION}
        atomic_write_json(output/'MANIFEST.json', manifest)
        atomic_write_json(output/'CACHE_COMPLETE.json',
                          {'manifest_sha256': n.file_hash(output/'MANIFEST.json'),
                           'patients': len(ids), 'test_pixels_loaded': 0})
        return manifest
    except BaseException as exc:
        atomic_write_json(output/'FAILED.json', {'type': type(exc).__name__, 'error': str(exc),
                          'completed_patients': len(rows), 'test_pixels_loaded': 0})
        raise


class NativeStore:
    """Split-scoped immutable mmap store with bounded open mappings.

    Hash each array on first access, detect subsequent stat changes, and require
    full rehash at completion. mmap_mode='c' is private copy-on-write: no possible
    in-place training operation writes the processed file. Raw files are never
    opened here. The launch wrapper must additionally check raw hashes at end.
    """
    def __init__(self, root, ids, *, role, max_open_bytes=1024**3, max_open_cases=16):
        self.root = Path(root).resolve()
        if role not in ('train', 'validation') or min(max_open_bytes, max_open_cases) < 1:
            raise ValueError('Invalid native store scope/bounds')
        if (self.root/'FAILED.json').exists():
            raise ValueError('Incomplete/failed native cache')
        completion = json.loads((self.root/'CACHE_COMPLETE.json').read_text())
        if n.file_hash(self.root/'MANIFEST.json') != completion['manifest_sha256']:
            raise ValueError('Native manifest changed')
        self.manifest = json.loads((self.root/'MANIFEST.json').read_text())
        split = self.manifest['split']; validate_split(split)
        expected = split['train'] if role == 'train' else split['validation']
        if (list(ids) != expected or self.manifest['split_sha256'] != json_sha(split)
                or self.manifest['test_pixels_loaded'] != 0):
            raise ValueError('Native store must contain exactly declared split IDs')
        records = self.manifest['patients']
        if [r['id'] for r in records] != split['train'] + split['validation']:
            raise ValueError('Native cache patient inventory changed')
        self.records = {r['id']: r for r in records if r['id'] in ids}
        if any(r['split'] != role for r in self.records.values()):
            raise ValueError('Native cache role changed')
        self.ids, self.role = list(ids), role
        self.max_open_bytes, self.max_open_cases = max_open_bytes, max_open_cases
        self.cache, self.verified, self.open_bytes = OrderedDict(), {}, 0

    def _files(self, pid, *, force_hash=False):
        if pid not in self.records:
            raise ValueError('Patient outside this split-scoped native store')
        files = {}
        for name, record in self.records[pid]['processed'].items():
            if name not in ('image', 'labels'):
                raise ValueError('Unknown processed array')
            path = (self.root/record['path']).resolve()
            if not path.is_relative_to(self.root) or path != (self.root/pid/(name+'.npy')):
                raise ValueError('Processed path escaped exact native cache identity')
            stat = path.stat(); signature = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            if stat.st_size != record['bytes']:
                raise ValueError('Native processed size changed')
            if path in self.verified and self.verified[path] != signature:
                raise ValueError('Native processed file changed after verification')
            if force_hash or path not in self.verified:
                if n.file_hash(path) != record['sha256']:
                    raise ValueError('Native processed hash changed')
                self.verified[path] = signature
            files[name] = path
        if set(files) != {'image', 'labels'}:
            raise ValueError('Missing native array')
        return files

    def __getitem__(self, pid):
        files = self._files(pid)
        if pid in self.cache:
            self.cache.move_to_end(pid)
            return self.cache[pid]
        row = self.records[pid]
        size = int(np.prod(row['shape_zyx'])) * 5
        if size > self.max_open_bytes:
            raise MemoryError('Single native case exceeds mapping budget')
        while self.cache and (self.open_bytes + size > self.max_open_bytes
                             or len(self.cache) >= self.max_open_cases):
            _, old = self.cache.popitem(last=False)
            self.open_bytes -= old['_array_bytes']
        arrays = {k: np.load(path, mmap_mode='c', allow_pickle=False) for k, path in files.items()}
        if (arrays['image'].dtype != np.float32 or arrays['labels'].dtype != np.uint8
                or any(list(a.shape) != row['shape_zyx'] for a in arrays.values())
                or not np.isfinite(arrays['image']).all()
                or not set(np.unique(arrays['labels'])).issubset(range(5))):
            raise ValueError('Invalid native processed tensors')
        case = {'id': pid, 'image': torch.from_numpy(arrays['image']),
                'labels': torch.from_numpy(arrays['labels']), 'voxel_ml': row['voxel_ml'],
                'spacing_xyz': row['spacing_xyz'], 'source_sha256': row['source_sha256'],
                '_array_bytes': size}
        self.cache[pid] = case; self.open_bytes += size
        return case

    def verify_all(self):
        for pid in self.ids:
            self._files(pid, force_hash=True)
        return {'patient_ids': self.ids, 'files': 2*len(self.ids), 'role': self.role,
                'test_pixels_loaded': 0}

    def training_metadata(self, *, max_coordinate_bytes=512*1024**2):
        if self.role != 'train':
            raise ValueError('Validation labels cannot select patches or small cutoff')
        metadata, sizes, estimated_bytes = [], [], 0
        for pid in self.ids:
            case = self[pid]; truth = case['labels'].numpy() == 3
            positive = {}
            for z in range(len(truth)):
                # Arrays preserve uniform sampling over ALL positive pixels,
                # without Python-list/int overhead or subsampling annotations.
                coords = np.argwhere(truth[z]).astype(np.int32)
                estimated_bytes += coords.nbytes + 128
                if estimated_bytes > max_coordinate_bytes:
                    raise MemoryError('Positive-coordinate metadata budget exceeded')
                if len(coords): positive[int(z)] = coords
            labeled, _ = label_lesions(truth)
            sizes.extend(np.bincount(labeled.ravel())[1:].tolist())
            metadata.append({'id': pid, 'shape': list(truth.shape), 'positive_centers': positive})
        cutoff = float(np.quantile(sizes, .25)) if sizes else None
        return metadata, cutoff

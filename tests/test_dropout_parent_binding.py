"""Immutable metadata and synthetic256 cache tests; no real image decoding."""
import copy
import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest

from campaigns.elva_20261127 import dropout_parent_binding as b

PARENT = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs/remote/paired_repair_v2'


def test_real_archived_metadata_is_bound_without_pixels_or_completion_claim():
    binding = b.load_parent_binding(PARENT)
    assert len(binding['parent_files']) == 18
    assert sum(map(len, binding['parent_streams'].values())) == 3492
    assert binding['pixels_loaded'] == 0 and not binding['writes']
    assert not binding['parent_campaign_complete']
    assert binding['parent_control_complete'] and not binding['launch_approval']
    assert [len(binding['split'][k]) for k in ('train', 'validation', 'test_not_loaded')] == [204, 36, 60]


@pytest.fixture
def copied_parent(tmp_path):
    root = tmp_path / 'parent'; root.mkdir()
    for rel in b.BOUND_FILES:
        path = root / rel; path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PARENT / rel, path)
    return root


@pytest.mark.parametrize('kind', ['modified', 'missing', 'symlink', 'root_symlink', 'oversized'])
def test_parent_path_or_bytes_tampering_rejected(copied_parent, kind, tmp_path):
    root = copied_parent
    path = root / 'results/control/config.json'
    if kind == 'modified': path.write_bytes(path.read_bytes() + b' ')
    if kind == 'missing': path.rename(path.with_suffix('.preserved'))
    if kind == 'symlink':
        path.rename(path.with_suffix('.preserved'))
        path.symlink_to(path.with_suffix('.preserved'))
    if kind == 'root_symlink':
        alias = tmp_path / 'alias'; alias.symlink_to(root, target_is_directory=True); root = alias
    if kind == 'oversized': path.write_bytes(b' ' * (b.MAX_JSON_BYTES + 1))
    with pytest.raises(ValueError): b.load_parent_binding(root)


@pytest.mark.parametrize('field', ['environment', 'compute'])
def test_runtime_must_match_archived_parent(field):
    binding = b.load_parent_binding(PARENT)
    env, compute = copy.deepcopy(binding['config']['environment']), copy.deepcopy(binding['config']['compute'])
    (env if field == 'environment' else compute)['unreviewed'] = True
    with pytest.raises(ValueError): b.require_parent_runtime(binding, env, compute)


@pytest.fixture
def synthetic_cache(tmp_path):
    cache = tmp_path / 'cache'; cache.mkdir()
    split = {'train': ['train'], 'validation': ['validation'], 'test_not_loaded': ['test']}
    files = []
    for group in ('train', 'validation'):
        image = np.zeros((1, 256, 256), dtype=np.float32)
        mask = np.zeros_like(image, dtype=np.uint8); mask[:, 10:20, 15:25] = 3
        path = cache / (group + '.npz')
        np.savez_compressed(path, image=image, mask=mask, voxel_ml=np.array(.01))
        files.append({'patient': group, 'split': group, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'bytes': path.stat().st_size, 'shape': [1, 256, 256]})
    (cache / 'test.npz').write_bytes(b'NOT A VALID NPZ; MUST NOT DECODE')
    return cache, {'split': split, 'cache_inventory': {'files': files}}


def test_actual_cache_bytes_decoded_and_tensor_inventory_detects_mutation(synthetic_cache, monkeypatch):
    cache, binding = synthetic_cache
    original = np.load; opened = []
    def guarded(path, *args, **kwargs):
        opened.append(Path(path).name)
        assert Path(path).name != 'test.npz'
        return original(path, *args, **kwargs)
    monkeypatch.setattr(np, 'load', guarded)
    groups = b._load_verified_cache(binding, cache)
    assert opened == ['train.npz', 'validation.npz']
    before = b.case_tensor_inventory(groups['train'])
    groups['train'][0]['image'][0, 0, 0] += 1
    assert b.case_tensor_inventory(groups['train']) != before


@pytest.mark.parametrize('kind', ['file_bytes', 'wrong_hash', 'symlink', 'invalid_geometry', 'bad_label', 'nan_image', 'negative_voxel'])
def test_actual_cache_corruption_rejected(synthetic_cache, kind):
    cache, binding = synthetic_cache
    row = binding['cache_inventory']['files'][0]; path = cache / 'train.npz'
    if kind == 'file_bytes': path.write_bytes(b'not npz')
    if kind == 'wrong_hash': row['sha256'] = '0' * 64
    if kind == 'symlink':
        path.rename(cache / 'train.saved'); path.symlink_to(cache / 'train.saved')
    if kind in ('invalid_geometry', 'bad_label', 'nan_image', 'negative_voxel'):
        size = 16 if kind == 'invalid_geometry' else 256
        image = np.zeros((1, size, size), dtype=np.float32); mask = np.zeros_like(image, dtype=np.uint8)
        if kind == 'bad_label': mask[0, 0, 0] = 7
        if kind == 'nan_image': image[0, 0, 0] = np.nan
        np.savez_compressed(path, image=image, mask=mask,
                            voxel_ml=np.array(-.01 if kind == 'negative_voxel' else .01))
        row.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   bytes=path.stat().st_size, shape=list(image.shape))
    with pytest.raises(ValueError): b._load_verified_cache(binding, cache)


def test_bad_runtime_fails_before_any_cache_decode(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('Cache should not be opened')
    monkeypatch.setattr(np, 'load', forbidden)
    with pytest.raises(ValueError, match='environment'):
        b.load_production_data(PARENT, PARENT, environment={}, compute={})

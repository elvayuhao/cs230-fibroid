import json
import struct
import numpy as np
import pytest
import torch
from campaigns.elva_20261127 import native_store as s
from campaigns.elva_20261127 import native_training_core as c
from campaigns.elva_20261127 import native_patches as n
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from fibroid.experiment import atomic_write_json
from fibroid.model import UNet
from fibroid.frozen_bn import FrozenBNRunningStats


def nifti(path, array, spacing=(.5, .7, 4)):
    header = bytearray(352)
    struct.pack_into('<i', header, 0, 348)
    struct.pack_into('<8h', header, 40, 3, *array.shape, 1, 1, 1, 1)
    struct.pack_into('<h', header, 70, 16 if array.dtype == np.float32 else 2)
    struct.pack_into('<8f', header, 76, 1, *spacing, 1, 1, 1, 1)
    struct.pack_into('<f', header, 108, 352)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + array.tobytes(order='F'))  # plain NIfTI despite .gz, as some UMD masks


def build(tmp_path, **kwargs):
    raw = tmp_path/'raw'
    split = {'train': ['T1', 'T2'], 'validation': ['V'], 'test_not_loaded': ['TEST']}
    rng = np.random.default_rng(2)
    for pid in ['T1', 'T2', 'V']:
        im = rng.normal(size=(23, 29, 2)).astype(np.float32)
        lab = np.zeros_like(im, dtype=np.uint8); lab[5:10, 8:13, :] = 3
        nifti(raw/pid/(pid+'_t2.nii.gz'), im)
        nifti(raw/pid/(pid+'_seg.nii.gz'), lab)
    output = tmp_path/'own'/'cache'
    manifest = s.build_cache(raw, output, split, allowed_output=tmp_path/'own',
                             minimum_free_bytes=0, **kwargs)
    return raw, output, split, manifest


def test_real_native_pair_cache_no_test_io_and_readonly_source(tmp_path):
    raw, root, split, manifest = build(tmp_path)
    assert not (raw/'TEST').exists() and manifest['test_pixels_loaded'] == 0
    assert [r['id'] for r in manifest['patients']] == ['T1', 'T2', 'V']
    train = s.NativeStore(root, split['train'], role='train', max_open_cases=1)
    case = train['T1']
    assert case['image'].shape == (2, 29, 23) and case['labels'].dtype == torch.uint8
    assert case['voxel_ml'] == pytest.approx(.0014)
    for row in manifest['patients']:
        paths = n.raw_pair(raw, row['id'], split['train']+split['validation'])
        assert dict(zip(('image', 'mask'), map(n.file_hash, paths))) == row['source_sha256']
    train['T2']; assert list(train.cache) == ['T2']
    assert train.verify_all()['files'] == 4
    assert s.verify_sources(raw,manifest)['raw_files'] == 6
    with pytest.raises(ValueError, match='outside'): train['TEST']
    with pytest.raises(ValueError, match='outside'): train['V']
    with pytest.raises(ValueError, match='exactly'): s.NativeStore(root, ['TEST'], role='train')
    with pytest.raises(ValueError, match='exactly'): s.NativeStore(root, ['T1'], role='train')


def test_raw_source_change_detected_at_end(tmp_path):
    raw,_,_,manifest=build(tmp_path)
    path=raw/'T1/T1_seg.nii.gz';data=bytearray(path.read_bytes());data[-1]^=1;path.write_bytes(data)
    with pytest.raises(ValueError,match='raw source changed'):s.verify_sources(raw,manifest)


def test_positive_metadata_train_only_and_integer_keys(tmp_path):
    _, root, split, _ = build(tmp_path)
    train = s.NativeStore(root, split['train'], role='train')
    metadata, cutoff = train.training_metadata()
    assert cutoff == 50 and len(metadata) == 2
    assert all(isinstance(z, int) for r in metadata for z in r['positive_centers'])
    c.check_scope(split['train'], split['validation'], split['test_not_loaded'], metadata)
    val = s.NativeStore(root, ['V'], role='validation')
    with pytest.raises(ValueError, match='Validation labels'): val.training_metadata()
    with pytest.raises(MemoryError): train.training_metadata(max_coordinate_bytes=1)


def test_store_real_optimizer_and_complete_inference(tmp_path):
    _, root, split, _ = build(tmp_path)
    train = s.NativeStore(root, split['train'], role='train')
    val = s.NativeStore(root, split['validation'], role='validation')
    metadata, cutoff = train.training_metadata()
    model = UNet(1, channels=(2, 4)); bn = FrozenBNRunningStats(model)
    initial = parameter_digest(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    cfg = {'train_ids': split['train'], 'validation_ids': split['validation'],
           'test_not_loaded': split['test_not_loaded'], 'arm': 'native_detail', 'seed': 0,
           'steps_per_epoch': 2, 'batch_size': 2, 'patch_size': 16, 'stride': 8,
           'initialization_sha256': initial}
    result = c.train_epoch(model, opt, bn, train, metadata, cfg, 1)
    assert result['steps'] == 2 and parameter_digest(model.state_dict()) != initial
    evaluated = c.evaluate(model, val, ['V'], cutoff, bn, cfg, phase='val')
    assert evaluated['probabilities'][0].shape == (2, 29, 23)
    assert np.isfinite(evaluated['probabilities'][0]).all()
    train.verify_all(); val.verify_all()


@pytest.mark.parametrize('fault', ['manifest', 'bytes', 'hash', 'path', 'role', 'shape'])
def test_native_corruption_fails(tmp_path, fault):
    _, root, split, manifest = build(tmp_path)
    if fault == 'manifest':
        (root/'MANIFEST.json').write_text('{}')
    elif fault == 'bytes':
        (root/'T1'/'image.npy').write_bytes(b'bad')
    elif fault == 'hash':
        path = root/'T1'/'image.npy'; data = bytearray(path.read_bytes()); data[-1] ^= 1; path.write_bytes(data)
    else:
        if fault == 'path': manifest['patients'][0]['processed']['image']['path'] = '../outside.npy'
        if fault == 'role': manifest['patients'][0]['split'] = 'validation'
        if fault == 'shape': manifest['patients'][0]['shape_zyx'] = [1, 1, 1]
        atomic_write_json(root/'MANIFEST.json', manifest)
        atomic_write_json(root/'CACHE_COMPLETE.json', {'manifest_sha256': n.file_hash(root/'MANIFEST.json')})
    with pytest.raises(ValueError):
        store = s.NativeStore(root, split['train'], role='train'); store['T1']


def test_changed_file_after_first_verification_and_private_mmap(tmp_path):
    _, root, split, _ = build(tmp_path)
    train = s.NativeStore(root, split['train'], role='train')
    row = train['T1']
    before = n.file_hash(root/'T1'/'image.npy')
    row['image'][0, 0, 0] = 99
    assert n.file_hash(root/'T1'/'image.npy') == before  # mmap copy-on-write
    path = root/'T1'/'labels.npy'; data = bytearray(path.read_bytes()); data[-1] ^= 1; path.write_bytes(data)
    with pytest.raises(ValueError, match='changed'): train['T1']


def test_output_storage_and_mapping_guards(tmp_path):
    raw, root, split, _ = build(tmp_path)
    with pytest.raises(FileExistsError):
        s.build_cache(raw, root, split, allowed_output=tmp_path/'own')
    with pytest.raises(ValueError, match='separate'):
        s.build_cache(raw, raw/'bad', split, allowed_output=raw)
    with pytest.raises(ValueError, match='separate'):
        s.build_cache(raw, tmp_path/'outside', split, allowed_output=tmp_path/'own')
    with pytest.raises(MemoryError):
        s.build_cache(raw, tmp_path/'own'/'tiny', split, allowed_output=tmp_path/'own',
                      max_array_bytes=1, minimum_free_bytes=0)
    assert (tmp_path/'own/tiny/FAILED.json').exists()
    assert not (tmp_path/'own/tiny/CACHE_COMPLETE.json').exists()
    with pytest.raises(ValueError, match='failed'):
        s.NativeStore(tmp_path/'own/tiny', split['train'], role='train')
    with pytest.raises(MemoryError):
        s.NativeStore(root, split['train'], role='train', max_open_bytes=1)['T1']
    with pytest.raises(OSError):
        s.build_cache(raw, tmp_path/'own'/'full', split, allowed_output=tmp_path/'own',
                      minimum_free_bytes=10**18)


def test_serialized_string_metadata_not_silently_used(tmp_path):
    _, root, split, _ = build(tmp_path)
    metadata, _ = s.NativeStore(root, split['train'], role='train').training_metadata()
    changed = json.loads(json.dumps(metadata, default=lambda array: array.tolist()))
    with pytest.raises(ValueError, match='positive slice'):
        c.check_scope(split['train'], split['validation'], split['test_not_loaded'], changed)

import copy
import json
import numpy as np
import pytest
import torch
from campaigns.elva_20261127 import native_training_core as c
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet
from fibroid.experiment import atomic_write_json


def fixture():
    torch.manual_seed(67)
    def case(pid):
        image = torch.randn(2, 23, 29)
        labels = torch.zeros(2, 23, 29, dtype=torch.uint8)
        labels[:, 8:13, 10:16] = 3
        return {'id': pid, 'image': image, 'labels': labels, 'myoma': labels == 3, 'voxel_ml': .001}
    train = {'TRAIN': case('TRAIN')}
    val = {'VAL': case('VAL')}
    metadata = [{'id': 'TRAIN', 'shape': [2, 23, 29],
                 'positive_centers': {0: [(10, 12)], 1: [(10, 12)]}}]
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    cfg = {'train_ids': ['TRAIN'], 'validation_ids': ['VAL'], 'test_not_loaded': ['TEST'],
           'arm': 'reduced_detail', 'seed': 0, 'steps_per_epoch': 2, 'batch_size': 2,
           'patch_size': 16, 'stride': 8, 'initialization_sha256': parameter_digest(initial)}
    return train, val, metadata, initial, cfg


def model(initial):
    m = UNet(1, channels=(2, 4))
    m.load_state_dict(initial)
    bn = FrozenBNRunningStats(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    return m, bn, opt


def test_matched_footprint_target_noise_and_intentionally_different_detail():
    train, _, metadata, _, cfg = fixture()
    kwargs = {'epoch': 1, 'seed': 0, 'steps': 2, 'batch_size': 2, 'patch_size': 16}
    a = list(c.patch_batches(train, metadata, arm='reduced_detail', **kwargs))
    b = list(c.patch_batches(train, metadata, arm='native_detail', **kwargs))
    for (x, y, left), (xx, yy, right) in zip(a, b):
        c.assert_pair(left, right)
        assert torch.equal(y, yy) and not torch.equal(x, xx)
        assert left['model_input_sha256'] != right['model_input_sha256']
    assert all(r['plan'][0]['patient'] == 'TRAIN' for _, _, r in a)


def test_actual_two_arm_optimizer_and_frozen_bn():
    train, _, metadata, initial, cfg = fixture()
    left, leftbn, leftopt = model(initial)
    a = c.train_epoch(left, leftopt, leftbn, train, metadata, cfg, 1)
    right, rightbn, rightopt = model(initial)
    b = c.train_epoch(right, rightopt, rightbn, train, metadata,
                      {**cfg, 'arm': 'native_detail'}, 1, reference=a['rows'])
    assert a['steps'] == b['steps'] == 2 and np.isfinite([a['loss'], b['loss']]).all()
    assert parameter_digest(left.state_dict()) != parameter_digest(initial)
    assert parameter_digest(right.state_dict()) != parameter_digest(initial)
    leftbn.assert_unchanged(left)
    rightbn.assert_unchanged(right)
    assert all(int(state['step']) == 2 for state in leftopt.state.values())
    assert all(int(state['step']) == 2 for state in rightopt.state.values())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in left.named_parameters() if '.1.weight' in n)


def test_wrong_pair_rejected_before_optimizer_update():
    train, _, metadata, initial, cfg = fixture()
    left, bn, opt = model(initial)
    ref = [r for _, _, r in c.patch_batches(train, metadata, arm='reduced_detail',
              epoch=1, seed=0, steps=2, batch_size=2, patch_size=16)]
    ref[0]['source_native_sha256'] = 'wrong'
    with pytest.raises(AssertionError):
        c.train_epoch(left, opt, bn, train, metadata, cfg, 1, reference=ref)
    assert parameter_digest(left.state_dict()) == parameter_digest(initial)
    assert not opt.state


@pytest.mark.parametrize('fault', ['overlap', 'metadata', 'geometry', 'outside', 'missing_reference'])
def test_scope_and_stream_gates(fault):
    train, val, metadata, initial, cfg = fixture()
    m, bn, opt = model(initial)
    reference = None
    if fault == 'overlap': cfg['validation_ids'] = ['TRAIN']
    elif fault == 'metadata': metadata[0]['id'] = 'TEST'
    elif fault == 'geometry': metadata[0]['shape'] = [2, 24, 29]
    elif fault == 'outside': metadata[0]['positive_centers'][0] = [(99, 99)]
    elif fault == 'missing_reference': reference = []
    with pytest.raises((ValueError, RuntimeError)):
        c.train_epoch(m, opt, bn, train, metadata, cfg, 1, reference=reference)
    assert not opt.state


def test_full_native_inference_independent_of_annotation():
    _, val, _, initial, cfg = fixture()
    m, bn, _ = model(initial)
    a = c.evaluate(m, val, ['VAL'], 20, bn, cfg, phase='val')
    changed = {'VAL': {**val['VAL'], 'labels': torch.zeros_like(val['VAL']['labels'])}}
    b = c.evaluate(m, changed, ['VAL'], 20, bn, cfg, phase='val')
    np.testing.assert_array_equal(a['probabilities'][0], b['probabilities'][0])
    assert a['probabilities'][0].shape == (2, 23, 29)
    assert a['patients'][0]['foreground_fraction_gt'] != b['patients'][0]['foreground_fraction_gt']
    assert a['grid'].startswith('native') and a['summary']['val/small_voxel_cutoff_from_training_q25'] == 20
    bn.assert_unchanged(m)
    with pytest.raises(ValueError): c.evaluate(m, val, ['TEST'], 20, bn, cfg, phase='val')
    with pytest.raises(MemoryError): c.evaluate(m, val, ['VAL'], 20, bn, cfg, phase='val', max_probability_bytes=1)


def test_checkpoint_resume_exact_model_optimizer_and_stream(tmp_path):
    train, _, metadata, initial, cfg = fixture()
    m, bn, opt = model(initial)
    rows = c.train_epoch(m, opt, bn, train, metadata, cfg, 1)['rows']
    atomic_write_json(tmp_path/'streams/epoch_01.json', rows)
    c.checkpoint(tmp_path/'last.pt', m, opt, bn, cfg, 1, 0, .2, rows)
    mm, bb, oo = model(initial)
    ck = c.restore_checkpoint(tmp_path/'last.pt', mm, oo, bb, cfg)
    assert ck['next_epoch'] == 2
    assert parameter_digest(mm.state_dict()) == parameter_digest(m.state_dict())
    for key, state in opt.state_dict()['state'].items():
        for name, value in state.items():
            assert torch.equal(value, oo.state_dict()['state'][key][name])
    rows[0]['source_native_sha256'] = 'tampered'
    atomic_write_json(tmp_path/'streams/epoch_01.json', rows)
    with pytest.raises(RuntimeError, match='stream'):
        c.restore_checkpoint(tmp_path/'last.pt', mm, oo, bb, cfg)


def test_zero_epoch_is_restorable_and_rng_locality(tmp_path):
    train, _, metadata, initial, cfg = fixture()
    m, bn, opt = model(initial)
    c.checkpoint(tmp_path/'best.pt', m, opt, bn, cfg, 0, 0, .2, [])
    mm, bb, oo = model(initial)
    c.restore_checkpoint(tmp_path/'best.pt', mm, oo, bb, cfg)
    assert parameter_digest(mm.state_dict()) == parameter_digest(initial)
    rng = torch.get_rng_state().clone()
    list(c.patch_batches(train, metadata, arm='native_detail', epoch=1, seed=0,
                         steps=2, batch_size=2, patch_size=16))
    assert torch.equal(rng, torch.get_rng_state())

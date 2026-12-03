"""Synthetic path/runtime guards only. No real data, Modal, W&B or GPU."""
import copy
import hashlib
from pathlib import Path

import pytest
import torch

from campaigns.elva_20261127 import dropout_production_data as d


@pytest.fixture
def mounts(tmp_path, monkeypatch):
    inp, own = tmp_path / 'input_volume', tmp_path / 'own_volume'
    inp.mkdir(); own.mkdir(); (inp / 'cache256').mkdir()
    for attr, path in [('CANONICAL_DATA', inp), ('CANONICAL_RUNS', own)]:
        monkeypatch.setattr(d, attr, path)
    for attr, target, name in [('LOGICAL_DATA', inp, 'data'), ('LOGICAL_RUNS', own, 'runs')]:
        link = tmp_path / name
        link.symlink_to(target, target_is_directory=True)
        monkeypatch.setattr(d, attr, link)
    for name in d.parent.BOUND_FILES:
        path = own / d.PARENT_RELATIVE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic path fixture, not decoded')
    w0 = own / d.W0_RELATIVE
    w0.parent.mkdir(parents=True)
    torch.save({'model': {'synthetic.weight': torch.ones(1)}}, w0)
    monkeypatch.setattr(d, 'W0_SHA256', hashlib.sha256(w0.read_bytes()).hexdigest())
    return inp, own


def test_fixed_real_volume_identities_and_no_launch():
    assert d.INPUT_VOLUME_ID == 'vo-1IlimGZlMdtEohNPW4b0Af'
    assert d.OUTPUT_VOLUME_ID == 'vo-8YwJhQf3TIVnwSXuB37IAH'
    assert d.LOGICAL_DATA == Path('/data') and d.LOGICAL_RUNS == Path('/runs')
    assert not hasattr(d, 'launch')


def test_realistic_logical_mount_alias_is_accepted(mounts):
    inp, own = mounts
    roots = d.verified_roots()
    assert roots['cache'] == inp / 'cache256'
    assert roots['parent'] == own / d.PARENT_RELATIVE
    assert roots['w0'] == own / d.W0_RELATIVE


@pytest.mark.parametrize('part', ['cache', 'parent', 'streams', 'w0'])
def test_descendant_alias_refused(mounts, part):
    inp, own = mounts
    path = {'cache': inp/'cache256', 'parent': own/d.PARENT_RELATIVE,
            'streams': own/d.PARENT_RELATIVE/'results/control/streams',
            'w0': own/d.W0_RELATIVE}[part]
    saved = path.with_name(path.name + '_actual')
    path.rename(saved)  # Only this test's synthetic fixture.
    path.symlink_to(saved, target_is_directory=saved.is_dir())
    with pytest.raises((RuntimeError, ValueError)): d.verified_roots()


@pytest.mark.parametrize('part', ['input', 'output'])
def test_wrong_volume_before_pixel_decode(mounts, tmp_path, monkeypatch, part):
    link = d.LOGICAL_DATA if part == 'input' else d.LOGICAL_RUNS
    link.unlink()  # Only this test's temporary alias.
    other = tmp_path / 'wrong_volume'; other.mkdir()
    link.symlink_to(other, target_is_directory=True)
    monkeypatch.setattr(d.parent, 'load_production_data', lambda *a, **k: pytest.fail('decoded pixels'))
    with pytest.raises(RuntimeError): d.prepare_production_data(environment={}, compute={})


def patch_loader(monkeypatch, *, drift=False):
    order = []
    binding = {'config': {'environment': {'machine': 'pinned'}, 'compute': {'gpu': 'pinned'}}}
    def load_parent(_):
        order.append('parent'); return copy.deepcopy(binding)
    def load(*args, **kwargs):
        order.append('pixels')
        bound = copy.deepcopy(binding)
        if drift: bound['changed'] = True
        return dict(binding=bound, train=[], validation=[], actual_tensor_inventory={},
                    test_pixels_loaded=0, writes=False)
    monkeypatch.setattr(d.parent, 'load_parent_binding', load_parent)
    monkeypatch.setattr(d.parent, 'load_production_data', load)
    return binding['config'], order


def test_runtime_precedes_decode_then_known_loader_only(mounts, monkeypatch):
    cfg, order = patch_loader(monkeypatch)
    with pytest.raises(ValueError): d.prepare_production_data(environment={}, compute={})
    assert order == ['parent']
    order.clear()
    result = d.prepare_production_data(**cfg)
    assert order == ['parent', 'pixels'] and result['launch_approval'] is False
    assert result['writes'] is False and result['network'] is False
    assert torch.equal(result['initial_state']['synthetic.weight'], torch.ones(1))


def test_wrong_w0_before_pixel_decode(mounts, monkeypatch):
    cfg, order = patch_loader(monkeypatch)
    monkeypatch.setattr(d, 'W0_SHA256', '0' * 64)
    with pytest.raises(ValueError, match='W0'): d.prepare_production_data(**cfg)
    assert order == ['parent']


def test_changed_parent_after_decode_not_accepted(mounts, monkeypatch):
    cfg, _ = patch_loader(monkeypatch, drift=True)
    with pytest.raises(ValueError, match='changed'): d.prepare_production_data(**cfg)


def test_frozen_source_drift_rejected_before_pixels(mounts, monkeypatch):
    cfg, order = patch_loader(monkeypatch)
    monkeypatch.setattr(d.p, 'source_digest', lambda: 'wrong')
    with pytest.raises(ValueError, match='source'): d.prepare_production_data(**cfg)
    assert order == ['parent']

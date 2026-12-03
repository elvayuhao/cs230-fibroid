"""Synthetic CPU tests for ordinary Dropout runner. No patients, W&B or Modal."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import dropout_runner_v2 as d
from campaigns.elva_20261127.matched_dropout import MatchedDropout
from fibroid import paired_continuation as p
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet
from fibroid.paired_augmentation import VERSION


class BusySink(d.NullSink):
    def log(self, row):
        torch.rand(8)
        np.random.random(8)
        random.random()


def _case(pid, seed, depth=2, size=16):
    g = torch.Generator().manual_seed(seed)
    image = torch.randn(depth, size, size, generator=g)
    labels = torch.zeros(depth, size, size, dtype=torch.uint8)
    labels[:, 5:10, 6:11] = 3
    return {
        'id': pid,
        'image': image,
        'labels': labels,
        'myoma': labels == 3,
        'voxel_ml': 0.01,
    }


def _archived_style_parent(*, additional_epochs=2, channels=(2, 4), seed=0,
                           batch_size=2, steps=2, lr=1e-3):
    """Faithful ``p.make_config``-shaped control parent (no embedded membership)."""
    return {
        'pilot': p.PILOT,
        'augmentation': VERSION,
        'arm': 'control',
        'fold': 0,
        'seed': seed,
        'slices': 1,
        'model_channels': list(channels),
        'additional_epochs': additional_epochs,
        'batch_size': batch_size,
        'steps_per_epoch': steps,
        'lr': lr,
        'weight_decay': 1e-4,
        'auxiliary_weight': 0.0,
        'threshold': 0.5,
        'frozen_bn_running_stats': True,
        'bn_affine_trainable': True,
        'sampling': 'slice_uniform_replacement',
        'test_pixels_loaded': 0,
        'split_hash': None,  # filled from actual split evidence below
        'cache_inventory_sha256': 'synthetic_cache_inventory',
        'w0_sha256': 'synthetic_w0_label_not_a_binding',
        'source_commit': '0' * 40,
        'source_sha256': 'synthetic_source_label_not_a_binding',
        'environment': {'synthetic': True, 'torch': torch.__version__},
        'compute': {'device': 'cpu', 'synthetic_fixture': True},
        'selection_limit': (
            'One fold/seed repeatedly selected validation; no clinical/'
            'generalization claim'),
    }


def _fixture(work):
    torch.set_num_threads(2)
    root = Path(work)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(91)
    train = [_case('train', 1)]
    val = [_case('val', 2)]
    split = {
        'train': ['train'],
        'validation': ['val'],
        'test_not_loaded': ['test'],
    }
    sentinel = root / 'test_sentinel_invalid.bin'
    sentinel.write_bytes(b'TEST PIXELS MUST NEVER BE OPENED')
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    parent = _archived_style_parent()
    parent['split_hash'] = p.validate_split(split)
    overrides = {
        'initialization_sha256': d.parameter_digest(initial),
        'split_hash': parent['split_hash'],
        'cache_inventory_sha256': 'synthetic_cache_inventory',
        'w0_sha256': 'synthetic_w0_label_not_a_binding',
        'source_sha256': 'synthetic_source_label_not_a_binding',
        'environment': parent['environment'],
        'compute': parent['compute'],
        'additional_epochs': 2,
        'steps_per_epoch': 2,
        'batch_size': 2,
        'model_channels': [2, 4],
        'lr': 1e-3,
        'seed': 0,
        'matched_dropout_seed': 0,
    }
    control_cfg = d.build_dropout_config(
        parent, arm='control', fixture_mode='synthetic',
        synthetic_overrides=overrides)
    streams = d.build_parent_streams_from_cases(train, control_cfg)
    return {
        'root': root,
        'train': train,
        'val': val,
        'split': split,
        'initial': initial,
        'parent': parent,
        'overrides': overrides,
        'streams': streams,
        'sentinel': sentinel,
        'control_cfg': control_cfg,
    }


@pytest.fixture
def fx(tmp_path):
    # tmp_path itself must sit under a fresh campaign --basetemp (see handoff).
    return _fixture(tmp_path)


def test_archived_parent_schema_uses_additional_epochs_and_split(fx):
    parent = fx['parent']
    assert 'additional_epochs' in parent and 'epochs' not in parent
    assert 'train_ids' not in parent and 'validation_ids' not in parent
    cfg = d.build_dropout_config(
        parent, arm='ordinary_dropout', fixture_mode='synthetic',
        synthetic_overrides=fx['overrides'])
    assert cfg['additional_epochs'] == 2
    assert 'epochs' not in cfg
    assert d.epoch_budget(cfg) == 2
    assert cfg['split_hash'] == p.validate_split(fx['split'])
    with pytest.raises(RuntimeError, match='Do not invent epochs'):
        bad = copy.deepcopy(cfg)
        bad['epochs'] = 2
        d.epoch_budget(bad)


def test_happy_path_pair_streams_masks_exports_and_rng(fx):
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    torch.rand(3)
    np.random.random()
    random.random()
    before = d.capture_full_rng()

    study = fx['root'] / 'study_happy'
    result = d.run_dropout_pair(
        study,
        train_cases=fx['train'],
        val_cases=fx['val'],
        parent_control_config=fx['parent'],
        parent_streams=fx['streams'],
        split=fx['split'],
        fixture_mode='synthetic',
        synthetic_overrides=fx['overrides'],
        w0_state=fx['initial'],
        sink_factory=BusySink,
        test_sentinel_paths=(fx['sentinel'],),
    )
    after = d.capture_full_rng()
    assert torch.equal(after['torch'], before['torch'])
    assert before['numpy'][0] == after['numpy'][0]
    assert np.array_equal(before['numpy'][1], after['numpy'][1])
    assert before['numpy'][2:] == after['numpy'][2:]
    assert after['python'] == before['python']

    assert result['status'] == 'ordinary_dropout_pair_completed_local_preparation'
    assert result['acceptance_marker'] is False
    assert result['launch_approval'] is False
    assert result['network']['pipeline_module_opens_sockets'] is False
    assert result['network']['injected_sink_may_network'] is True
    assert result['arms']['control']['completed_updates'] == 4
    assert result['arms']['ordinary_dropout']['completed_updates'] == 4
    assert result['arms']['control']['dropout_p'] == 0.0
    assert result['arms']['ordinary_dropout']['dropout_p'] == 0.1

    control = Path(result['arms']['control']['out'])
    drop = Path(result['arms']['ordinary_dropout']['out'])
    for root in (control, drop):
        assert (root / 'COMPLETE.json').is_file()
        assert (root / 'TRAINING_COMPLETE.json').is_file()
        assert (root / 'best.pt').is_file()
        assert (root / 'last.pt').is_file()
        assert (root / 'split_ids.json').is_file()
        assert (root / 'qualitative_best.json').is_file()
        assert (root / 'qualitative_final.json').is_file()
        assert list((root / 'qualitative' / 'best').glob('*.jpg'))
        assert list((root / 'qualitative' / 'final').glob('*.npz'))
        timings = json.loads((root / 'COMPLETE.json').read_text())['timings']
        assert 'forward_with_masks_seconds' in timings
        assert 'mask_replay_seconds' in timings
        assert 'mask_bookkeeping_seconds' not in timings
        assert 'pure mask overhead' in timings['timing_note']
        assert timings['resource_measurement'] == (
            'synthetic_fixture_timings_not_production')

    # Common streams equal parent; dropout mask metadata differs by arm.
    for epoch in (1, 2):
        c_rows = json.loads((control / 'streams' / f'epoch_{epoch:02d}.json').read_text())
        d_rows = json.loads((drop / 'streams' / f'epoch_{epoch:02d}.json').read_text())
        parent = fx['streams'][str(epoch)]
        assert len(c_rows) == len(d_rows) == len(parent) == 2
        for c, r, par in zip(c_rows, d_rows, parent):
            for key in d.COMMON_RECORD_KEYS:
                assert c[key] == r[key] == par[key]
            assert c['dropout_p'] == 0.0 and r['dropout_p'] == 0.1
            assert all(row['dropped'] == 0 for row in c['dropout_mask_records'])
            assert any(row['dropped'] > 0 for row in r['dropout_mask_records'])
            assert c['dropout_mask_records'] != r['dropout_mask_records']

    control_last = torch.load(control / 'last.pt', map_location='cpu', weights_only=False)
    drop_last = torch.load(drop / 'last.pt', map_location='cpu', weights_only=False)
    assert control_last['completed_updates'] == 4
    assert all(int(v['step']) == 4 for v in control_last['optimizer']['state'].values())
    assert all(int(v['step']) == 4 for v in drop_last['optimizer']['state'].values())
    raw = fx['initial']
    for key, value in control_last['frozen_bn'].items():
        assert torch.equal(value, raw[key])
        assert torch.equal(value, control_last['model'][key])
    # Trainable BN affine moved; running buffers did not.
    assert any(
        not torch.equal(control_last['model'][k], raw[k])
        for k in raw if k.endswith('weight') and raw[k].ndim == 1)
    assert d.parameter_digest(control_last['model']) != d.parameter_digest(
        drop_last['model'])
    # Best includes epoch0 eligibility field present.
    assert 'best_epoch' in control_last
    assert json.loads((control / 'COMPLETE.json').read_text())['secondary_endpoint'] == (
        'best_including_epoch0')


def test_control_p0_eval_matches_plain_unet_w0(fx):
    """p=0 forward under one MatchedDropout context equals plain standard UNet."""
    x = torch.randn(2, 1, 16, 16)
    model = UNet(1, channels=(2, 4), variant='standard')
    model.load_state_dict(fx['initial'])
    bn = FrozenBNRunningStats(model)
    model.eval()
    plain_eval = model(x).detach()
    model.train()
    bn.enforce(model)
    plain_train = model(x).detach()
    with MatchedDropout(model, p=0.0, seed=0) as ctrl:
        model.eval()
        assert torch.equal(model(x), plain_eval)
        assert ctrl.records == []
        model.train()
        bn.enforce(model)
        with ctrl.batch(epoch=1, step=0):
            assert torch.equal(model(x), plain_train)
        assert all(row['dropped'] == 0 for row in ctrl.records)


def test_reject_existing_roots_including_empty_and_dangling(fx):
    train, val = fx['train'], fx['val']
    nonempty = fx['root'] / 'nonempty'
    nonempty.mkdir()
    (nonempty / 'stale.json').write_text('{}')
    with pytest.raises(RuntimeError, match='already exists'):
        d.run_dropout_pair(
            nonempty, train_cases=train, val_cases=val,
            parent_control_config=fx['parent'], parent_streams=fx['streams'],
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert list(nonempty.iterdir()) == [nonempty / 'stale.json']

    empty = fx['root'] / 'empty'
    empty.mkdir()
    with pytest.raises(RuntimeError, match='already exists'):
        d.run_dropout_pair(
            empty, train_cases=train, val_cases=val,
            parent_control_config=fx['parent'], parent_streams=fx['streams'],
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert empty.is_dir() and list(empty.iterdir()) == []

    dangling = fx['root'] / 'dangling'
    dangling.symlink_to(fx['root'] / 'missing_target')
    with pytest.raises(RuntimeError, match='already exists'):
        d.run_dropout_pair(
            dangling, train_cases=train, val_cases=val,
            parent_control_config=fx['parent'], parent_streams=fx['streams'],
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert dangling.is_symlink()


def test_bad_parent_leaves_no_study_root(fx):
    study = fx['root'] / 'study_bad_parent'
    bad = copy.deepcopy(fx['streams'])
    bad['1'][0]['gate_hash'] = '0' * 64
    with pytest.raises(RuntimeError):
        d.run_dropout_pair(
            study, train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['parent'], parent_streams=bad,
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert not study.exists()

    bad_init = copy.deepcopy(fx['initial'])
    bad_init['head.weight'] = bad_init['head.weight'] + 1
    with pytest.raises(RuntimeError, match='digest'):
        d.run_dropout_pair(
            fx['root'] / 'study_bad_init',
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['parent'], parent_streams=fx['streams'],
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=bad_init)
    assert not (fx['root'] / 'study_bad_init').exists()


def test_membership_and_stream_coverage_fail_closed(fx):
    dirty = copy.deepcopy(fx['train'])
    dirty[0] = {**fx['train'][0], 'id': 'not_in_split'}
    study = fx['root'] / 'study_membership'
    with pytest.raises(RuntimeError, match='membership'):
        d.run_dropout_pair(
            study, train_cases=dirty, val_cases=fx['val'],
            parent_control_config=fx['parent'], parent_streams=fx['streams'],
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert not study.exists()

    short = copy.deepcopy(fx['streams'])
    short['1'] = short['1'][:1]
    with pytest.raises(RuntimeError):
        d.run_dropout_pair(
            fx['root'] / 'study_short',
            train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['parent'], parent_streams=short,
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'])
    assert not (fx['root'] / 'study_short').exists()


def test_direct_arm_entry_revalidates_production_mutations(tmp_path):
    """Mutations after config construction still fail at train_dropout_arm."""
    from fibroid.train_rsc5 import W0_EXPECTED_SHA256
    from fibroid.paired_augmentation import numerical_environment

    tiny_split = {'train': ['train'], 'validation': ['val'], 'test_not_loaded': ['test']}
    work = tmp_path
    train = [_case('train', 1)]
    val = [_case('val', 2)]
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    parent_tiny = _archived_style_parent()
    parent_tiny['split_hash'] = p.validate_split(tiny_split)
    overrides = {
        'initialization_sha256': d.parameter_digest(initial),
        'split_hash': parent_tiny['split_hash'],
        'additional_epochs': 2,
        'steps_per_epoch': 2,
        'batch_size': 2,
        'model_channels': [2, 4],
        'matched_dropout_seed': 0,
    }
    cfg = d.build_dropout_config(
        parent_tiny, arm='control', fixture_mode='synthetic',
        synthetic_overrides=overrides)
    streams = d.build_parent_streams_from_cases(train, cfg)
    # Mutate after construction: pretend production without bindings.
    mutated = copy.deepcopy(cfg)
    mutated['fixture_mode'] = 'production'
    mutated['additional_epochs'] = 12
    mutated['steps_per_epoch'] = 291
    with pytest.raises(RuntimeError):
        d.train_dropout_arm(
            train, val, work / 'arm_bypass', mutated, streams, tiny_split,
            w0_state=initial)
    assert not (work / 'arm_bypass').exists()

    prod_split = {
        'train': [f't{i}' for i in range(204)],
        'validation': [f'v{i}' for i in range(36)],
        'test_not_loaded': [f'x{i}' for i in range(60)],
    }
    prod_cfg = {
        'fixture_mode': 'production',
        'execution': d.EXECUTION,
        'arm': 'control',
        'dropout_p': 0.0,
        'model_channels': [32, 64, 128, 256],
        'additional_epochs': 12,
        'steps_per_epoch': 291,
        'batch_size': 16,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'threshold': 0.5,
        'fold': 0,
        'seed': 0,
        'matched_dropout_seed': 0,
        'slices': 1,
        'auxiliary_weight': 0.0,
        'frozen_bn_running_stats': True,
        'bn_affine_trainable': True,
        'sampling': 'slice_uniform_replacement',
        'augmentation': VERSION,
        'test_pixels_loaded': 0,
        'split_hash': p.validate_split(prod_split, expected_counts=(204, 36, 60)),
        'cache_inventory_sha256': 'proof',
        'w0_sha256': W0_EXPECTED_SHA256,
        'source_sha256': d.LEGACY_SOURCE_SHA256,
        'environment': numerical_environment(),
        'compute': d.measured_compute(),
    }
    with pytest.raises(RuntimeError, match='trusted immutable W0|W0 path'):
        d.assert_production_protocol(
            prod_cfg, prod_split, {'inventory_sha256': 'proof'}, w0_path=None)
    # Arbitrary state without matching trusted file is refused.
    with pytest.raises(RuntimeError, match='trusted immutable W0|W0 path|missing'):
        d.assert_production_protocol(
            prod_cfg, prod_split, {'inventory_sha256': 'proof'},
            w0_path=work / 'missing_w0.pt', w0_state=initial)


def test_failure_preserves_owned_artifacts(fx, monkeypatch):
    study = fx['root'] / 'study_fail_preserve'
    calls = []

    real = d.train_dropout_arm

    def boom(*args, **kwargs):
        cfg = kwargs.get('cfg', args[3] if len(args) > 3 else None)
        calls.append(cfg['arm'] if cfg else None)
        if cfg and cfg['arm'] == 'ordinary_dropout':
            # Let control complete; fail treatment after its out root exists by
            # calling real then raising — simpler: raise before treatment body
            # after control done.
            raise RuntimeError('dropout arm exploded')
        return real(*args, **kwargs)

    monkeypatch.setattr(d, 'train_dropout_arm', boom)
    with pytest.raises(RuntimeError, match='exploded'):
        d.run_dropout_pair(
            study, train_cases=fx['train'], val_cases=fx['val'],
            parent_control_config=fx['parent'], parent_streams=fx['streams'],
            split=fx['split'], fixture_mode='synthetic',
            synthetic_overrides=fx['overrides'], w0_state=fx['initial'],
            sink_factory=BusySink)
    assert calls == ['control', 'ordinary_dropout']
    assert (study / 'control' / 'COMPLETE.json').is_file()
    assert (study / 'PAIR_FAILED.json').is_file()
    failure = json.loads((study / 'PAIR_FAILED.json').read_text())
    assert failure['acceptance_marker'] is False
    assert failure['launch_approval'] is False
    assert not (study / 'ordinary_dropout' / 'COMPLETE.json').exists()


def test_never_opens_test_sentinel_pixels(fx):
    # Sentinel exists; membership check must not decode it. Pair must succeed.
    study = fx['root'] / 'study_sentinel'
    result = d.run_dropout_pair(
        study, train_cases=fx['train'], val_cases=fx['val'],
        parent_control_config=fx['parent'], parent_streams=fx['streams'],
        split=fx['split'], fixture_mode='synthetic',
        synthetic_overrides=fx['overrides'], w0_state=fx['initial'],
        test_sentinel_paths=(fx['sentinel'],))
    assert result['arms']['control']['test_pixels_loaded'] == 0
    assert fx['sentinel'].read_bytes().startswith(b'TEST PIXELS')


def test_sink_rng_isolation_null_offline_claim(fx):
    study = fx['root'] / 'study_null'
    result = d.run_dropout_pair(
        study, train_cases=fx['train'], val_cases=fx['val'],
        parent_control_config=fx['parent'], parent_streams=fx['streams'],
        split=fx['split'], fixture_mode='synthetic',
        synthetic_overrides=fx['overrides'], w0_state=fx['initial'],
        sink_factory=d.NullSink)
    assert result['network']['injected_sink_may_network'] is False
    assert result['network']['pipeline_module_opens_sockets'] is False

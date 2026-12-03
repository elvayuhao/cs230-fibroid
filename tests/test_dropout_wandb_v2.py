"""Synthetic Dropout PrivateSink tests. All SDK operations mocked; never contact W&B."""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import dropout_wandb_v2 as w
from campaigns.elva_20261127 import dropout_runner_v2 as d
from fibroid import paired_continuation as p
from fibroid.model import UNet


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def production_cfg(arm='ordinary_dropout', *, n_train=None, n_val=None, n_test=None):
    n_train = w.PRODUCTION_N_TRAIN if n_train is None else n_train
    n_val = w.PRODUCTION_N_VALIDATION if n_val is None else n_val
    n_test = w.PRODUCTION_N_TEST if n_test is None else n_test
    split = {
        'train': [f'train_{i}' for i in range(n_train)],
        'validation': [f'val_{i}' for i in range(n_val)],
        'test_not_loaded': [f'test_{i}' for i in range(n_test)],
    }
    cfg = {
        **copy.deepcopy(d.PRODUCTION_FIXED),
        'execution': w.EXECUTION,
        'arm': arm,
        'dropout_p': d.ARM_P[arm],
        'matched_dropout_seed': 0,
        'dropout_kind': w.DROPOUT_KIND,
        'fixture_mode': 'production',
        'primary_endpoint': 'final_epoch_12',
        'selection_limit': 'One fold/seed',
        'comparison_note': 'Ordinary Dropout vs RSC reported separately',
        'split_hash': p.validate_split(split),
        'cache_inventory_sha256': 'synthetic_cache',
        'environment': {},
        'compute': {},
    }
    # Production builder does NOT include initialization_sha256 (synthetic-only).
    assert 'initialization_sha256' not in cfg
    return cfg, split


def write_split(out, split):
    """Runner writes split_ids before sink construction; fixtures must too."""
    write(out / 'split_ids.json', split)


def write_preflight(out, cfg, *, digest=None, **overrides):
    """Runner writes preflight_binding.json before sink; fixtures must too."""
    payload = {
        'status': 'passed',
        'fixture_mode': 'production',
        'batches': cfg['additional_epochs'] * cfg['steps_per_epoch'],
        'additional_epochs': cfg['additional_epochs'],
        'test_pixels_loaded': 0,
        'test_files_opened': 0,
        'w0_parameter_digest': digest or ('b' * 64),
        'split_hash': cfg['split_hash'],
        'schema_note': (
            'Budget reads additional_epochs; membership from split_ids, '
            'not embedded config lists'),
    }
    payload.update(overrides)
    write(out / 'preflight_binding.json', payload)
    return payload


def bind_synthetic_roots(monkeypatch, logical_runs, canonical_runs):
    logical_runs = Path(logical_runs)
    canonical_runs = Path(canonical_runs)
    out_logical = logical_runs / w.OUTPUT_RELATIVE
    out_canonical = canonical_runs / w.OUTPUT_RELATIVE
    monkeypatch.setattr(w, 'REVIEWED_LOGICAL_RUNS_ROOT', logical_runs)
    monkeypatch.setattr(w, 'APPROVED_CANONICAL_RUNS_ROOT', canonical_runs)
    monkeypatch.setattr(w, 'OUTPUT_ROOT', out_logical)
    monkeypatch.setattr(w, 'CANONICAL_OUTPUT_ROOT', out_canonical)
    return out_logical, out_canonical


def patch_tiny_inventory(monkeypatch, *, n_train=2, n_val=2, n_test=1, n_slices=4):
    monkeypatch.setattr(w, 'PRODUCTION_N_TRAIN', n_train)
    monkeypatch.setattr(w, 'PRODUCTION_N_VALIDATION', n_val)
    monkeypatch.setattr(w, 'PRODUCTION_N_TEST', n_test)
    monkeypatch.setattr(w, 'PRODUCTION_N_SLICES', n_slices)


def make_direct_roots(tmp_path, monkeypatch, *, arms=('ordinary_dropout',)):
    volume = (tmp_path / 'volume').resolve()
    volume.mkdir()
    out_logical, out_canonical = bind_synthetic_roots(monkeypatch, volume, volume)
    assert out_logical == out_canonical
    for arm in arms:
        (out_canonical / arm).mkdir(parents=True, exist_ok=True)
    return out_canonical


def make_mounted_roots(tmp_path, monkeypatch, *, arms=('ordinary_dropout',)):
    volume = (tmp_path / '__modal' / 'volumes' / w.APPROVED_OWN_VOLUME_ID).resolve()
    volume.mkdir(parents=True)
    for arm in arms:
        (volume / w.OUTPUT_RELATIVE / arm).mkdir(parents=True, exist_ok=True)
    logical_runs = tmp_path / 'runs'
    logical_runs.symlink_to(volume, target_is_directory=True)
    return bind_synthetic_roots(monkeypatch, logical_runs, volume)


@pytest.fixture
def production(tmp_path, monkeypatch):
    patch_tiny_inventory(monkeypatch)
    make_direct_roots(tmp_path, monkeypatch, arms=('ordinary_dropout',))
    cfg, split = production_cfg('ordinary_dropout')
    out = w.OUTPUT_ROOT / cfg['arm']
    write_split(out, split)
    write_preflight(out, cfg)
    return out, cfg, split


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    patch_tiny_inventory(monkeypatch)
    return make_mounted_roots(
        tmp_path, monkeypatch, arms=('ordinary_dropout', 'control'))


class Run:
    id = 'mock_run'

    def __init__(self):
        self.summary, self.logs, self.artifacts, self.finishes, self.metrics = (
            {}, [], [], [], [])

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, value):
        self.logs.append(value)
        random.random()
        np.random.random()
        torch.rand(1)

    def log_artifact(self, artifact):
        self.artifacts.append(artifact)

    def finish(self, **kwargs):
        self.finishes.append(kwargs)


class Table:
    def __init__(self, *, columns):
        self.columns, self.data = columns, []

    def add_data(self, *row):
        self.data.append(row)


class Artifact:
    def __init__(self, name, **kwargs):
        self.name, self.files = name, []

    def add_file(self, path, *, name):
        self.files.append((path, name))


@pytest.fixture
def sdk(monkeypatch):
    state = SimpleNamespace(
        access='PRIVATE', init_calls=[], images=[], queries=[], run=Run())

    def query(document):
        assert 'entityName: "elvayu-stanford-university"' in document
        assert 'name: "umd-fibroid"' in document
        state.queries.append(document)
        return {'project': {'name': w.PROJECT, 'access': state.access}}

    def init(**kwargs):
        state.init_calls.append(kwargs)
        return state.run

    def image(path, **kwargs):
        assert Path(path).is_file()
        state.images.append(path)
        if getattr(state, 'flip_after_image', False):
            state.access = 'PUBLIC'
        return {'fake_image': path}

    module = SimpleNamespace(
        Api=lambda **kw: SimpleNamespace(client=SimpleNamespace(execute=query)),
        init=init, Settings=lambda **kw: kw, Image=image, Table=Table,
        Artifact=Artifact)
    monkeypatch.setitem(sys.modules, 'wandb', module)
    monkeypatch.setitem(sys.modules, 'wandb_gql', SimpleNamespace(gql=lambda x: x))
    return state


def exports(out, cfg, split, *, slices_per_patient=2):
    """Tiny synthetic montage inventory; JPG bytes never decoded by mock SDK."""
    epochs = cfg['additional_epochs']
    steps = cfg['steps_per_epoch']
    n_slices = len(split['validation']) * slices_per_patient
    assert n_slices == w.PRODUCTION_N_SLICES
    summary = {
        'status': 'complete',
        'execution': w.EXECUTION,
        'arm': cfg['arm'],
        'dropout_p': cfg['dropout_p'],
        'fixture_mode': 'production',
        'completed_epochs': epochs,
        'additional_epochs': epochs,
        'completed_updates': epochs * steps,
        'expected_updates': epochs * steps,
        'best_epoch': 1,
        'best_student_dice': 0.5,
        'final_student_dice': 0.4,
        'initial_w0_dice': 0.3,
        'primary_endpoint': cfg['primary_endpoint'],
        'secondary_endpoint': 'best_including_epoch0',
        'test_pixels_loaded': 0,
        'qualitative_slices': n_slices,
        'config_sha256': p.json_sha(cfg),
        'w0_parameter_digest': 'b' * 64,  # matches default write_preflight digest
        'acceptance_marker': False,
        'launch_approval': False,
        'comparison_status': 'pending independent audit; not launch approval',
    }
    write(out / 'config.json', cfg)
    write(out / 'split_ids.json', split)
    write_preflight(out, cfg, digest=summary['w0_parameter_digest'])
    write(out / 'TRAINING_COMPLETE.json', summary)
    write(out / 'history.json', [
        {'epoch': i, 'val/dice': 0.4 + 0.01 * i, 'steps': steps,
         'completed_updates': i * steps}
        for i in range(1, epochs + 1)
    ])
    write(out / 'epoch_zero.json', {'phase': 'val', 'patients': []})
    reports, manifests = {}, {}
    for phase in ('best', 'final'):
        prefix = 'best' if phase == 'best' else 'val'
        report = {
            'phase': prefix,
            'patient_ids': split['validation'],
            'patients': [{'id': pid} for pid in split['validation']],
            'summary': {
                f'{prefix}/patient_dice': 2 / 3,
                f'{prefix}/false_positives_per_patient': 0.0,
                f'{prefix}/lesion_recall': 1.0,
                f'{prefix}/mean_foreground_fraction_pred': 0.1,
                f'{prefix}/mean_foreground_fraction_gt': 0.1,
                f'{prefix}/loss_patient_mean': 0.5,
                f'{prefix}/caution': 'Voxel proxy, not clinical size.',
                f'{prefix}/detection_rule': 'Any overlap.',
            },
        }
        rows = []
        for pid in split['validation']:
            for z in range(slices_per_patient):
                relative = f'qualitative/{phase}/{pid}_{z:03d}.jpg'
                image = out / relative
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(b'synthetic mocked image')
                rows.append({
                    'patient': pid, 'slice': z, 'slice_dice': 2 / 3,
                    'tp': 1, 'fn': 1, 'fp': 0, 'gt_pixels': 2, 'image': relative,
                })
        manifest = {
            'phase': phase, 'split': 'validation', 'threshold': cfg['threshold'],
            'n_patients': len(split['validation']), 'n_slices': len(rows),
            'rows': rows,
        }
        write(out / f'{phase}_metrics.json', report)
        write(out / f'qualitative_{phase}.json', manifest)
        reports[phase], manifests[phase] = report, manifest
    return summary, reports['best'], manifests['best']['rows']


def test_strict_production_config(production):
    out, cfg, _split = production
    canonical, preflight = w.validate_config(out, cfg)
    assert canonical == out.resolve()
    assert preflight['batches'] == w.PRODUCTION_N_BATCHES == 3492
    assert preflight['w0_parameter_digest'] == 'b' * 64
    assert len(preflight['preflight_sha256']) == 64
    assert 'initialization_sha256' not in cfg


def test_control_arm_zero_p_accepted_without_wandb_run(tmp_path, monkeypatch, sdk):
    patch_tiny_inventory(monkeypatch)
    make_direct_roots(tmp_path, monkeypatch, arms=('control',))
    cfg, split = production_cfg('control')
    out = w.OUTPUT_ROOT / cfg['arm']
    write_split(out, split)
    write_preflight(out, cfg)
    w.validate_config(out, cfg)
    assert sdk.init_calls == []
    assert not list(out.glob('wandb.json'))


def test_control_rejects_nonzero_p_before_init(tmp_path, monkeypatch, sdk):
    patch_tiny_inventory(monkeypatch)
    make_direct_roots(tmp_path, monkeypatch, arms=('control',))
    cfg, split = production_cfg('control')
    out = w.OUTPUT_ROOT / cfg['arm']
    write_split(out, split)
    write_preflight(out, cfg)
    cfg['dropout_p'] = 0.1
    with pytest.raises(ValueError, match='dropout'):
        w.PrivateSink(out, cfg)
    assert sdk.init_calls == []
    assert not sdk.queries


def test_ordinary_dropout_rejects_zero_p_before_init(production, sdk):
    out, cfg, _split = production
    cfg['dropout_p'] = 0.0
    with pytest.raises(ValueError, match='dropout'):
        w.PrivateSink(out, cfg)
    assert sdk.init_calls == []


@pytest.mark.parametrize('key,value', [
    ('execution', 'arbitrary'), ('arm', 'kuba'), ('lr', 0.1),
    ('w0_sha256', 'wrong'), ('source_sha256', 'wrong'),
    ('fixture_mode', 'synthetic'), ('additional_epochs', 13),
    ('threshold', float('nan')), ('batch_size', 8), ('steps_per_epoch', 10),
    ('seed', 7), ('matched_dropout_seed', 9),
    ('model_channels', [16, 32, 64, 128]), ('primary_endpoint', 'best'),
    ('sampling', 'wrong'), ('test_pixels_loaded', 1),
    ('dropout_kind', 'wrong'),
    ('split_hash', 'deadbeefdeadbeef'),  # plausible 16-hex but wrong vs split_ids
])
def test_config_changes_fail_before_init(production, sdk, key, value):
    out, cfg, _split = production
    cfg[key] = value
    with pytest.raises(ValueError):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls
    assert not sdk.queries


def test_optional_cfg_init_digest_must_match_preflight_if_present(production, sdk):
    out, cfg, _split = production
    cfg['initialization_sha256'] = 'c' * 64  # disagrees with preflight b*64
    with pytest.raises(ValueError, match='initialization_sha256|preflight|digest'):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_missing_split_ids_fails_before_any_query(production, sdk):
    out, cfg, _split = production
    (out / 'split_ids.json').unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_missing_preflight_fails_before_any_query(production, sdk):
    out, cfg, _split = production
    (out / 'preflight_binding.json').unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries


@pytest.mark.parametrize('key,value', [
    ('status', 'failed'),
    ('fixture_mode', 'synthetic'),
    ('batches', 1),
    ('test_pixels_loaded', 1),
    ('test_files_opened', 1),
    ('w0_parameter_digest', 'short'),
])
def test_preflight_drift_fails_before_any_query(production, sdk, key, value):
    out, cfg, _split = production
    write_preflight(out, cfg, **{key: value})
    with pytest.raises(ValueError):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_summary_w0_digest_mismatch_fails_before_images(production, sdk):
    out, cfg, split = production
    payload = exports(out, cfg, split)
    summary, best, rows = payload
    sink = w.PrivateSink(out, cfg)
    summary = dict(summary)
    summary['w0_parameter_digest'] = 'c' * 64
    write(out / 'TRAINING_COMPLETE.json', summary)
    with pytest.raises(ValueError, match='w0_parameter_digest|preflight|digest'):
        sink.finish(out, summary, best, rows)
    assert not sdk.images and not sdk.run.artifacts


def test_split_hash_string_alone_insufficient_without_matching_file(production, sdk):
    out, cfg, split = production
    split['validation'] = list(split['validation']) + ['val_extra']
    write_split(out, split)  # file no longer matches cfg['split_hash']
    with pytest.raises(ValueError, match='split'):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_actual_production_builder_config_binds_preflight_no_synthetic_init_key(
        tmp_path, monkeypatch, sdk):
    """Non-bypassed: real build_dropout_config production shape + 204/36/60 split."""
    # Keep default production inventory counts (do not patch tiny).
    make_direct_roots(tmp_path, monkeypatch, arms=('ordinary_dropout', 'control'))
    split = {
        'train': [f'train_{i}' for i in range(204)],
        'validation': [f'val_{i}' for i in range(36)],
        'test_not_loaded': [f'test_{i}' for i in range(60)],
    }
    w0 = tmp_path / 'synthetic_w0.pt'
    w0.write_bytes(b'not-a-real-checkpoint')  # path only for parent schema
    parent = {
        **copy.deepcopy(d.PRODUCTION_FIXED),
        'arm': 'control',
        'split_hash': p.validate_split(split),
        'cache_inventory_sha256': 'synthetic_cache',
        'environment': {},
        'compute': {},
        'w0_path': str(w0),
    }
    cfg = d.build_dropout_config(
        parent, arm='ordinary_dropout', fixture_mode='production')
    assert 'initialization_sha256' not in cfg
    assert cfg['dropout_kind'] == w.DROPOUT_KIND
    assert cfg['primary_endpoint'] == 'final_epoch_12'
    assert cfg['additional_epochs'] * cfg['steps_per_epoch'] == 3492
    out = w.OUTPUT_ROOT / cfg['arm']
    write_split(out, split)
    write_preflight(out, cfg, digest='a' * 64)
    canonical, preflight = w.validate_config(out, cfg)
    assert canonical == out.resolve()
    assert preflight['batches'] == 3492
    assert preflight['w0_parameter_digest'] == 'a' * 64
    assert sdk.init_calls == [] and sdk.queries == []
    # Constructor also succeeds without synthetic-only cfg key.
    sink = w.PrivateSink(out, cfg)
    assert sink.preflight['w0_parameter_digest'] == 'a' * 64
    assert 'initialization_sha256' not in sink.cfg
    assert len(sdk.init_calls) == 1


@pytest.mark.parametrize('kind', ['complete', 'alias'])
def test_root_completion_guards(production, sdk, kind):
    out, cfg, _split = production
    if kind == 'complete':
        write(out / 'COMPLETE.json', {})
    if kind == 'alias':
        alias = out.parent / 'alias'
        alias.symlink_to(out, target_is_directory=True)
        out = alias
    with pytest.raises(ValueError):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls


def test_public_project_never_creates_run(production, sdk):
    out, cfg, _split = production
    sdk.access = 'PUBLIC'
    with pytest.raises(ValueError, match='PRIVATE'):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls


def test_full_two_phase_export_and_allowlist(production, sdk):
    out, cfg, split = production
    payload = exports(out, cfg, split)
    write(out / 'unrelated_private.json', {'never': 'upload'})
    sink = w.PrivateSink(out, cfg)
    sink.log({'epoch': 1, 'val/dice': 0.1})
    sink.finish(out, *payload)
    assert sdk.init_calls[0]['entity'] == w.ENTITY
    assert sdk.init_calls[0]['project'] == w.PROJECT
    assert sdk.init_calls[0]['settings']['base_url'] == w.BASE
    assert len(sdk.images) == 2 * w.PRODUCTION_N_SLICES
    tables = {
        k: v for row in sdk.run.logs for k, v in row.items()
        if k.startswith('qualitative/')
    }
    assert set(tables) == {
        f'qualitative/{phase}_all_validation_slices' for phase in ('best', 'final')}
    assert all(len(t.data) == w.PRODUCTION_N_SLICES and t.columns == w.COLUMNS
               for t in tables.values())
    assert sdk.run.summary['final/caution'] == 'Voxel proxy, not clinical size.'
    assert sdk.run.summary['artifact_acceptance'] == 'pending independent full audit'
    assert {name for _, name in sdk.run.artifacts[0].files} == set(w.METADATA_FILES)
    assert sdk.run.finishes == [{}]
    sink.fail()
    assert sdk.run.finishes == [{}]
    with pytest.raises(ValueError):
        sink.finish(out, *payload)


@pytest.mark.parametrize('kind', [
    'missing_final', 'missing_history', 'nan_metric', 'string_metric', 'wrong_phase',
    'bad_count', 'path_traversal', 'symlink', 'wrong_patient', 'missing_patient',
    'slice_gap', 'wrong_dice', 'changed_config', 'changed_summary', 'duplicate_image',
    'already_complete',
])
def test_exports_fail_before_any_image(production, sdk, kind):
    out, cfg, split = production
    payload = exports(out, cfg, split)
    path = out / 'qualitative_final.json'
    manifest = w.read(path)
    if kind == 'missing_final':
        path.unlink()
    elif kind == 'missing_history':
        (out / 'history.json').unlink()
    elif kind in ('nan_metric', 'string_metric', 'wrong_phase'):
        report = w.read(out / 'final_metrics.json')
        if kind == 'wrong_phase':
            report['phase'] = 'test'
        else:
            report['summary']['val/patient_dice'] = (
                float('nan') if kind == 'nan_metric' else 'bad')
        write(out / 'final_metrics.json', report)
    elif kind == 'changed_config':
        write(out / 'config.json', {})
    elif kind == 'changed_summary':
        write(out / 'TRAINING_COMPLETE.json', {})
    elif kind == 'already_complete':
        pass  # written after init; COMPLETE must appear only after finish
    else:
        row = manifest['rows'][0]
        if kind == 'bad_count':
            row['tp'] = -1
        if kind == 'path_traversal':
            row['image'] = '../outside.jpg'
        if kind == 'symlink':
            target = out / row['image']
            external = out.parent / 'outside.jpg'
            external.write_bytes(b'never upload')
            target.unlink()
            target.symlink_to(external)
        if kind == 'wrong_patient':
            row['patient'] = split['test_not_loaded'][0]
        if kind == 'missing_patient':
            manifest['rows'].pop()
            manifest['n_slices'] = len(manifest['rows'])
        if kind == 'slice_gap':
            row['slice'] = 2
        if kind == 'wrong_dice':
            row['slice_dice'] = 0.9
        if kind == 'duplicate_image':
            manifest['rows'][1]['image'] = manifest['rows'][0]['image']
        write(path, manifest)
    sink = w.PrivateSink(out, cfg)
    if kind == 'already_complete':
        write(out / 'COMPLETE.json', payload[0])
    with pytest.raises((ValueError, FileNotFoundError)):
        sink.finish(out, *payload)
    assert not sdk.images and not sdk.run.logs and not sdk.run.artifacts
    sink.fail()
    assert sdk.run.finishes == [{'exit_code': 1}]


def test_privacy_change_blocks_image_transfer(production, sdk):
    out, cfg, split = production
    payload = exports(out, cfg, split)
    sink = w.PrivateSink(out, cfg)
    sdk.flip_after_image = True
    with pytest.raises(ValueError, match='PRIVATE'):
        sink.finish(out, *payload)
    assert not sdk.run.logs and not sdk.run.artifacts


def test_ambiguous_start_never_creates_duplicate(production, sdk):
    out, cfg, _split = production
    write(out / 'wandb_starting.json', {})
    with pytest.raises(ValueError, match='starting|Ambiguous|manual review|resume'):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries
    assert (out / 'wandb_starting.json').is_file()


def test_preexisting_receipt_refuses_second_init_no_resume(production, sdk):
    """No implicit resume: first sink leaves wandb.json; second init is refused."""
    out, cfg, _split = production
    w.PrivateSink(out, cfg)
    assert len(sdk.init_calls) == 1
    assert (out / 'wandb.json').is_file()
    saved = dict(w.read(out / 'wandb.json'))
    with pytest.raises(ValueError, match='Preexisting wandb.json|manual review|resume'):
        w.PrivateSink(out, cfg)
    assert len(sdk.init_calls) == 1
    assert not any('resume' in call for call in sdk.init_calls)
    # Receipt preserved for manual review (not overwritten/cleared).
    assert w.read(out / 'wandb.json') == saved


def test_null_sink_receipt_refused_before_init(production, sdk):
    out, cfg, _split = production
    write(out / 'wandb.json', {
        'mode': 'null_sink', 'execution': w.EXECUTION, 'arm': cfg['arm']})
    with pytest.raises(ValueError, match='Preexisting wandb.json|manual review|resume'):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries
    assert (out / 'wandb.json').is_file()


def test_setup_failure_closes_started_run(production, sdk, monkeypatch):
    out, cfg, _split = production

    def fail(*a, **kw):
        raise RuntimeError('mock metric definition failed')

    monkeypatch.setattr(sdk.run, 'define_metric', fail)
    with pytest.raises(RuntimeError):
        w.PrivateSink(out, cfg)
    assert sdk.run.finishes == [{'exit_code': 1}]
    assert (out / 'wandb_starting.json').exists()
    # Starting marker preserved; second attempt refused with no additional init.
    with pytest.raises(ValueError, match='starting|Ambiguous|manual review|resume'):
        w.PrivateSink(out, cfg)
    assert len(sdk.init_calls) == 1
    assert len(sdk.queries) == 1  # only the first private_project before failed setup


def test_nonfinite_log_rejected(production, sdk):
    out, cfg, _split = production
    sink = w.PrivateSink(out, cfg)
    with pytest.raises(ValueError):
        sink.log({'val/dice': float('inf')})
    assert not sdk.run.logs


def test_split_count_drift_fails_before_images(production, sdk):
    out, cfg, split = production
    payload = exports(out, cfg, split)
    split['validation'].append('extra_val')
    write(out / 'split_ids.json', split)
    # Split is bound at init (before any W&B query), not deferred to finish.
    with pytest.raises(ValueError, match='split'):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls and not sdk.queries and not sdk.images


def test_real_tiny_runner_exports_through_mocked_sink(tmp_path, monkeypatch, sdk):
    """Tiny real runner artifacts finish through mocked PrivateSink.

    Scope: SDK integration only. Deliberately monkeypatches validate_config and
    verify_own_arm_output — NOT a production identity bypass path. Separate
    non-bypassed tests cover config/mount/manifest/split guards.
    """
    patch_tiny_inventory(monkeypatch, n_train=1, n_val=1, n_test=1, n_slices=2)

    def _bypass_preflight(out, cfg):
        path = Path(out) / 'preflight_binding.json'
        data = json.loads(path.read_text())
        return {
            'status': 'passed', 'fixture_mode': 'production',
            'batches': data.get('batches', w.PRODUCTION_N_BATCHES),
            'test_pixels_loaded': 0, 'test_files_opened': 0,
            'w0_parameter_digest': data['w0_parameter_digest'],
            'preflight_sha256': w.file_sha256(path),
            'preflight_path': 'preflight_binding.json',
        }

    def _bypass_validate(out, cfg):
        # Explicit identity bypass for SDK-wiring only; not production proof.
        return Path(out).resolve(), _bypass_preflight(out, cfg)

    monkeypatch.setattr(w, 'validate_config', _bypass_validate)
    monkeypatch.setattr(w, 'validate_preflight', _bypass_preflight)
    monkeypatch.setattr(w, 'verify_own_arm_output', lambda out, arm: Path(out).resolve())
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())

    def case(pid, seed):
        image = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(seed))
        labels = torch.zeros(2, 16, 16, dtype=torch.uint8)
        labels[:, 4:10, 6:12] = 3
        return dict(id=pid, image=image, labels=labels, myoma=labels == 3, voxel_ml=0.01)

    train, val = [case('tr', 1)], [case('va', 2)]
    split = dict(train=['tr'], validation=['va'], test_not_loaded=['unopened'])
    w0 = tmp_path / 'synthetic_w0.pt'
    torch.save({'model': initial}, w0)
    base = p.make_config(
        'control', split, {'inventory_sha256': 'synthetic'}, w0,
        epochs=2, batch_size=2, steps=2, channels=(2, 4), source_commit='synthetic')
    overrides = dict(
        initialization_sha256=d.parameter_digest(initial), matched_dropout_seed=0)
    streams = d.build_parent_streams_from_cases(
        train, d.build_dropout_config(
            base, arm='control', fixture_mode='synthetic',
            synthetic_overrides=overrides))
    root = tmp_path / 'study'
    d.run_dropout_pair(
        root, train_cases=train, val_cases=val, parent_control_config=base,
        parent_streams=streams, split=split, fixture_mode='synthetic',
        synthetic_overrides=overrides, w0_state=initial, sink_factory=d.NullSink)
    arm_out = root / 'ordinary_dropout'
    cfg = json.loads((arm_out / 'config.json').read_text())
    # Keep tiny budget; only flip identities required by prepare_exports.
    prod_cfg = copy.deepcopy(cfg)
    prod_cfg['fixture_mode'] = 'production'
    prod_cfg['primary_endpoint'] = 'final_epoch_12'
    prod_cfg['dropout_kind'] = w.DROPOUT_KIND
    prod_cfg.pop('initialization_sha256', None)  # production builder omits this
    summary = json.loads((arm_out / 'COMPLETE.json').read_text())
    (arm_out / 'COMPLETE.json').unlink()
    (arm_out / 'wandb.json').unlink(missing_ok=True)
    (arm_out / 'wandb_starting.json').unlink(missing_ok=True)
    digest = summary.get('w0_parameter_digest') or d.parameter_digest(initial)
    if not (isinstance(digest, str) and len(digest) == 64):
        digest = d.parameter_digest(initial)
    summary = {
        **summary,
        'fixture_mode': 'production',
        'execution': d.EXECUTION,
        'primary_endpoint': 'final_epoch_12',
        'secondary_endpoint': 'best_including_epoch0',
        'acceptance_marker': False,
        'launch_approval': False,
        'config_sha256': p.json_sha(prod_cfg),
        'additional_epochs': summary['completed_epochs'],
        'expected_updates': summary['completed_updates'],
        'w0_parameter_digest': digest,
    }
    write(arm_out / 'config.json', prod_cfg)
    write_preflight(arm_out, prod_cfg, digest=digest)
    write(arm_out / 'TRAINING_COMPLETE.json', summary)
    best = json.loads((arm_out / 'best_metrics.json').read_text())
    rows = json.loads((arm_out / 'qualitative_best.json').read_text())['rows']
    monkeypatch.setattr(w, 'PRODUCTION_N_SLICES', len(rows))
    sink = w.PrivateSink(arm_out, prod_cfg)
    sink.finish(arm_out, summary, best, rows)
    assert len(sdk.images) == 2 * len(rows)
    assert sdk.run.artifacts
    assert sdk.run.summary['artifact_acceptance'] == 'pending independent full audit'
    assert sdk.run.finishes == [{}]


@pytest.mark.parametrize('arm,form', [
    ('ordinary_dropout', 'logical'),
    ('ordinary_dropout', 'canonical'),
    ('control', 'logical'),
    ('control', 'canonical'),
])
def test_mounted_own_volume_accepts_logical_or_canonical_arm(mounted, sdk, arm, form):
    out_logical, out_canonical = mounted
    cfg, split = production_cfg(arm)
    out = (out_logical if form == 'logical' else out_canonical) / arm
    write_split(out, split)
    write_preflight(out, cfg)
    canonical, _preflight = w.validate_config(out, cfg)
    assert canonical == (out_canonical / arm).resolve()
    assert sdk.init_calls == [] and sdk.queries == []


@pytest.mark.parametrize('arm', ['ordinary_dropout', 'control'])
def test_mounted_sink_finish_exports_through_allowed_mount(mounted, sdk, arm):
    out_logical, out_canonical = mounted
    cfg, split = production_cfg(arm)
    logical = out_logical / arm
    write_split(logical, split)
    write_preflight(logical, cfg)
    payload = exports(logical, cfg, split)
    sink = w.PrivateSink(logical, cfg)
    assert sink.out == (out_canonical / arm).resolve()
    sink.log({'epoch': 1, 'val/dice': 0.1})
    sink.finish(logical, *payload)
    assert sdk.init_calls and sdk.images and sdk.run.artifacts
    assert sdk.init_calls[0]['dir'] == str(sink.out)
    with pytest.raises(ValueError, match='Wrong/closed'):
        sink.finish(out_canonical / arm, *payload)


def test_mounted_rejects_wrong_logical_path_before_query(mounted, sdk, tmp_path):
    cfg, split = production_cfg('ordinary_dropout')
    wrong = tmp_path / 'other_runs' / w.OUTPUT_RELATIVE / 'ordinary_dropout'
    wrong.mkdir(parents=True)
    write_split(wrong, split)
    write_preflight(wrong, cfg)
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(wrong, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_wrong_volume_before_query(tmp_path, monkeypatch, sdk):
    patch_tiny_inventory(monkeypatch)
    other = (tmp_path / '__modal' / 'volumes' / 'vo-WRONGVOLUME000000000000').resolve()
    other.mkdir(parents=True)
    (other / w.OUTPUT_RELATIVE / 'ordinary_dropout').mkdir(parents=True)
    logical_runs = tmp_path / 'runs'
    logical_runs.symlink_to(other, target_is_directory=True)
    approved = (tmp_path / '__modal' / 'volumes' / w.APPROVED_OWN_VOLUME_ID).resolve()
    approved.mkdir(parents=True)
    (approved / w.OUTPUT_RELATIVE / 'ordinary_dropout').mkdir(parents=True)
    bind_synthetic_roots(monkeypatch, logical_runs, approved)
    cfg, split = production_cfg('ordinary_dropout')
    arm = w.OUTPUT_ROOT / 'ordinary_dropout'
    write_split(arm, split)
    write_preflight(arm, cfg)
    with pytest.raises(ValueError, match='approved canonical'):
        w.PrivateSink(arm, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_alias_into_valid_arm_before_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg, split = production_cfg('ordinary_dropout')
    write_split(out_canonical / 'ordinary_dropout', split)
    write_preflight(out_canonical / 'ordinary_dropout', cfg)
    alias = out_logical / 'alias_arm'
    alias.symlink_to(out_canonical / 'ordinary_dropout', target_is_directory=True)
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(alias, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_intermediate_child_symlink_before_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg, split = production_cfg('ordinary_dropout')
    results = out_canonical
    real_arm = results / 'ordinary_dropout'
    write_split(real_arm, split)
    write_preflight(real_arm, cfg)
    real_arm.rename(results / 'ordinary_dropout_real')
    real_arm.symlink_to(results / 'ordinary_dropout_real', target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        w.PrivateSink(out_logical / 'ordinary_dropout', cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_other_execution_before_query(mounted, sdk):
    cfg, split = production_cfg('ordinary_dropout')
    other_exec = (
        w.APPROVED_CANONICAL_RUNS_ROOT / w.CAMPAIGN / 'other_execution_v1'
        / 'results' / 'ordinary_dropout')
    other_exec.mkdir(parents=True)
    write_split(other_exec, split)
    write_preflight(other_exec, cfg)
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(other_exec, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_finish_refuses_unreviewed_alias_before_any_new_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg, split = production_cfg('ordinary_dropout')
    out = out_logical / cfg['arm']
    write_split(out, split)
    write_preflight(out, cfg)
    payload = exports(out, cfg, split)
    sink = w.PrivateSink(out, cfg)
    alias = out_logical.parent.parent / 'unreviewed_arm_alias'
    alias.symlink_to(out_canonical / cfg['arm'], target_is_directory=True)
    queries = len(sdk.queries)
    with pytest.raises(ValueError):
        sink.finish(alias, *payload)
    assert len(sdk.queries) == queries and not sdk.images


def test_finish_canonical_form_rechecks_logical_mount(mounted, sdk, tmp_path):
    out_logical, out_canonical = mounted
    cfg, split = production_cfg('ordinary_dropout')
    out = out_canonical / cfg['arm']
    write_split(out, split)
    write_preflight(out, cfg)
    payload = exports(out, cfg, split)
    sink = w.PrivateSink(out, cfg)
    logical_root = w.REVIEWED_LOGICAL_RUNS_ROOT
    logical_root.unlink()
    wrong = tmp_path / 'wrong_volume'
    wrong.mkdir()
    logical_root.symlink_to(wrong, target_is_directory=True)
    queries = len(sdk.queries)
    with pytest.raises(ValueError):
        sink.finish(out, *payload)
    assert len(sdk.queries) == queries and not sdk.images


def test_output_root_only_override_rejected_before_sdk(tmp_path, monkeypatch, sdk):
    patch_tiny_inventory(monkeypatch)
    monkeypatch.setattr(w, 'OUTPUT_ROOT', tmp_path / 'results')
    arm = tmp_path / 'results' / 'ordinary_dropout'
    arm.mkdir(parents=True)
    cfg, split = production_cfg('ordinary_dropout')
    write_split(arm, split)
    write_preflight(arm, cfg)
    with pytest.raises(ValueError, match='Incoherent output root constants'):
        w.PrivateSink(w.OUTPUT_ROOT / 'ordinary_dropout', cfg)
    assert not sdk.init_calls and not sdk.queries
    assert not any(tmp_path.rglob('wandb_starting.json'))
    assert not any(tmp_path.rglob('wandb.json'))


def test_reviewed_volume_constants_match_native_detail_evidence():
    import hashlib
    review = Path(
        'campaigns/elva_20261127/run_outputs/remote/native_detail_v1/review.json')
    raw = review.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == w.REVIEWED_NATIVE_DETAIL_REVIEW_SHA256
    canonical_cache = json.loads(raw)['canonical_cache']
    assert canonical_cache.startswith(
        f'/__modal/volumes/{w.APPROVED_OWN_VOLUME_ID}/')
    assert w.APPROVED_OWN_VOLUME_ID == 'vo-8YwJhQf3TIVnwSXuB37IAH'
    assert w.OUTPUT_RELATIVE == (
        Path('elva_campaign_20261127') / 'ordinary_dropout_v2' / 'results')
    assert w.OUTPUT_ROOT == Path('/runs') / w.OUTPUT_RELATIVE
    assert w.CANONICAL_OUTPUT_ROOT == (
        Path('/__modal/volumes') / w.APPROVED_OWN_VOLUME_ID / w.OUTPUT_RELATIVE)
    assert w.PRODUCTION_N_SLICES == 824
    assert w.PRODUCTION_N_VALIDATION == 36

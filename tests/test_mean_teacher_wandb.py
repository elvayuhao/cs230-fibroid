"""Synthetic sink tests. All SDK operations are mocked; never contact W&B."""
import copy
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import mean_teacher_wandb as w
from campaigns.elva_20261127 import mean_teacher_runner as r
from fibroid.model import UNet


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def production_cfg(arm='mean_teacher'):
    weight = 0.0 if arm == 'supervised_control' else 1.0
    return {
        **copy.deepcopy(r.PRODUCTION_DEFAULTS), 'execution': w.EXECUTION,
        'arm': arm, 'consistency_max_weight': weight,
        'initialization_sha256': w.INITIAL_SHA,
        'enforce_production_identity': True, 'enforce_production_counts': True,
        'train_ids': [f'train_{i}' for i in range(51)],
        'unused_training_ids': [f'unused_{i}' for i in range(153)],
        'validation_ids': [f'val_{i}' for i in range(36)],
        'test_not_loaded': [f'test_{i}' for i in range(60)],
    }


def bind_synthetic_roots(monkeypatch, logical_runs, canonical_runs):
    """Test-only root replacement; production exposes no bypass API."""
    logical_runs = Path(logical_runs)
    canonical_runs = Path(canonical_runs)
    out_logical = logical_runs / w.OUTPUT_RELATIVE
    out_canonical = canonical_runs / w.OUTPUT_RELATIVE
    monkeypatch.setattr(w, 'REVIEWED_LOGICAL_RUNS_ROOT', logical_runs)
    monkeypatch.setattr(w, 'APPROVED_CANONICAL_RUNS_ROOT', canonical_runs)
    monkeypatch.setattr(w, 'OUTPUT_ROOT', out_logical)
    monkeypatch.setattr(w, 'CANONICAL_OUTPUT_ROOT', out_canonical)
    return out_logical, out_canonical


def make_direct_roots(tmp_path, monkeypatch, *, arms=('mean_teacher',)):
    """Same physical directory for logical and canonical (no symlink)."""
    volume = (tmp_path / 'volume').resolve()
    volume.mkdir()
    out_logical, out_canonical = bind_synthetic_roots(monkeypatch, volume, volume)
    assert out_logical == out_canonical
    for arm in arms:
        (out_canonical / arm).mkdir(parents=True, exist_ok=True)
    return out_canonical


def make_mounted_roots(tmp_path, monkeypatch, *, arms=('mean_teacher',)):
    """Provider-style mount: logical /runs symlink → approved own volume."""
    volume = (tmp_path / '__modal' / 'volumes' / w.APPROVED_OWN_VOLUME_ID).resolve()
    volume.mkdir(parents=True)
    for arm in arms:
        (volume / w.OUTPUT_RELATIVE / arm).mkdir(parents=True, exist_ok=True)
    logical_runs = tmp_path / 'runs'
    logical_runs.symlink_to(volume, target_is_directory=True)
    return bind_synthetic_roots(monkeypatch, logical_runs, volume)


@pytest.fixture
def production(tmp_path, monkeypatch):
    make_direct_roots(tmp_path, monkeypatch, arms=('mean_teacher',))
    cfg = production_cfg('mean_teacher')
    out = w.OUTPUT_ROOT / cfg['arm']
    return out, cfg


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    return make_mounted_roots(
        tmp_path, monkeypatch, arms=('mean_teacher', 'supervised_control'))


class Run:
    id = 'mock_run'

    def __init__(self):
        self.summary, self.logs, self.artifacts, self.finishes, self.metrics = {}, [], [], [], []

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, value):
        self.logs.append(value)
        random.random(); np.random.random(); torch.rand(1)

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
    state = SimpleNamespace(access='PRIVATE', init_calls=[], images=[], queries=[], run=Run())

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
        init=init, Settings=lambda **kw: kw, Image=image, Table=Table, Artifact=Artifact)
    monkeypatch.setitem(sys.modules, 'wandb', module)
    monkeypatch.setitem(sys.modules, 'wandb_gql', SimpleNamespace(gql=lambda x: x))
    return state


def exports(out, cfg):
    """One synthetic slice per patient; JPG bytes never sent or decoded by mock SDK."""
    summary = {'status': 'complete', 'arm': cfg['arm'],
               'completed_epochs': cfg['epochs'],
               'completed_updates': cfg['epochs'] * cfg['steps_per_epoch'],
               'test_pixels_loaded': 0, 'primary_endpoint': 'final_student',
               'config_sha256': w.p.json_sha(cfg),
               'qualitative_slices': len(cfg['validation_ids'])}
    write(out / 'config.json', cfg)
    write(out / 'TRAINING_COMPLETE.json', summary)
    write(out / 'history.json', [])
    write(out / 'epoch_zero.json', {})
    reports, manifests = {}, {}
    for phase in ('best', 'final'):
        prefix = 'best' if phase == 'best' else 'val'
        report = {'phase': prefix, 'patient_ids': cfg['validation_ids'],
                  'patients': [{'id': pid} for pid in cfg['validation_ids']],
                  'summary': {f'{prefix}/patient_dice': 2 / 3,
                              f'{prefix}/caution': 'Voxel proxy, not clinical size.',
                              f'{prefix}/detection_rule': 'Any overlap.'}}
        rows = []
        for pid in cfg['validation_ids']:
            relative = f'qualitative/{phase}/{pid}_000.jpg'
            image = out / relative
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(b'synthetic mocked image')
            rows.append({'patient': pid, 'slice': 0, 'slice_dice': 2 / 3,
                         'tp': 1, 'fn': 1, 'fp': 0, 'gt_pixels': 2, 'image': relative})
        manifest = {'phase': phase, 'split': 'validation', 'threshold': cfg['threshold'],
                    'n_patients': len(rows), 'n_slices': len(rows), 'rows': rows}
        write(out / f'{phase}_metrics.json', report)
        write(out / f'qualitative_{phase}.json', manifest)
        reports[phase], manifests[phase] = report, manifest
    return summary, reports['best'], manifests['best']['rows']


def test_strict_production_config(production):
    w.validate_config(*production)


def test_production_control_zero_weight_accepted_without_wandb_run(tmp_path, monkeypatch, sdk):
    make_direct_roots(tmp_path, monkeypatch, arms=('supervised_control',))
    cfg = production_cfg('supervised_control')
    out = w.OUTPUT_ROOT / cfg['arm']
    w.validate_config(out, cfg)
    assert sdk.init_calls == []
    assert not list(out.glob('wandb.json'))
    assert not list(out.glob('wandb_starting.json'))


def test_production_control_rejects_unit_weight_before_init(tmp_path, monkeypatch, sdk):
    make_direct_roots(tmp_path, monkeypatch, arms=('supervised_control',))
    cfg = production_cfg('supervised_control')
    cfg['consistency_max_weight'] = 1.0
    out = w.OUTPUT_ROOT / cfg['arm']
    with pytest.raises(ValueError, match='consistency_max_weight'):
        w.PrivateSink(out, cfg)
    assert sdk.init_calls == []


def test_production_mean_teacher_rejects_zero_weight_before_init(production, sdk):
    out, cfg = production
    cfg['consistency_max_weight'] = 0.0
    with pytest.raises(ValueError, match='consistency_max_weight'):
        w.PrivateSink(out, cfg)
    assert sdk.init_calls == []


def test_production_mean_teacher_unit_weight_still_accepted(production, sdk):
    out, cfg = production
    assert cfg['arm'] == 'mean_teacher'
    assert cfg['consistency_max_weight'] == 1.0
    w.validate_config(out, cfg)
    assert sdk.init_calls == []


@pytest.mark.parametrize('key,value', [
    ('execution', 'arbitrary'), ('arm', 'kuba'), ('lr', 0.1), ('pretrained', True),
    ('initialization_sha256', 'wrong'), ('enforce_production_identity', False),
    ('enforce_production_counts', False), ('epochs', 13), ('threshold', float('nan')),
    ('noise_std', 0.5), ('bn_mode', 'wrong'), ('primary_endpoint', 'teacher'),
    ('weight_decay', 0.0), ('batch_size', 8), ('steps_per_epoch', 10), ('seed', 7),
    ('consistency_ramp_epochs', 1), ('confidence', 0.9), ('ema_decay', 0.9),
    ('model_channels', [16, 32, 64, 128])])
def test_config_changes_fail_before_init(production, sdk, key, value):
    out, cfg = production
    cfg[key] = value
    with pytest.raises(ValueError):
        w.PrivateSink(out, cfg)
    assert not sdk.init_calls


@pytest.mark.parametrize('kind', ['overlap', 'unsafe', 'count', 'complete', 'alias'])
def test_root_split_completion_guards(production, sdk, kind):
    out, cfg = production
    if kind == 'overlap': cfg['unused_training_ids'][0] = cfg['train_ids'][0]
    if kind == 'unsafe': cfg['validation_ids'][0] = '../val'
    if kind == 'count': cfg['test_not_loaded'].pop()
    if kind == 'complete': write(out / 'COMPLETE.json', {})
    if kind == 'alias':
        alias = out.parent / 'alias'
        alias.symlink_to(out, target_is_directory=True)
        out = alias
    with pytest.raises(ValueError): w.PrivateSink(out, cfg)
    assert not sdk.init_calls


def test_public_project_never_creates_run(production, sdk):
    sdk.access = 'PUBLIC'
    with pytest.raises(ValueError, match='PRIVATE'): w.PrivateSink(*production)
    assert not sdk.init_calls


def test_full_two_phase_export_and_allowlist(production, sdk):
    out, cfg = production
    payload = exports(out, cfg)
    write(out / 'unrelated_private.json', {'never': 'upload'})
    sink = w.PrivateSink(out, cfg)
    sink.log({'epoch': 1, 'val/dice': .1})
    sink.finish(out, *payload)
    assert sdk.init_calls[0]['entity'] == w.ENTITY
    assert sdk.init_calls[0]['project'] == w.PROJECT
    assert sdk.init_calls[0]['settings']['base_url'] == w.BASE
    assert len(sdk.images) == 72
    tables = {k: v for row in sdk.run.logs for k, v in row.items() if k.startswith('qualitative/')}
    assert set(tables) == {f'qualitative/{p}_all_validation_slices' for p in ('best', 'final')}
    assert all(len(t.data) == 36 and t.columns == w.COLUMNS for t in tables.values())
    assert sdk.run.summary['final/caution'] == 'Voxel proxy, not clinical size.'
    assert sdk.run.summary['artifact_acceptance'] == 'pending independent full audit'
    assert {name for _, name in sdk.run.artifacts[0].files} == set(w.METADATA_FILES)
    assert sdk.run.finishes == [{}]
    sink.fail()
    assert sdk.run.finishes == [{}]
    with pytest.raises(ValueError): sink.finish(out, *payload)


@pytest.mark.parametrize('kind', [
    'missing_final', 'missing_history', 'nan_metric', 'string_metric', 'wrong_phase',
    'bad_count', 'path_traversal', 'symlink', 'wrong_patient', 'missing_patient',
    'slice_gap', 'wrong_dice', 'changed_config', 'changed_summary'])
def test_exports_fail_before_any_image(production, sdk, kind):
    out, cfg = production
    payload = exports(out, cfg)
    path = out / 'qualitative_final.json'
    manifest = w.read(path)
    if kind == 'missing_final': path.unlink()
    elif kind == 'missing_history': (out / 'history.json').unlink()
    elif kind in ('nan_metric', 'string_metric', 'wrong_phase'):
        report = w.read(out / 'final_metrics.json')
        if kind == 'wrong_phase': report['phase'] = 'test'
        else: report['summary']['val/patient_dice'] = float('nan') if kind == 'nan_metric' else 'bad'
        write(out / 'final_metrics.json', report)
    elif kind == 'changed_config': write(out / 'config.json', {})
    elif kind == 'changed_summary': write(out / 'TRAINING_COMPLETE.json', {})
    else:
        row = manifest['rows'][0]
        if kind == 'bad_count': row['tp'] = -1
        if kind == 'path_traversal': row['image'] = '../outside.jpg'
        if kind == 'symlink':
            target = out / row['image']
            external = out.parent / 'outside.jpg'
            external.write_bytes(b'never upload')
            target.unlink(); target.symlink_to(external)
        if kind == 'wrong_patient': row['patient'] = cfg['test_not_loaded'][0]
        if kind == 'missing_patient': manifest['rows'].pop()
        if kind == 'slice_gap': row['slice'] = 2
        if kind == 'wrong_dice': row['slice_dice'] = .9
        write(path, manifest)
    sink = w.PrivateSink(out, cfg)
    with pytest.raises((ValueError, FileNotFoundError)):
        sink.finish(out, *payload)
    assert not sdk.images and not sdk.run.logs and not sdk.run.artifacts
    sink.fail()
    assert sdk.run.finishes == [{'exit_code': 1}]


def test_privacy_change_blocks_image_transfer(production, sdk):
    out, cfg = production
    payload = exports(out, cfg)
    sink = w.PrivateSink(out, cfg)
    sdk.flip_after_image = True
    with pytest.raises(ValueError, match='PRIVATE'): sink.finish(out, *payload)
    assert not sdk.run.logs and not sdk.run.artifacts


def test_ambiguous_start_never_creates_duplicate(production, sdk):
    out, cfg = production
    write(out / 'wandb_starting.json', {})
    with pytest.raises(ValueError, match='Ambiguous'): w.PrivateSink(out, cfg)
    assert not sdk.init_calls


def test_valid_receipt_requires_same_run_and_config(production, sdk):
    out, cfg = production
    w.PrivateSink(out, cfg)
    w.PrivateSink(out, cfg)
    assert sdk.init_calls[-1]['id'] == 'mock_run'
    assert sdk.init_calls[-1]['resume'] == 'must'
    saved = w.read(out / 'wandb.json'); saved['entity'] = 'other'
    write(out / 'wandb.json', saved)
    with pytest.raises(ValueError, match='receipt'): w.PrivateSink(out, cfg)
    assert len(sdk.init_calls) == 2


def test_setup_failure_closes_started_run(production, sdk, monkeypatch):
    def fail(*a, **kw): raise RuntimeError('mock metric definition failed')
    monkeypatch.setattr(sdk.run, 'define_metric', fail)
    with pytest.raises(RuntimeError): w.PrivateSink(*production)
    assert sdk.run.finishes == [{'exit_code': 1}]
    assert (production[0] / 'wandb_starting.json').exists()
    with pytest.raises(ValueError, match='Ambiguous'): w.PrivateSink(*production)
    assert len(sdk.init_calls) == 1


def test_nonfinite_log_rejected(production, sdk):
    sink = w.PrivateSink(*production)
    with pytest.raises(ValueError): sink.log({'val/dice': float('inf')})
    assert not sdk.run.logs


def test_real_cpu_runner_exports_through_mocked_sink(tmp_path, monkeypatch, sdk):
    # The strict PRODUCTION validator is independently exercised above. This
    # test-only monkeypatch allows a tiny synthetic real-loop fixture, never a
    # production API flag or relaxation in source.
    monkeypatch.setattr(w, 'validate_config', lambda out, cfg: Path(out).resolve())
    monkeypatch.setattr(w, 'verify_own_arm_output', lambda out, arm: Path(out).resolve())
    torch.manual_seed(0)
    initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    def case(pid):
        image = torch.randn(2, 16, 16)
        labels = torch.zeros(2, 16, 16, dtype=torch.uint8)
        labels[:, 5:10, 6:11] = 3
        return {'id': pid, 'image': image, 'labels': labels, 'myoma': labels == 3,
                'voxel_ml': .01}
    train, val = [case('train')], [case('val')]
    unused = [{'id': 'unused', 'image': torch.randn(2, 16, 16)}]
    cfg = {**r.PRODUCTION_DEFAULTS, 'arm': 'mean_teacher', 'train_ids': ['train'],
           'validation_ids': ['val'], 'unused_training_ids': ['unused'],
           'test_not_loaded': ['test'], 'model_channels': [2, 4], 'epochs': 2,
           'steps_per_epoch': 2, 'batch_size': 2,
           'initialization_sha256': r.parameter_digest(initial)}
    out = tmp_path / 'actual'
    result = r.train_arm(train, val, unused, initial, out, cfg, sink_factory=w.PrivateSink)
    assert result['completed_updates'] == 4 and (out / 'COMPLETE.json').is_file()
    assert len(sdk.images) == 4 and len(sdk.run.artifacts) == 1
    assert sdk.run.summary['final/patient_dice'] >= 0
    assert sdk.run.summary['final/caution']
    assert sdk.run.finishes == [{}]
    # Mock SDK logging consumes all three RNG families. The actual runner must
    # isolate that consumption so instrumentation cannot change learning.
    plain = tmp_path / 'plain'
    r.train_arm(train, val, unused, initial, plain, cfg, sink_factory=r.NullSink)
    logged = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    unlogged = torch.load(plain / 'last.pt', map_location='cpu', weights_only=False)
    assert r.parameter_digest(logged['student']) == r.parameter_digest(unlogged['student'])
    assert r.parameter_digest(logged['teacher']) == r.parameter_digest(unlogged['teacher'])
    for file in (out / 'streams').glob('*.json'):
        assert file.read_bytes() == (plain / 'streams' / file.name).read_bytes()


@pytest.mark.parametrize('arm,form', [
    ('mean_teacher', 'logical'),
    ('mean_teacher', 'canonical'),
    ('supervised_control', 'logical'),
    ('supervised_control', 'canonical'),
])
def test_mounted_own_volume_accepts_logical_or_canonical_arm(mounted, sdk, arm, form):
    out_logical, out_canonical = mounted
    cfg = production_cfg(arm)
    out = (out_logical if form == 'logical' else out_canonical) / arm
    canonical = w.validate_config(out, cfg)
    assert canonical == (out_canonical / arm).resolve()
    assert sdk.init_calls == [] and sdk.queries == []


@pytest.mark.parametrize('arm', ['mean_teacher', 'supervised_control'])
def test_mounted_sink_finish_exports_through_allowed_mount(mounted, sdk, arm):
    out_logical, out_canonical = mounted
    cfg = production_cfg(arm)
    logical = out_logical / arm
    payload = exports(logical, cfg)
    sink = w.PrivateSink(logical, cfg)
    assert sink.out == (out_canonical / arm).resolve()
    sink.log({'epoch': 1, 'val/dice': .1})
    sink.finish(logical, *payload)
    assert sdk.init_calls and sdk.images and sdk.run.artifacts
    assert sdk.init_calls[0]['dir'] == str(sink.out)
    # Finishing again via the canonical path identity must still see a closed sink.
    with pytest.raises(ValueError, match='Wrong/closed'):
        sink.finish(out_canonical / arm, *payload)


def test_mounted_rejects_wrong_logical_path_before_query(mounted, sdk, tmp_path):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    wrong = tmp_path / 'other_runs' / w.OUTPUT_RELATIVE / 'mean_teacher'
    wrong.mkdir(parents=True)
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(wrong, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_wrong_volume_before_query(tmp_path, monkeypatch, sdk):
    other = (tmp_path / '__modal' / 'volumes' / 'vo-WRONGVOLUME000000000000').resolve()
    other.mkdir(parents=True)
    (other / w.OUTPUT_RELATIVE / 'mean_teacher').mkdir(parents=True)
    logical_runs = tmp_path / 'runs'
    logical_runs.symlink_to(other, target_is_directory=True)
    # Keep approved canonical as the reviewed own volume (missing/mismatched).
    approved = (tmp_path / '__modal' / 'volumes' / w.APPROVED_OWN_VOLUME_ID).resolve()
    approved.mkdir(parents=True)
    (approved / w.OUTPUT_RELATIVE / 'mean_teacher').mkdir(parents=True)
    bind_synthetic_roots(monkeypatch, logical_runs, approved)
    cfg = production_cfg('mean_teacher')
    with pytest.raises(ValueError, match='approved canonical'):
        w.PrivateSink(w.OUTPUT_ROOT / 'mean_teacher', cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_alias_into_valid_arm_before_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    alias = out_logical / 'alias_arm'
    alias.symlink_to(out_canonical / 'mean_teacher', target_is_directory=True)
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(alias, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_intermediate_child_symlink_before_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    results = out_canonical
    real_arm = results / 'mean_teacher'
    decoy = results / 'decoy_arm'
    decoy.mkdir()
    # Replace arm directory with a symlink to another in-volume directory.
    real_arm.rename(results / 'mean_teacher_real')
    real_arm.symlink_to(results / 'mean_teacher_real', target_is_directory=True)
    with pytest.raises(ValueError, match='symlink'):
        w.PrivateSink(out_logical / 'mean_teacher', cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_other_execution_before_query(mounted, sdk, tmp_path):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    other_exec = w.APPROVED_CANONICAL_RUNS_ROOT / w.CAMPAIGN / 'other_execution_v1' / 'results' / 'mean_teacher'
    other_exec.mkdir(parents=True)
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(other_exec, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_missing_runs_root_before_query(tmp_path, monkeypatch, sdk):
    volume = (tmp_path / '__modal' / 'volumes' / w.APPROVED_OWN_VOLUME_ID).resolve()
    (volume / w.OUTPUT_RELATIVE / 'mean_teacher').mkdir(parents=True)
    missing_logical = tmp_path / 'runs_missing'
    bind_synthetic_roots(monkeypatch, missing_logical, volume)
    cfg = production_cfg('mean_teacher')
    # Create only the canonical arm; logical path object equals OUTPUT_ROOT/arm but
    # the reviewed logical root itself is absent.
    with pytest.raises(ValueError):
        w.PrivateSink(w.CANONICAL_OUTPUT_ROOT / 'mean_teacher', cfg)
    assert not sdk.init_calls and not sdk.queries


def test_mounted_rejects_path_traversal_form_before_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    traversal = out_logical / 'mean_teacher' / '..' / 'mean_teacher'
    with pytest.raises(ValueError, match='Canonical own output root'):
        w.PrivateSink(traversal, cfg)
    assert not sdk.init_calls and not sdk.queries


def test_reviewed_volume_constants_match_native_detail_evidence():
    import hashlib
    import json
    review = Path('campaigns/elva_20261127/run_outputs/remote/native_detail_v1/review.json')
    raw = review.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == w.REVIEWED_NATIVE_DETAIL_REVIEW_SHA256
    canonical_cache = json.loads(raw)['canonical_cache']
    assert canonical_cache.startswith(
        f'/__modal/volumes/{w.APPROVED_OWN_VOLUME_ID}/')
    assert w.APPROVED_OWN_VOLUME_ID == 'vo-8YwJhQf3TIVnwSXuB37IAH'
    assert w.OUTPUT_RELATIVE == Path('elva_campaign_20261127') / 'mean_teacher_v1' / 'results'
    assert w.OUTPUT_ROOT == Path('/runs') / w.OUTPUT_RELATIVE
    assert w.CANONICAL_OUTPUT_ROOT == (
        Path('/__modal/volumes') / w.APPROVED_OWN_VOLUME_ID / w.OUTPUT_RELATIVE)


def test_finish_refuses_unreviewed_alias_before_any_new_query(mounted, sdk):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    out = out_logical / cfg['arm']
    payload = exports(out, cfg)
    sink = w.PrivateSink(out, cfg)
    alias = out_logical.parent.parent / 'unreviewed_arm_alias'
    alias.symlink_to(out_canonical / cfg['arm'], target_is_directory=True)
    queries = len(sdk.queries)
    with pytest.raises(ValueError):
        sink.finish(alias, *payload)
    assert len(sdk.queries) == queries and not sdk.images


def test_finish_canonical_form_rechecks_logical_mount(mounted, sdk, tmp_path):
    out_logical, out_canonical = mounted
    cfg = production_cfg('mean_teacher')
    out = out_canonical / cfg['arm']
    payload = exports(out, cfg)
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
    """Incoherent OUTPUT_ROOT-only monkeypatch must fail closed even if approved volume is absent."""
    monkeypatch.setattr(w, 'OUTPUT_ROOT', tmp_path / 'results')
    (tmp_path / 'results' / 'mean_teacher').mkdir(parents=True)
    cfg = production_cfg('mean_teacher')
    with pytest.raises(ValueError, match='Incoherent output root constants'):
        w.PrivateSink(w.OUTPUT_ROOT / 'mean_teacher', cfg)
    assert not sdk.init_calls and not sdk.queries
    assert not any(tmp_path.rglob('wandb_starting.json'))
    assert not any(tmp_path.rglob('wandb.json'))

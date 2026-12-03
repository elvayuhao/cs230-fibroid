"""Main-owned artifact-corruption regressions. Synthetic inputs only.

Independent fixture, not Cursor's leased tests. These tests do not approve a
production run, access real images, or open any remote service.
"""
import copy
import json

import pytest
import torch

from campaigns.elva_20261127 import audit_dropout as a
from campaigns.elva_20261127 import dropout_runner as d
from fibroid import paired_continuation as p
from fibroid.model import UNet


@pytest.fixture
def tiny(tmp_path):
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        initial = copy.deepcopy(UNet(1, channels=(2, 4)).state_dict())
    def case(pid, seed):
        image = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(seed))
        labels = torch.zeros(2, 16, 16, dtype=torch.uint8)
        labels[:, 4:10, 6:12] = 3
        return dict(id=pid, image=image, labels=labels, myoma=labels == 3, voxel_ml=.01)
    train, val = [case('tr', 1)], [case('va', 2)]
    split = dict(train=['tr'], validation=['va'], test_not_loaded=['unopened'])
    w0 = tmp_path / 'synthetic_w0.pt'
    torch.save({'model': initial}, w0)
    base = p.make_config('control', split, {'inventory_sha256': 'synthetic'}, w0,
                         epochs=2, batch_size=2, steps=2, channels=(2, 4),
                         source_commit='synthetic')
    overrides = dict(initialization_sha256=d.parameter_digest(initial), matched_dropout_seed=0)
    cfgs = {arm: d.build_dropout_config(base, arm=arm, fixture_mode='synthetic',
                                        synthetic_overrides=overrides)
            for arm in ('control', 'ordinary_dropout')}
    streams = d.build_parent_streams_from_cases(train, cfgs['control'])
    root = tmp_path / 'study'
    d.run_dropout_pair(root, train_cases=train, val_cases=val, parent_control_config=base,
                       parent_streams=streams, split=split, fixture_mode='synthetic',
                       synthetic_overrides=overrides, w0_state=initial)
    expected = dict(fixture_mode='synthetic', production_status=False,
                    control_config=cfgs['control'], ordinary_dropout_config=cfgs['ordinary_dropout'],
                    parent_streams=streams, split=split, initial_state=initial,
                    initialization_sha256=d.parameter_digest(initial))
    return root, expected, train, val


def audit(tiny):
    root, expected, train, val = tiny
    return a.audit_dropout_study(root, expected=expected, train_cases=train, val_cases=val)


def change_json(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


def test_actual_outputs_pass_and_audit_is_read_only(tiny):
    root = tiny[0]
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    result = audit(tiny)
    after = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert before == after
    assert result['optimizer_updates_performed_by_auditor'] == 0
    assert result['launch_approval'] is False


@pytest.mark.parametrize('name', ['epoch_zero.json', 'epoch_01.json', 'best_metrics.json', 'final_metrics.json'])
@pytest.mark.parametrize('metric', ['val/false_positives_per_patient', 'val/lesion_recall',
                                  'val/mean_foreground_fraction_pred'])
def test_aggregate_corruption_cannot_hide_behind_correct_patient_dice(tiny, name, metric):
    # The immutable exporter uses best/* for best, val/* for epoch0/epochs/final.
    if name == 'best_metrics.json':
        metric = metric.replace('val/', 'best/', 1)
    change_json(tiny[0] / 'control' / name,
                lambda data: data['summary'].__setitem__(metric, 123.0))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


@pytest.mark.parametrize('key,value', [('test_files_opened', 1), ('test_pixels_loaded', 1),
                                     ('w0_parameter_digest', 'wrong'), ('batches', 1)])
def test_preflight_evidence_must_be_reconciled_not_only_present(tiny, key, value):
    change_json(tiny[0] / 'control' / 'preflight_binding.json',
                lambda data: data.__setitem__(key, value))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


@pytest.mark.parametrize('key,value', [('config_sha256', 'wrong'), ('w0_parameter_digest', 'wrong'),
                                     ('qualitative_slices', 999), ('primary_endpoint', 'best')])
def test_completion_identity_must_match_actual_artifacts(tiny, key, value):
    for name in ['COMPLETE.json', 'TRAINING_COMPLETE.json']:
        change_json(tiny[0] / 'control' / name, lambda data: data.__setitem__(key, value))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


@pytest.mark.parametrize('mutation', ['duplicate_image', 'wrong_phase', 'slice_dice'])
def test_qualitative_manifest_identity_and_slice_metrics(tiny, mutation):
    def edit(data):
        if mutation == 'duplicate_image': data['rows'][1]['image'] = data['rows'][0]['image']
        elif mutation == 'wrong_phase': data['phase'] = 'best'
        else: data['rows'][0]['slice_dice'] = .999
    change_json(tiny[0] / 'control' / 'qualitative_final.json', edit)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


def test_extra_unbound_execution_source_is_not_merely_inventory_hashed(tiny):
    (tiny[0] / 'unreviewed_training.py').write_text('# synthetic unexpected source artifact\n')
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


def test_cuda_rng_equality_compares_tensor_values_not_list_truthiness():
    # GPU-free regression for the CUDA-state list comparison used on the cloud.
    before = a.capture_full_rng()
    before['cuda'] = [torch.arange(8, dtype=torch.uint8)]
    after = copy.deepcopy(before)
    a.assert_rng_equal(before, after)
    after['cuda'][0][3] = 99
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        a.assert_rng_equal(before, after)


@pytest.mark.parametrize('key', ['val/lesion_recall', 'val/false_positives_per_patient',
                               'val/loss_patient_mean', 'best/val_dice'])
def test_logged_history_matches_epoch_report_and_running_best(tiny, key):
    change_json(tiny[0] / 'control' / 'history.json',
                lambda rows: rows[0].__setitem__(key, 12.0))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


@pytest.mark.parametrize('phase,prefix', [('best', 'best'), ('final', 'val')])
def test_phase_validation_loss_recomputed_from_saved_probabilities(tiny, phase, prefix):
    change_json(tiny[0] / 'control' / f'{phase}_metrics.json',
                lambda data: data['summary'].__setitem__(f'{prefix}/loss_patient_mean', 12.0))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        audit(tiny)


def test_actual_input_replay_is_streamed_not_full_epoch_materialized(tiny, monkeypatch):
    original_batches, original_masks = a.p.batches, a.verify_batch_masks
    checked = {'masks': 0}
    def batches(*args, **kwargs):
        at_start = checked['masks']
        for index, value in enumerate(original_batches(*args, **kwargs)):
            assert checked['masks'] >= at_start + index, 'Full epoch tensors materialized before audit'
            yield value
    def masks(*args, **kwargs):
        result = original_masks(*args, **kwargs)
        checked['masks'] += 1
        return result
    monkeypatch.setattr(a.p, 'batches', batches)
    monkeypatch.setattr(a, 'verify_batch_masks', masks)
    audit(tiny)
    assert checked['masks'] == 8


@pytest.mark.parametrize('manifest', [
    {}, {'audit.py': 'not-a-digest'}, {'../outside.py': 'a' * 64},
    {'/absolute/source.py': 'a' * 64}, {'audit.py': None},
    {'audit.py': 'g' * 64}, {'': 'a' * 64}, {'audit.py': 'a' * 63},
])
def test_production_source_manifest_cannot_be_empty_or_malformed(tiny, manifest):
    # Validate structure only, never invoke the actual production loader.
    expected = copy.deepcopy(tiny[1])
    expected.update(fixture_mode='production', production_status=False,
                    w0_path='synthetic_missing_w0.pt', parent_binding_root='synthetic_parent',
                    cache_root='synthetic_cache', legacy_source_sha256=a.LEGACY_SOURCE_SHA256,
                    reviewed_execution_sources={'campaigns/example.py': 'a' * 64})
    for key in ['control_config', 'ordinary_dropout_config']:
        expected[key].update(a.PRODUCTION_FIXED)
        expected[key]['fixture_mode'] = 'production'
    # Positive control prevents a wrong earlier protocol guard hiding the defect.
    assert a.validate_expected(expected) == 'production'
    expected['reviewed_execution_sources'] = manifest
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        a.validate_expected(expected)


def test_production_completion_endpoint_matches_frozen_runner_builder(tiny):
    # Production uses final_epoch_12, whereas tiny fixtures use final. Exercise
    # the real builder contract without decoding any actual production data.
    root, expected, _, _ = tiny
    parent_cfg = copy.deepcopy(expected['control_config'])
    parent_cfg.update(d.PRODUCTION_FIXED)
    cfg = d.build_dropout_config(parent_cfg, arm='control', fixture_mode='production')
    assert cfg['primary_endpoint'] == 'final_epoch_12'
    done = json.loads((root/'control/COMPLETE.json').read_text())
    done.update(primary_endpoint=cfg['primary_endpoint'], config_sha256=p.json_sha(cfg))
    digest = done['w0_parameter_digest']
    a.audit_completion_identity(done, cfg, digest, done['qualitative_slices'], 'control')
    done['primary_endpoint'] = 'best'
    with pytest.raises(ValueError):
        a.audit_completion_identity(done, cfg, digest, done['qualitative_slices'], 'control')

"""Synthetic local guards for the pure Dropout production worker.

Monkeypatches known mount/pipeline/contract boundaries only. Not cloud
resource proof and not launch approval. Current actual200 history is copied only into synthetic fixtures.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path

import pytest
import torch

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import budget_v4
from campaigns.elva_20261127 import dropout_production_contract_v2 as contract
from campaigns.elva_20261127 import dropout_production_worker_v2 as w
from campaigns.elva_20261127 import dropout_runner_v2 as runner
from tests.test_dropout_production_contract_v2 import fitting_ledger, review as contract_review
from tests.test_dropout_packaging_contract_v2 import stage_tree


REPO = Path(__file__).resolve().parents[1]


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic_ledger():
    """Trusted v3 history + exact sole open production reservation."""
    item = fitting_ledger()
    item['reservations'].append({
        'job': contract.JOB,
        'open': True,
        'reserved_usd': contract.RESERVE,
        'timeout_s': contract.TIMEOUT + contract.STARTUP,
    })
    return budget_v4.refresh(item)


def fake_pipeline_return(study):
    study = Path(study)
    study.mkdir(parents=True, exist_ok=True)
    results = study.parent / 'results'
    for arm in runner.ARMS:
        (results / arm).mkdir(parents=True, exist_ok=True)
    arm_results = {}
    for arm in runner.ARMS:
        arm_results[arm] = {
            'streams': {'checked_batches': contract.UPDATES_PER_ARM,
                        'checked_mask_batches': contract.UPDATES_PER_ARM,
                        'stream_sha256': '1' * 64},
            'phases': {
                'best': {
                    'volumes': w.PRODUCTION_VOLUMES,
                    'montages': w.PRODUCTION_MONTAGES,
                    'mean_dice': 0.1,
                    'dropout_active_during_eval': False,
                },
                'final': {
                    'volumes': w.PRODUCTION_VOLUMES,
                    'montages': w.PRODUCTION_MONTAGES,
                    'mean_dice': 0.1,
                    'dropout_active_during_eval': False,
                },
            },
            'complete': {'initial_w0_dice': 0.05},
        }
    complete = {
        'status': 'ordinary_dropout_pipeline_executed_and_audited_local_preparation',
        'execution': runner.EXECUTION,
        'fixture_mode': 'production',
        'study_root': str(study),
        'results_root': str(results),
        'pair': {'launch_approval': False, 'acceptance_marker': False},
        'audit': {
            'status': 'dropout_artifacts_checked_local_preparation',
            'execution': runner.EXECUTION,
            'fixture_mode': 'production',
            'arms': list(runner.ARMS),
            'arm_results': arm_results,
            'optimizer_updates_performed_by_auditor': 0,
            'test_pixels_loaded': 0,
            'acceptance_marker_written': False,
            'launch_approval': False,
        },
        'network': {
            'pipeline_module_opens_sockets': False,
            'injected_sink_may_network': True,
            'note': 'BoundedPrivateSink may perform private W&B I/O',
        },
        'acceptance_marker': False,
        'launch_approval': False,
    }
    complete['runtime_gate'] = {'packet': {'execution': contract.NAME, 'job': contract.JOB,
        'evidence_phase': 'BEFORE_GUARD_AND_CONSUMER',
        'field_differences': {'environment': [], 'compute': []},
        'failure': None, 'failed_v1_values_reconstructed': False}, 'receipt': {}}
    item = study.parent.stat()
    complete['execution_directory_identity'] = [item.st_dev, item.st_ino]
    (study / 'PIPELINE_COMPLETE.json').write_text(json.dumps(complete))
    return complete


def make_review(source_files):
    review = contract_review()
    review['source_files'] = source_files
    review['packaging_helper_sha256'] = sha_file(Path(w.packaging.__file__))
    review['packaging_source_files'] = w.packaging.build_packaging_source_files(
        source_files, packaging_helper_sha256=review['packaging_helper_sha256'])
    return review


@pytest.fixture
def harness(tmp_path, monkeypatch):
    own_vol = (tmp_path / 'own_volume').resolve()
    own_vol.mkdir()
    runs = tmp_path / 'runs'
    runs.symlink_to(own_vol, target_is_directory=True)
    source, inventory, full = stage_tree(tmp_path / 'opt_elva')
    monkeypatch.setattr(w, 'ROOT', own_vol / contract.CAMPAIGN)
    monkeypatch.setattr(w, 'OWN', own_vol / contract.CAMPAIGN / contract.NAME)
    monkeypatch.setattr(w, 'STUDY', own_vol / contract.CAMPAIGN / contract.NAME / 'study')
    monkeypatch.setattr(
        w, 'FIXED_REVIEW',
        own_vol / contract.CAMPAIGN / contract.NAME / 'review.json')
    monkeypatch.setattr(w, 'RESULTS', own_vol / contract.CAMPAIGN / contract.NAME / 'results')
    monkeypatch.setattr(w.pipe, 'EXECUTION_ROOT', w.OWN)
    monkeypatch.setattr(w.pipe, 'STUDY_ROOT', w.STUDY)
    monkeypatch.setattr(w.pipe, 'RESULTS_ROOT', w.RESULTS)
    monkeypatch.setattr(w.gate, 'EVIDENCE_ROOT', w.OWN / 'runtime_gate')
    monkeypatch.setattr(w.pipe, '_check_runtime_binding', lambda expected: None)
    monkeypatch.setattr(w.env, 'require_pinned_remote_cpu', lambda: None)
    monkeypatch.setattr(w.packaging, 'verify_loaded_modules', lambda *a: None)
    monkeypatch.setattr(contract, 'SOURCE', source)
    monkeypatch.setattr(contract, 'CANONICAL_RUNS', own_vol)
    monkeypatch.setattr(w.data, 'CANONICAL_RUNS', own_vol)
    monkeypatch.setattr(w.data, 'LOGICAL_RUNS', runs)

    own = own_vol / contract.CAMPAIGN / contract.NAME
    own.mkdir(parents=True)
    # Synthetic canonical path; the separate /runs symlink is NOT accepted.
    review = make_review(inventory)
    review_path = w.FIXED_REVIEW
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(json.dumps(review))
    expected = sha_file(review_path)

    ledger_path = own_vol / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json'
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(synthetic_ledger()))

    # Mount/prior/source guards: patch known boundaries for synthetic local tests.
    monkeypatch.setattr(w, 'resolve_runs_child', lambda rel: (
        own_vol.joinpath(*Path(rel).parts)))
    monkeypatch.setattr(contract, 'verify_source_files',
                        lambda root, item: dict(item['source_files']))
    monkeypatch.setattr(contract, 'check_prior', lambda root: {
        'smoke_complete_sha256': contract.SMOKE_COMPLETE_SHA,
        'smoke_supervisor_sha256': contract.SMOKE_SUPERVISOR_SHA,
        'native_audit_sha256': contract.NATIVE_AUDIT_SHA,
        'staged_resource_evidence_root': contract.STAGED_EVIDENCE_ROOT,
        'smoke_weights_reused': False, 'writes': False, 'launch_approval': False,
    })
    monkeypatch.setattr(w.data, 'verified_roots', lambda: {'proof': True})
    monkeypatch.setattr(w.parent, 'SOURCE', review['training_source_sha256'])
    monkeypatch.setattr(w.p, 'source_digest', lambda: review['training_source_sha256'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    calls = {'pipeline': 0, 'logger': 0, 'optimizer': 0}

    def fake_pipeline(study_root, **kwargs):
        calls['pipeline'] += 1
        assert kwargs['reviewed_execution_sources'] == review['packaging_source_files']
        assert kwargs['source_root'] == source
        assert kwargs.get('sink_factory') is None
        assert str(kwargs['device']).startswith('cuda')
        assert Path(study_root) == w.STUDY
        return fake_pipeline_return(study_root)

    monkeypatch.setattr(w.pipe, 'run_production_pipeline', fake_pipeline)
    return {
        'own_vol': own_vol, 'runs': runs, 'source': source, 'own': own,
        'review': review, 'review_path': review_path, 'expected': expected,
        'calls': calls, 'inventory': inventory,
    }


def test_import_has_no_modal_side_effects():
    source = Path(w.__file__).read_text()
    assert 'import modal' not in source and 'from modal' not in source
    assert 'import wandb' not in source and 'from wandb' not in source
    reloaded = importlib.reload(w)
    assert reloaded.OWN.name == 'ordinary_dropout_v2'
    assert reloaded.STUDY_NAME == 'study'
    assert not hasattr(reloaded, 'app')


def test_cli_only_review_and_expected_hash():
    with pytest.raises(SystemExit):
        w.main([])
    with pytest.raises(SystemExit):
        w.main(['--review', 'x'])


def test_happy_path_calls_pipeline_under_own_study(harness):
    pending = w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert harness['calls']['pipeline'] == 1
    assert pending['launch_approval'] is False
    assert pending['supervisor_acceptance'] is False
    assert pending['study_relative'].endswith('/ordinary_dropout_v2/study')
    assert (harness['own'] / w.COMPLETE_NAME).is_file()
    assert (harness['own'] / 'study' / 'PIPELINE_COMPLETE.json').is_file()
    assert not (harness['own'] / w.FAILED_NAME).exists()
    body = json.loads((harness['own'] / w.COMPLETE_NAME).read_text())
    assert body['pipeline']['audit']['optimizer_updates_performed_by_auditor'] == 0
    assert body['network']['default_production_sink_may_network'] is True
    assert body['network'] is not False
    assert body['open_reservation']['job'] == contract.JOB
    for arm in runner.ARMS:
        streams = body['pipeline']['audit']['arm_results'][arm]['streams']
        assert streams['checked_batches'] == 3492
        assert streams['checked_mask_batches'] == 3492
        for phase in ('best', 'final'):
            info = body['pipeline']['audit']['arm_results'][arm]['phases'][phase]
            assert info['volumes'] == 36 and info['montages'] == 824
            assert info['dropout_active_during_eval'] is False
            assert 'n_patients' not in info and 'n_slices' not in info


def test_guards_run_before_pipeline(harness, monkeypatch):
    order = []

    def prior(root):
        order.append('prior')
        return {
            'smoke_complete_sha256': contract.SMOKE_COMPLETE_SHA,
            'smoke_supervisor_sha256': contract.SMOKE_SUPERVISOR_SHA,
            'native_audit_sha256': contract.NATIVE_AUDIT_SHA,
            'staged_resource_evidence_root': contract.STAGED_EVIDENCE_ROOT,
            'smoke_weights_reused': False, 'writes': False, 'launch_approval': False,
        }

    def sources(root, item):
        order.append('sources')
        return dict(item['source_files'])

    def open_res(ledger):
        order.append('reservation')

    def pipeline(study_root, **kwargs):
        order.append('pipeline')
        return fake_pipeline_return(study_root)

    monkeypatch.setattr(contract, 'check_prior', prior)
    monkeypatch.setattr(contract, 'verify_source_files', sources)
    monkeypatch.setattr(contract, 'check_open_reservation', open_res)
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert order.index('sources') < order.index('pipeline')
    assert order.index('prior') < order.index('pipeline')
    assert order.index('reservation') < order.index('pipeline')


def test_cpu_device_refused(harness):
    with pytest.raises(ValueError, match='CUDA|masquerade'):
        w.worker(harness['review_path'], harness['expected'], device='cpu')
    assert harness['calls']['pipeline'] == 0


def test_cuda_unavailable_refused(harness, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert harness['calls']['pipeline'] == 0


@pytest.mark.parametrize('kind', ['directory', 'file', 'dangling_symlink'])
def test_existing_study_identity_refused(harness, kind):
    study = harness['own'] / 'study'
    if kind == 'directory':
        study.mkdir()
    elif kind == 'file':
        study.write_text('prior')
    else:
        study.symlink_to(harness['own'] / 'missing')
    with pytest.raises(ValueError, match='study|identity'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert harness['calls']['pipeline'] == 0
    assert study.exists() or study.is_symlink()


@pytest.mark.parametrize('name', [w.STARTED_NAME, w.FAILED_NAME, w.COMPLETE_NAME])
def test_existing_worker_markers_refused(harness, name):
    (harness['own'] / name).write_text('{}')
    with pytest.raises(ValueError, match='identity|refused'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert harness['calls']['pipeline'] == 0


def test_review_hash_mismatch_refused(harness):
    with pytest.raises(ValueError, match='bound SHA'):
        w.worker(harness['review_path'], '0' * 64, device='cuda')
    assert harness['calls']['pipeline'] == 0


def test_wrong_review_path_refused(harness, tmp_path):
    other = tmp_path / 'other_review.json'
    other.write_text(harness['review_path'].read_text())
    with pytest.raises(ValueError, match='Fixed canonical|review path'):
        w.worker(other, sha_file(other), device='cuda')


def test_staged_evidence_absence_fails_before_pipeline(harness, monkeypatch):
    def missing(root):
        raise ValueError('Prior accepted evidence changed: staged missing')

    monkeypatch.setattr(contract, 'check_prior', missing)
    with pytest.raises(ValueError, match='staged missing|Prior'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert harness['calls']['pipeline'] == 0


def test_sole_reservation_guard_used_not_launcher_preflight(harness, monkeypatch):
    seen = {'open': 0, 'preflight': 0}
    real = contract.check_open_reservation

    def tracked(ledger):
        seen['open'] += 1
        return real(ledger)

    def boom(*a, **k):
        seen['preflight'] += 1
        raise AssertionError('worker must not call budget preflight')

    monkeypatch.setattr(contract, 'check_open_reservation', tracked)
    monkeypatch.setattr(budget_v4, 'preflight', boom)
    w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert seen['open'] >= 2  # before and after pipeline
    assert seen['preflight'] == 0


def test_duplicate_open_other_job_refused(harness, monkeypatch):
    ledger = synthetic_ledger()
    ledger['reservations'].append(
        {'job': 'other', 'open': True, 'reserved_usd': 1.0, 'timeout_s': 1})
    budget_v4.refresh(ledger)
    path = harness['own_vol'] / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json'
    path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match='sole open|Exact sole'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert harness['calls']['pipeline'] == 0


def test_readback_and_audit_coverage_rejection(harness, monkeypatch):
    def bad_pipeline(study_root, **kwargs):
        complete = fake_pipeline_return(study_root)
        complete['audit']['arm_results']['control']['streams']['checked_batches'] = 8
        complete['audit']['arm_results']['control']['streams'][
            'checked_mask_batches'] = 8
        (Path(study_root) / 'PIPELINE_COMPLETE.json').write_text(json.dumps(complete))
        return complete

    monkeypatch.setattr(w.pipe, 'run_production_pipeline', bad_pipeline)
    with pytest.raises(ValueError, match='checked batches|checked_mask|coverage|audit'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert (harness['own'] / w.FAILED_NAME).is_file()
    assert not (harness['own'] / w.COMPLETE_NAME).exists()


def test_phase_schema_rejects_invented_n_patients_fields():
    info = {'n_patients': 36, 'n_slices': 824, 'dropout_active_during_eval': False}
    with pytest.raises(ValueError, match='volumes/montages|n_patients'):
        w.assert_audit_phase_schema(info, arm='control', phase='best')
    good = {
        'volumes': 36, 'montages': 824, 'mean_dice': 0.1,
        'dropout_active_during_eval': False,
    }
    w.assert_audit_phase_schema(good, arm='control', phase='best')
    with pytest.raises(ValueError, match='36 volumes|824 montages'):
        w.assert_audit_phase_schema(
            {**good, 'volumes': 1, 'montages': 2}, arm='control', phase='best')
    with pytest.raises(ValueError, match='dropout_active_during_eval'):
        w.assert_audit_phase_schema(
            {**good, 'dropout_active_during_eval': True}, arm='control', phase='best')


def test_reservation_content_must_remain_identical(harness, monkeypatch):
    snapshots = []
    real_sole = w.sole_open_reservation

    def sole(ledger):
        snap = real_sole(ledger)
        snapshots.append(copy.deepcopy(snap))
        if len(snapshots) == 2:
            mutated = copy.deepcopy(snap)
            mutated['timeout_s'] = contract.TIMEOUT  # drift vs TIMEOUT+STARTUP
            return mutated
        return snap

    monkeypatch.setattr(w, 'sole_open_reservation', sole)
    with pytest.raises(ValueError, match='reservation content changed'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert len(snapshots) == 2


def test_inventory_refuses_symlink_artifacts(harness, monkeypatch):
    def pipeline_with_symlink(study_root, **kwargs):
        complete = fake_pipeline_return(study_root)
        alias = Path(study_root).parent / 'results' / 'alias_link'
        alias.symlink_to(Path(study_root) / 'PIPELINE_COMPLETE.json')
        return complete

    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline_with_symlink)
    with pytest.raises(ValueError, match='symlink'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert not (harness['own'] / w.COMPLETE_NAME).exists()


def test_real_tiny_pipeline_auditor_phase_schema(tmp_path):
    """Regression against actual audit_dropout phase fields, not echo fakes."""
    import copy as copy_mod
    from fibroid.model import UNet
    from campaigns.elva_20261127 import dropout_pipeline_v2 as pipe
    from fibroid import paired_continuation as p

    torch.set_num_threads(2)
    torch.manual_seed(17)
    initial = copy_mod.deepcopy(UNet(1, channels=(2, 4)).state_dict())

    def case(pid, seed):
        image = torch.randn(2, 16, 16, generator=torch.Generator().manual_seed(seed))
        labels = torch.zeros(2, 16, 16, dtype=torch.uint8)
        labels[:, 4:10, 6:12] = 3
        return dict(id=pid, image=image, labels=labels, myoma=labels == 3, voxel_ml=.01)

    train, val = [case('tr', 1)], [case('va', 2)]
    split = dict(train=['tr'], validation=['va'], test_not_loaded=['unopened'])
    w0 = tmp_path / 'w0.pt'
    torch.save({'model': initial}, w0)
    base = p.make_config(
        'control', split, {'inventory_sha256': 'synthetic'}, w0,
        epochs=2, batch_size=2, steps=2, channels=(2, 4), source_commit='synthetic')
    overrides = dict(
        initialization_sha256=runner.parameter_digest(initial),
        matched_dropout_seed=0)
    streams = runner.build_parent_streams_from_cases(
        train, runner.build_dropout_config(
            base, arm='control', fixture_mode='synthetic',
            synthetic_overrides=overrides))
    expected = pipe.build_synthetic_expected(
        parent_control_config=base, parent_streams=streams, split=split,
        initial_state=initial, synthetic_overrides=overrides)
    result = pipe.run_dropout_pipeline(
        tmp_path / 'study',
        train_cases=train, val_cases=val, parent_control_config=base,
        parent_streams=streams, split=split, expected=expected,
        synthetic_overrides=overrides, w0_state=initial, device='cpu')
    audit = result['audit']
    assert audit['status'] == 'dropout_artifacts_checked_local_preparation'
    for arm in runner.ARMS:
        streams = audit['arm_results'][arm]['streams']
        assert 'checked_batches' in streams and 'checked_mask_batches' in streams
        assert streams['checked_batches'] == streams['checked_mask_batches']
        for phase in ('best', 'final'):
            info = audit['arm_results'][arm]['phases'][phase]
            assert 'volumes' in info and 'montages' in info
            assert 'n_patients' not in info and 'n_slices' not in info
            assert info['dropout_active_during_eval'] is False
            assert info['volumes'] == len(val)
            assert info['montages'] == sum(len(c['image']) for c in val)
            # Schema helper accepts non-production counts when told so.
            w.assert_audit_phase_schema(
                info, arm=arm, phase=phase, production_counts=False)


def test_pipeline_return_readback_mismatch_refused(harness, monkeypatch):
    def mismatch(study_root, **kwargs):
        complete = fake_pipeline_return(study_root)
        returned = copy.deepcopy(complete)
        returned['audit'] = copy.deepcopy(complete['audit'])
        # Disk differs from returned object.
        complete['audit']['optimizer_updates_performed_by_auditor'] = 1
        (Path(study_root) / 'PIPELINE_COMPLETE.json').write_text(json.dumps(complete))
        return returned

    monkeypatch.setattr(w.pipe, 'run_production_pipeline', mismatch)
    with pytest.raises(ValueError, match='read-back|mismatch'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert not (harness['own'] / w.COMPLETE_NAME).exists()


def test_failure_preserves_original_and_records_owned_pending_invalidation(harness, monkeypatch):
    (harness['own'] / w.COMPLETE_NAME).write_text('{"bogus": true}')

    def boom(*a, **k):
        # First clear the planted pending so assert_fresh can... wait, fresh check
        # runs before pipeline. Plant after start by failing inside pipeline after
        # worker already refused existing complete. Instead fail inside pipeline
        # and separately plant pending via write_failure path.
        raise RuntimeError('ORIGINAL_PIPELINE_FAILURE')

    # Existing COMPLETE is refused before start — use clean own and fail in pipeline,
    # then separately exercise rename via _record_failure helper.
    (harness['own'] / w.COMPLETE_NAME).unlink()
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', boom)
    with pytest.raises(RuntimeError, match='ORIGINAL_PIPELINE_FAILURE'):
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert (harness['own'] / w.FAILED_NAME).is_file()
    assert not (harness['own'] / w.COMPLETE_NAME).exists()

    # Record-based invalidation keeps original bytes without a stat/rename race.
    owner = w._open_owner(harness['own'])
    try:
        w._owned_json(owner, w.COMPLETE_NAME, {'bogus': True})
        original_bytes = (w.OWN / w.COMPLETE_NAME).read_bytes()
        w._write_failure(owner, {'stage': 'explicit_candidate_failure'})
    finally:
        w.gate._close_all(owner['fds'], None)
    assert (w.OWN / w.COMPLETE_NAME).read_bytes() == original_bytes
    attempts = [json.loads(path.read_text()) for path in w.OWN.glob('FAILED_attempt_*.json')]
    invalid = [row['pending_invalidation'] for row in attempts if row.get('pending_invalidation')]
    assert len(invalid) == 1
    assert invalid[0]['pending_invalidated'] is True
    assert invalid[0]['original_owned_write']['write_sha256'] == hashlib.sha256(original_bytes).hexdigest()


def test_failure_record_io_preserves_original(harness, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError('ORIGINAL_PIPELINE_FAILURE')

    def io_fail(*a, **k):
        raise OSError('FAILURE_RECORD_IO')

    monkeypatch.setattr(w.pipe, 'run_production_pipeline', boom)
    monkeypatch.setattr(w, '_write_failure', io_fail)
    with pytest.raises(RuntimeError, match='ORIGINAL_PIPELINE_FAILURE') as caught:
        w.worker(harness['review_path'], harness['expected'], device='cuda')
    assert 'FAILURE_RECORD_IO' in getattr(
        caught.value, 'worker_failure_record_error', '')


def test_approved_200_explicit_no_historical_projection():
    text = Path(w.__file__).read_text()
    assert 'authorized_total_usd=150' not in text
    assert 'TOTAL = 150' not in text
    assert budget_v4.TOTAL == 200.0
    assert budget_v3.TOTAL == 150.0
    assert budget_v2.TOTAL == 100.0

"""Independent production-contract regressions: local synthetic data only.

The two accepted resource JSONs are read-only metadata, not MRI pixels.
These checks neither grant launch authority nor change the budget ledger.
"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_production_contract as c


def review():
    return dict(
        status=c.REVIEW_STATUS, execution=c.NAME, job=c.JOB,
        output_relative=c.OUTPUT_RELATIVE, canonical_runs=str(c.CANONICAL_RUNS),
        volume_id=c.VOLUME_ID, staged_source_root=str(c.SOURCE),
        training_source_sha256=c.parent.SOURCE, w0_sha256=c.p.W0_EXPECTED_SHA256,
        source_files={name: 'a' * 64 for name in c.FILES},
        required_evidence=copy.deepcopy(c.PRIOR), resources=c.RESOURCES,
        timeout_seconds=c.TIMEOUT, startup_seconds=c.STARTUP,
        reservation_max_usd=c.RESERVE, private_logging_seconds=3060,
        private_logging_was_measured=False, updates_per_arm=3492,
        arms=list(c.runner.ARMS), production_protocol=c.runner.PRODUCTION_FIXED,
        user_authorized_continuation=True, include_source=False, invocation='spawn',
        test_pixels_loaded=0, smoke_weights_reused=False,
        network_uploads_required=True, wandb_access_required='PRIVATE',
        efficacy_claim=False, launch_approval=False,
        resource_estimate_hours_note='conservative ~11h estimate is not a promise or efficacy claim',
        smoke_complete_sha256=c.SMOKE_COMPLETE_SHA,
        smoke_supervisor_sha256=c.SMOKE_SUPERVISOR_SHA,
        tests_passed=414, tests_failed=0, tests_errors=0, tests_skipped=0,
        test_report_sha256='b' * 64, independent_source_review_sha256='c' * 64,
        immutable_archive_sha256='d' * 64,
    )


def fitting_ledger():
    from tests.test_launch_dropout import fitting_ledger as _fitting
    return _fitting()


def proposal():
    return dict(candidate_timeout_seconds=c.TIMEOUT, startup_seconds=c.STARTUP,
                conservative_reservation_usd=c.RESERVE,
                private_logging_was_measured=False, launch_approval=False)


def kwargs(tmp_path):
    item = review()
    campaign = (tmp_path / 'campaign').resolve()
    source = (tmp_path / 'source').resolve()
    campaign.mkdir()
    source.mkdir()
    return dict(review=item, source_files=item['source_files'],
                ledger=fitting_ledger(), apps=[{'state': 'stopped', 'tasks': '0'}],
                campaign_root=campaign, source_root=source, proposal=proposal(),
                tests=414, junit_sha='b' * 64, archive_sha='d' * 64,
                source_review_sha='c' * 64)


def patch_verified_boundaries(monkeypatch):
    # Isolate orchestration guards, not a production bypass or real approval.
    monkeypatch.setattr(c, 'check_prior', lambda root: {'checked': True})
    monkeypatch.setattr(c, 'verify_source_files', lambda root, item: item['source_files'])


@pytest.mark.parametrize('missing', [
    'campaign_root', 'source_root', 'proposal', 'tests', 'junit_sha',
    'archive_sha', 'source_review_sha',
])
@pytest.mark.parametrize('omission', ['absent', 'none'])
def test_validate_cannot_skip_required_evidence(tmp_path, monkeypatch, missing, omission):
    patch_verified_boundaries(monkeypatch)
    args = kwargs(tmp_path)
    if omission == 'absent':
        args.pop(missing)
    else:
        args[missing] = None
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        c.validate(**args)


@pytest.mark.parametrize('kind', ['directory', 'file', 'dangling_symlink'])
def test_existing_output_identity_refused(tmp_path, monkeypatch, kind):
    patch_verified_boundaries(monkeypatch)
    args = kwargs(tmp_path)
    output = args['campaign_root'] / c.NAME
    if kind == 'directory':
        output.mkdir()
    elif kind == 'file':
        output.write_text('preserved previous output identity')
    else:
        output.symlink_to(args['campaign_root'] / 'missing')
    with pytest.raises((ValueError, RuntimeError)):
        c.validate(**args)
    assert output.exists() or output.is_symlink()


def test_worker_refuses_closed_same_job_history():
    item = fitting_ledger()
    item['reservations'].append(
        {'job': c.JOB, 'open': False, 'reserved_usd': c.RESERVE,
         'timeout_s': c.TIMEOUT + c.STARTUP})
    item['reservations'].append(
        {'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
         'timeout_s': c.TIMEOUT + c.STARTUP})
    with pytest.raises((ValueError, RuntimeError), match='duplicate|closed|sole|history'):
        c.check_open_reservation(item)


def test_worker_refuses_additional_open_other_job():
    item = fitting_ledger()
    item['reservations'].append(
        {'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
         'timeout_s': c.TIMEOUT + c.STARTUP})
    item['reservations'].append(
        {'job': 'other_active_job', 'open': True, 'reserved_usd': 1.,
         'timeout_s': 30})
    c.budget_v3.refresh(item)
    with pytest.raises((ValueError, RuntimeError)):
        c.check_open_reservation(item)


def test_actual_accepted_smoke_metadata_schema():
    out = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'
    supervisor = out / 'dropout_smoke_v1_supervisor_review.json'
    raw = out / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json'
    assert hashlib.sha256(supervisor.read_bytes()).hexdigest() == c.SMOKE_SUPERVISOR_SHA
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == c.SMOKE_COMPLETE_SHA
    s, r = json.loads(supervisor.read_text()), json.loads(raw.read_text())
    c.assert_smoke_metadata(s, r)
    c.check_resource_receipt(review(), s['resource_proposal'])


def test_complete_local_fixture_validates_and_source_change_is_refused(tmp_path, monkeypatch):
    """All 19 source paths and prior evidence paths are real synthetic fixtures."""
    args = kwargs(tmp_path)
    item = args['review']
    sources = {}
    for rel in c.FILES:
        dest = args['source_root'] / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('# synthetic source fixture: ' + rel)
        sources[rel] = hashlib.sha256(dest.read_bytes()).hexdigest()
    out = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'
    prior = {}
    for rel in c.PRIOR:
        dest = args['campaign_root'] / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == c.SMOKE_COMPLETE_REL:
            dest.write_bytes((out / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json').read_bytes())
        elif rel == c.SMOKE_SUPERVISOR_REL:
            dest.write_bytes((out / 'dropout_smoke_v1_supervisor_review.json').read_bytes())
        else:
            dest.write_text('synthetic evidence fixture: ' + rel)
        prior[rel] = hashlib.sha256(dest.read_bytes()).hexdigest()
    monkeypatch.setattr(c, 'PRIOR', prior)
    item['required_evidence'] = prior
    item['source_files'] = sources
    args['source_files'] = sources
    result = c.validate(**args)
    assert result['launch_approval'] is False
    assert result['acceptance_marker_written'] is False
    assert result['source_files'] == sources
    assert result['prior']['smoke_complete_sha256'] == c.SMOKE_COMPLETE_SHA
    assert not (args['campaign_root'] / c.NAME).exists()
    (args['source_root'] / c.FILES[-1]).write_text('changed after first verification')
    with pytest.raises((ValueError, RuntimeError)):
        c.validate(**args)


@pytest.mark.parametrize('field', ['estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'])
def test_nonfinite_summaries_refused_without_mutation(field):
    item = fitting_ledger()
    item[field] = float('nan')
    before = repr(item)
    with pytest.raises((ValueError, RuntimeError)):
        c.check_budget_capacity(item)
    assert repr(item) == before

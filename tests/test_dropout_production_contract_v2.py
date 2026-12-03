"""Pure production-contract guards. No Modal/W&B/network/ledger writes/GPU loops."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_production_contract_v2 as c


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _bindings():
    return dict(tests=414, junit_sha='b' * 64, archive_sha='d' * 64,
                source_review_sha='c' * 64)


def review():
    files = {name: c.FROZEN_FILES.get(name, 'a' * 64) for name in c.FILES}
    return dict(
        production_layout=copy.deepcopy(c.LAYOUT),
        baseline_ledger_sha256=c.BASELINE_RAW_SHA,
        baseline_counts=copy.deepcopy(c.BASELINE_COUNTS),
        baseline_history_sha256=copy.deepcopy(c.BASELINE_HASHES),
        budget_authorization_sha256=c.budget_v4.TRUSTED_AUTHORIZATION_SHA256,
        budget_authority={'total': 200., 'operating': 190., 'buffer': 10.},
        failed_v1_root_cause='UNKNOWN',
        probe_scope='new_metadata_only_not_v1_reconstruction',
        runtime_gate_required_before_data=True,
        status=c.REVIEW_STATUS,
        execution=c.NAME,
        job=c.JOB,
        output_relative=c.OUTPUT_RELATIVE,
        canonical_runs=str(c.CANONICAL_RUNS),
        volume_id=c.VOLUME_ID,
        staged_source_root=str(c.SOURCE),
        training_source_sha256=c.parent.SOURCE,
        w0_sha256=c.p.W0_EXPECTED_SHA256,
        source_files=files,
        required_evidence=copy.deepcopy(c.PRIOR),
        resources=c.RESOURCES,
        timeout_seconds=c.TIMEOUT,
        startup_seconds=c.STARTUP,
        reservation_max_usd=c.RESERVE,
        private_logging_seconds=c.PRIVATE_LOGGING_SECONDS,
        private_logging_was_measured=False,
        updates_per_arm=c.UPDATES_PER_ARM,
        arms=list(c.runner.ARMS),
        production_protocol=c.runner.PRODUCTION_FIXED,
        user_authorized_continuation=True,
        include_source=False,
        invocation='spawn',
        test_pixels_loaded=0,
        smoke_weights_reused=False,
        network_uploads_required=True,
        wandb_access_required='PRIVATE',
        efficacy_claim=False,
        launch_approval=False,
        resource_estimate_hours_note=(
            'conservative ~11h estimate is not a promise or efficacy claim'),
        smoke_complete_sha256=c.SMOKE_COMPLETE_SHA,
        smoke_supervisor_sha256=c.SMOKE_SUPERVISOR_SHA,
        tests_passed=414,
        tests_failed=0,
        tests_errors=0,
        tests_skipped=0,
        test_report_sha256='b' * 64,
        independent_source_review_sha256='c' * 64,
        immutable_archive_sha256='d' * 64,
    )


def proposal():
    return dict(
        candidate_timeout_seconds=c.TIMEOUT,
        startup_seconds=c.STARTUP,
        conservative_reservation_usd=c.RESERVE,
        private_logging_was_measured=False,
        launch_approval=False,
    )


OUT = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'


def ledger_raw():
    record = json.loads((OUT / 'dropout_runtime_probe_v1_actual_readback_20261203.json').read_text())
    raw = record['observations']['ledger']['stdout'].encode()
    assert hashlib.sha256(raw).hexdigest() == c.BASELINE_RAW_SHA
    return raw


def current_ledger():
    """Synthetic insufficient fixture retains entire current18/17/3 history."""
    item = fitting_ledger()
    item['entries'].append({'job': 'synthetic_capacity_charge', 'estimated_usd': 50.})
    return c.budget_v4.refresh(item)


def fitting_ledger():
    """Exact saved actual200 post-probe metadata, never a new live observation."""
    return json.loads(ledger_raw())


def recovery_raw(relative):
    if relative == c.FAILED_V1_REL:
        record = json.loads((OUT / 'ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_text())
        return record['failure']['FAILED.json']['raw'].encode()
    if relative == c.PROBE_OBSERVATION_REL:
        record = json.loads((OUT / 'dropout_runtime_probe_v1_actual_readback_20261203.json').read_text())
        return record['artifacts']['/elva_campaign_20261127/dropout_runtime_probe_v1/observation/RUNTIME_OBSERVATION.json']['raw_utf8'].encode()
    return (OUT / 'dropout_runtime_probe_v1_independent_acceptance_20261203.json').read_bytes()


def sole_open_ledger():
    item = fitting_ledger()
    item['reservations'].append({
        'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
        'timeout_s': c.TIMEOUT + c.STARTUP,
    })
    return c.budget_v4.refresh(item)


def smoke_supervisor():
    return dict(
        status='bounded_dropout_resource_smoke_supervisor_checked',
        execution='dropout_smoke_v1',
        efficacy_claim=False,
        launch_approval=False,
        smoke_artifact_sha256=c.SMOKE_COMPLETE_SHA,
    )


def smoke_complete():
    return dict(
        status='dropout_resource_smoke_complete_pending_independent_review',
        execution='dropout_smoke_v1',
        smoke_weights_reused=False,
        kind='raw_dropout_resource_smoke_evidence_not_reviewed',
    )


def test_import_has_no_modal_wandb_or_network_side_effects():
    source = Path(c.__file__).read_text()
    assert 'import modal' not in source and 'from modal' not in source
    assert 'import wandb' not in source and 'from wandb' not in source
    assert 'import socket' not in source and 'from socket' not in source
    reloaded = importlib.reload(c)
    assert reloaded.NAME == 'ordinary_dropout_v2'
    assert not hasattr(reloaded, 'app')
    assert not hasattr(reloaded, 'launch')


def test_exact_identity_arms_protocol_reserve_and_logging():
    item = review()
    c.check_review(item, item['source_files'], **_bindings())
    assert c.JOB == '20261203_ordinary_dropout_v2'
    assert c.OUTPUT_RELATIVE == 'elva_campaign_20261127/ordinary_dropout_v2'
    assert c.TIMEOUT == 79740 and c.STARTUP == 300
    assert c.RESERVE == pytest.approx(44.96666666666667)
    assert c.RESERVE == (c.TIMEOUT + c.STARTUP) / 3600 * 2 + .5
    assert c.PRIVATE_LOGGING_SECONDS == 3060
    assert c.UPDATES_PER_ARM == 12 * 291
    assert list(c.runner.ARMS) == ['control', 'ordinary_dropout']
    assert item['production_protocol'] == c.runner.PRODUCTION_FIXED
    assert len(c.FILES) == len(set(c.FILES)) == 27
    assert 'campaigns/elva_20261127/budget_v3.py' in c.FILES
    assert set(c.FUTURE_SOURCES) <= set(c.FILES)
    assert c.VOLUME_ID == 'vo-8YwJhQf3TIVnwSXuB37IAH'
    assert c.CANONICAL_RUNS == Path(
        '/__modal/volumes/vo-8YwJhQf3TIVnwSXuB37IAH')
    assert c.SOURCE == Path('/opt/elva')
    assert c.SMOKE_COMPLETE_SHA.startswith('eeb02955')
    assert c.SMOKE_SUPERVISOR_SHA.startswith('eb46c9a0')
    assert c.STAGED_EVIDENCE_ROOT == 'staged_dropout_resource_evidence'
    assert c.SMOKE_SUPERVISOR_REL.startswith(c.STAGED_EVIDENCE_ROOT + '/')
    assert c.SMOKE_COMPLETE_REL.startswith(c.STAGED_EVIDENCE_ROOT + '/')
    assert 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json' in c.SMOKE_COMPLETE_REL
    assert len(c.PRIOR) == 18 + 1 + 2 + 3  # parent bound + native + smoke pair
    assert len(c.parent.BOUND_FILES) == 18


@pytest.mark.parametrize('key,value', [
    ('status', 'prepared'),
    ('execution', 'dropout_smoke_v1'),
    ('timeout_seconds', 3600),
    ('reservation_max_usd', 1),
    ('private_logging_seconds', 100),
    ('private_logging_was_measured', True),
    ('updates_per_arm', 8),
    ('arms', ['control']),
    ('include_source', True),
    ('invocation', 'remote'),
    ('smoke_weights_reused', True),
    ('test_pixels_loaded', 1),
    ('efficacy_claim', True),
    ('launch_approval', True),
    ('user_authorized_continuation', False),
    ('wandb_access_required', 'PUBLIC'),
    ('tests_failed', 1),
    ('tests_errors', 1),
    ('tests_skipped', 1),
    ('tests_passed', 413),
    ('smoke_complete_sha256', '0' * 64),
    ('smoke_supervisor_sha256', '1' * 64),
    ('required_evidence', {}),
    ('w0_sha256', '0' * 64),
    ('training_source_sha256', '0' * 64),
    ('output_relative', 'other'),
    ('job', 'other_job'),
])
def test_review_drift_refused(key, value):
    item = review()
    item[key] = value
    with pytest.raises(ValueError):
        c.check_review(item, item['source_files'], **_bindings())


def test_protocol_geometry_and_hash_guards():
    item = review()
    bad_protocol = copy.deepcopy(item)
    bad_protocol['production_protocol'] = {
        **c.runner.PRODUCTION_FIXED, 'additional_epochs': 1}
    with pytest.raises(ValueError):
        c.check_review(bad_protocol, bad_protocol['source_files'], **_bindings())
    bad_resources = copy.deepcopy(item)
    bad_resources['resources'] = {**c.RESOURCES, 'gpu': 'H100'}
    with pytest.raises(ValueError):
        c.check_review(bad_resources, bad_resources['source_files'], **_bindings())
    item['source_files'][next(iter(item['source_files']))] = 'not-a-hash'
    with pytest.raises(ValueError):
        c.check_review(item, item['source_files'], **_bindings())
    with pytest.raises(ValueError):
        c.check_review(review(), {}, **_bindings())
    with pytest.raises(ValueError):
        c.check_review(review(), {**review()['source_files'],
                                  'extra.py': 'a' * 64}, **_bindings())
    with pytest.raises((TypeError, ValueError)):
        c.check_review(review(), review()['source_files'])


def test_resource_receipt_must_match_fixed_contract():
    item = review()
    c.check_resource_receipt(item, proposal())
    for key, value in (
            ('candidate_timeout_seconds', 1),
            ('conservative_reservation_usd', 1.0),
            ('private_logging_was_measured', True),
            ('launch_approval', True),
            ('startup_seconds', 0)):
        bad = proposal()
        bad[key] = value
        with pytest.raises(ValueError):
            c.check_resource_receipt(item, bad)


def test_current_ledger_refuses_excess_reserve():
    ledger = current_ledger()
    spent, reserved = c.budget_v4.totals(ledger)
    # Trusted131.633333 plus synthetic50 =>181.633333 underCAP190.
    assert spent == pytest.approx(181.63333333333333)
    assert reserved == 0
    remaining = c.budget_v4.CAP - spent - reserved
    assert remaining == pytest.approx(8.366666666666674)
    assert c.RESERVE > remaining
    with pytest.raises(ValueError, match='cannot fit production reserve'):
        c.check_budget_capacity(ledger)
    with pytest.raises(RuntimeError):
        c.budget_v4.preflight(ledger, c.JOB, c.RESERVE, output_exists=False)


def test_preflight_rejects_open_duplicate_and_malformed_amounts():
    base = fitting_ledger()
    opened = copy.deepcopy(base)
    opened['reservations'].append(
        {'job': 'other', 'open': True, 'reserved_usd': 1.0, 'timeout_s': 1})
    c.budget_v4.refresh(opened)
    with pytest.raises(RuntimeError, match='Open reservation'):
        c.budget_v4.preflight(opened, c.JOB, c.RESERVE, output_exists=False)
    dup = copy.deepcopy(base)
    dup['entries'].append({'job': c.JOB, 'estimated_usd': 0.})
    c.budget_v4.refresh(dup)
    with pytest.raises(RuntimeError, match='duplicate|Existing'):
        c.budget_v4.preflight(dup, c.JOB, c.RESERVE, output_exists=False)
    with pytest.raises(RuntimeError):
        c.budget_v4.preflight(base, c.JOB, float('nan'), output_exists=False)
    with pytest.raises(RuntimeError):
        c.budget_v4.preflight(base, c.JOB, -1.0, output_exists=False)
    inconsistent = copy.deepcopy(base)
    inconsistent['remaining_operating_usd'] = 999
    with pytest.raises(RuntimeError):
        c.budget_v4.preflight(inconsistent, c.JOB, c.RESERVE, output_exists=False)
    with pytest.raises(RuntimeError):
        c.budget_v4.preflight(base, c.JOB, c.RESERVE, output_exists=True)
    with pytest.raises(RuntimeError):
        c.check_budget_capacity(base, output_exists=True)


def test_exact_open_reservation_and_malformed_sole_row():
    item = sole_open_ledger()
    assert c.check_open_reservation(item)
    # Mutate the appended open row only — never the trusted historical prefix.
    wrong_job = copy.deepcopy(item)
    wrong_job['reservations'][-1]['job'] = 'other'
    with pytest.raises(ValueError):
        c.check_open_reservation(wrong_job)
    wrong_amount = copy.deepcopy(item)
    wrong_amount['reservations'][-1]['reserved_usd'] = 1.0
    with pytest.raises(ValueError):
        c.check_open_reservation(wrong_amount)
    wrong_timeout = copy.deepcopy(item)
    wrong_timeout['reservations'][-1]['timeout_s'] = c.TIMEOUT
    with pytest.raises(ValueError):
        c.check_open_reservation(wrong_timeout)
    prior_entry = copy.deepcopy(item)
    prior_entry['entries'].append({'job': c.JOB, 'estimated_usd': 0.})
    c.budget_v4.refresh(prior_entry)
    with pytest.raises(ValueError):
        c.check_open_reservation(prior_entry)
    closed_history = fitting_ledger()
    closed_history['reservations'].append(
        {'job': c.JOB, 'open': False, 'reserved_usd': c.RESERVE,
         'timeout_s': c.TIMEOUT + c.STARTUP})
    closed_history['reservations'].append(
        {'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
         'timeout_s': c.TIMEOUT + c.STARTUP})
    # Same-job closed+open history is refuse-closed (v3 duplicate identity and/or
    # contract sole-history guard); do not launder via refresh.
    with pytest.raises((ValueError, RuntimeError), match='[Dd]uplicate|closed|sole|history'):
        c.check_open_reservation(closed_history)
    other_open = sole_open_ledger()
    other_open['reservations'].append(
        {'job': 'other_job', 'open': True, 'reserved_usd': 1.0, 'timeout_s': 1})
    c.budget_v4.refresh(other_open)
    with pytest.raises(ValueError, match='sole open|Exact sole open'):
        c.check_open_reservation(other_open)


def test_idle_apps():
    c.check_idle([{'state': 'stopped', 'tasks': '0'}])
    for apps in ([{'state': 'detached', 'tasks': '1'}],
                 [{'state': 'stopped', 'tasks': '1'}], {}, [None]):
        with pytest.raises(ValueError):
            c.check_idle(apps)


def test_smoke_metadata_guards():
    c.assert_smoke_metadata(smoke_supervisor(), smoke_complete())
    for key, value in (
            ('status', 'failed'),
            ('efficacy_claim', True),
            ('launch_approval', True),
            ('smoke_artifact_sha256', '0' * 64),
            ('resource_approval', True),
            ('execution', 'ordinary_dropout_v2')):
        bad = smoke_supervisor()
        bad[key] = value
        with pytest.raises(ValueError):
            c.assert_smoke_metadata(bad, smoke_complete())
    for key, value in (
            ('status', 'synthetic_ok'),
            ('fixture_mode', 'synthetic'),
            ('kind', 'synthetic_timing'),
            ('smoke_weights_reused', True),
            ('launch_approval', True),
            ('execution', 'other')):
        bad = smoke_complete()
        bad[key] = value
        with pytest.raises(ValueError):
            c.assert_smoke_metadata(smoke_supervisor(), bad)


def test_check_prior_hash_bind_and_failure_markers(tmp_path, monkeypatch):
    root = (tmp_path / 'campaign').resolve()
    root.mkdir()
    prior = {}
    for relative in c.PRIOR:
        path = root.joinpath(*Path(relative).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == c.SMOKE_SUPERVISOR_REL:
            path.write_text(json.dumps(smoke_supervisor()))
        elif relative == c.SMOKE_COMPLETE_REL:
            path.write_text(json.dumps(smoke_complete()))
        elif relative in (c.FAILED_V1_REL, c.PROBE_OBSERVATION_REL, c.PROBE_ACCEPTANCE_REL):
            path.write_bytes(recovery_raw(relative))
        else:
            path.write_text(relative)
        prior[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(c, 'PRIOR', prior)
    assert c.check_prior(root)['launch_approval'] is False
    assert c.check_prior(root)['staged_resource_evidence_root'] == c.STAGED_EVIDENCE_ROOT
    failed = root / 'dropout_smoke_v1' / 'FAILED.json'
    failed.parent.mkdir(parents=True, exist_ok=True)
    failed.write_text('{}')
    with pytest.raises(ValueError, match='Failed'):
        c.check_prior(root)
    failed.unlink()
    target = root.joinpath(*Path(next(iter(prior))).parts)
    target.write_text('changed')
    with pytest.raises(ValueError, match='changed|Prior'):
        c.check_prior(root)


def test_verify_source_fails_closed_without_future_files(tmp_path):
    repo = Path(c.__file__).resolve().parents[2]
    stage = (tmp_path / 'stage').resolve()
    stage.mkdir()
    item = review()
    actual = {}
    for relative in c.FILES:
        if relative in c.FUTURE_SOURCES:
            continue
        src = repo / relative
        dest = stage / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        actual[relative] = hashlib.sha256(dest.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        c.check_review({**item, 'source_files': actual}, actual, **_bindings())
    with pytest.raises(ValueError):
        c.verify_source_files(stage, {**item, 'source_files': actual})


def test_verify_source_rejects_symlink_component(tmp_path):
    stage = (tmp_path / 'stage').resolve()
    real = stage / 'campaigns' / 'elva_20261127'
    real.mkdir(parents=True)
    (real / 'dropout_runner.py').write_text('x')
    alias = stage / 'campaigns' / 'alias'
    alias.symlink_to(real, target_is_directory=True)
    item = review()
    files = {name: 'a' * 64 for name in c.FILES}
    files['campaigns/elva_20261127/dropout_runner.py'] = _sha('x')
    with pytest.raises(ValueError):
        c.parent.child_file(stage, 'campaigns/alias/dropout_runner.py')
    link_root = tmp_path / 'link_root'
    link_root.symlink_to(stage, target_is_directory=True)
    with pytest.raises(ValueError, match='Canonical'):
        c.verify_source_files(link_root, {**item, 'source_files': files})


def test_no_smoke_w0_reuse_in_contract_surface():
    item = review()
    assert item['smoke_weights_reused'] is False
    assert c.runner.PRODUCTION_FIXED['w0_sha256'] == c.p.W0_EXPECTED_SHA256
    bad = copy.deepcopy(item)
    bad['smoke_weights_reused'] = True
    with pytest.raises(ValueError):
        c.check_review(bad, bad['source_files'], **_bindings())


def test_validate_refuses_current_budget_even_with_exact_review(tmp_path, monkeypatch):
    item = review()
    campaign = (tmp_path / 'campaign').resolve()
    source = (tmp_path / 'source').resolve()
    campaign.mkdir()
    source.mkdir()
    monkeypatch.setattr(c, 'check_prior', lambda root: {'checked': True})
    monkeypatch.setattr(c, 'verify_source_files', lambda root, rev: rev['source_files'])
    with pytest.raises(ValueError, match='raw ledger and supplied object disagree|baseline|cannot fit'):
        c.validate(
            review=item,
            source_files=item['source_files'],
            ledger=current_ledger(), ledger_raw=ledger_raw(),
            apps=[{'state': 'stopped', 'tasks': '0'}],
            campaign_root=campaign,
            source_root=source,
            proposal=proposal(),
            **_bindings(),
        )


def test_validate_omitting_required_roots_or_bindings_fails_closed(tmp_path):
    """Fail closed: campaign/source roots and evidence bindings cannot be skipped."""
    item = review()
    campaign = (tmp_path / 'campaign').resolve()
    source = (tmp_path / 'source').resolve()
    campaign.mkdir()
    source.mkdir()
    with pytest.raises(TypeError):
        c.validate(
            review=item,
            source_files=item['source_files'],
            ledger=fitting_ledger(), ledger_raw=ledger_raw(),
            apps=[{'state': 'stopped', 'tasks': '0'}],
            proposal=proposal(),
            **_bindings(),
        )
    with pytest.raises((TypeError, ValueError)):
        c.validate(
            review=item,
            source_files=item['source_files'],
            ledger=fitting_ledger(), ledger_raw=ledger_raw(),
            apps=[{'state': 'stopped', 'tasks': '0'}],
            campaign_root=campaign,
            source_root=source,
            proposal=proposal(),
            tests=414,
            junit_sha='b' * 64,
            archive_sha='d' * 64,
            # source_review_sha omitted
        )


@pytest.mark.parametrize('kind', ['directory', 'file', 'dangling_symlink'])
def test_existing_output_identity_refused(tmp_path, monkeypatch, kind):
    item = review()
    campaign = (tmp_path / 'campaign').resolve()
    source = (tmp_path / 'source').resolve()
    campaign.mkdir()
    source.mkdir()
    monkeypatch.setattr(c, 'check_prior', lambda root: {'checked': True})
    monkeypatch.setattr(c, 'verify_source_files', lambda root, rev: rev['source_files'])
    output = campaign / c.NAME
    if kind == 'directory':
        output.mkdir()
    elif kind == 'file':
        output.write_text('preserved previous output identity')
    else:
        output.symlink_to(campaign / 'missing')
    with pytest.raises((ValueError, RuntimeError)):
        c.validate(
            review=item,
            source_files=item['source_files'],
            ledger=fitting_ledger(), ledger_raw=ledger_raw(),
            apps=[{'state': 'stopped', 'tasks': '0'}],
            campaign_root=campaign,
            source_root=source,
            proposal=proposal(),
            **_bindings(),
        )
    assert output.exists() or output.is_symlink()


def test_validate_fitting_with_patched_boundaries_still_not_launch(
        tmp_path, monkeypatch):
    item = review()
    campaign = (tmp_path / 'campaign').resolve()
    source = (tmp_path / 'source').resolve()
    campaign.mkdir()
    source.mkdir()
    monkeypatch.setattr(c, 'check_prior', lambda root: {'checked': True})
    monkeypatch.setattr(c, 'verify_source_files', lambda root, rev: rev['source_files'])
    result = c.validate(
        review=item,
        source_files=item['source_files'],
        ledger=fitting_ledger(), ledger_raw=ledger_raw(),
        apps=[{'state': 'stopped', 'tasks': '0'}],
        campaign_root=campaign,
        source_root=source,
        proposal=proposal(),
        **_bindings(),
    )
    assert result['launch_approval'] is False
    assert result['acceptance_marker_written'] is False
    assert result['status'].endswith('_not_launch')
    assert result['reserve_usd'] == c.RESERVE
    assert result['staged_resource_evidence_root'] == c.STAGED_EVIDENCE_ROOT


def test_budget_authority_uses_v4_keeps_frozen_v2_v3():
    assert c.budget_v4.TOTAL == 200.0
    assert c.budget_v4.CAP == 190.0
    assert c.budget_v4.BUFFER == 10.0
    assert c.budget_v2.TOTAL == 100.0
    assert c.budget_v2.CAP == 90.0
    assert c.budget_v2.BUFFER == 10.0
    source = Path(c.__file__).read_text()
    assert 'budget_v4' in source
    assert c.budget_v3.TOTAL == 150.0 and c.budget_v3.CAP == 140.0
    assert 'authorized_total_usd=150' not in source
    assert 'TOTAL = 150' not in source
    assert 'budget_v2.TOTAL == 100.0' in source
    assert not math.isclose(c.RESERVE, 4.333333)

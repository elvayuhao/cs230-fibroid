"""Offline fake-adapter tests for host submission orchestration.

No real Modal SDK import/build/spawn, network, ledger mutation, or MRI.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import launch_dropout as launch
from tests.test_launch_dropout import (
    current_ledger,
    fitting_ledger,
    freshness_for,
    make_review,
    proposal,
    sha_file,
    stage_compact_checkout,
    write_junit,
    write_source_review,
)


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'campaigns/elva_20261127/run_outputs'


@pytest.fixture
def smoke_paths():
    supervisor = OUT / 'dropout_smoke_v1_supervisor_review.json'
    complete = OUT / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json'
    assert sha_file(supervisor) == c.SMOKE_SUPERVISOR_SHA
    assert sha_file(complete) == c.SMOKE_COMPLETE_SHA
    return supervisor, complete


def write_host_evidence(root):
    """Separate synthetic host review/archive/tests — not old scientific review.

    Archive includes exact ancestor directory members required by
    ``launch.inspect_archive_member_layout``. Test fixture path is a writable
    copy of actual own host tests; verification still binds REPO own-test bytes.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    module_path = REPO / sub.HOST_MODULE_REL
    accepted_tests_path = REPO / sub.HOST_TESTS_REL
    module_bytes = module_path.read_bytes()
    tests_bytes = accepted_tests_path.read_bytes()
    host_tests_copy = root / 'host_tests_fixture.py'
    host_tests_copy.write_bytes(tests_bytes)
    archive_path = root / 'host_submission_archive.tar.gz'
    expected = set(sub.HOST_ARCHIVE_EXPECTED_FILES)
    dir_names = sorted(launch.allowed_archive_directories(expected))
    with tarfile.open(archive_path, 'w:gz') as tar:
        for dirname in dir_names:
            info = tarfile.TarInfo(name=dirname)
            info.type = tarfile.DIRTYPE
            info.size = 0
            info.mtime = 0
            info.mode = 0o755
            tar.addfile(info)
        for name, payload in (
                (sub.HOST_MODULE_REL, module_bytes),
                (sub.HOST_TESTS_REL, tests_bytes)):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))
    review = {
        'status': sub.HOST_REVIEW_STATUS,
        'execution': c.NAME,
        'job': c.JOB,
        'host_module_rel': sub.HOST_MODULE_REL,
        'host_tests_rel': sub.HOST_TESTS_REL,
        'host_module_sha256': hashlib.sha256(module_bytes).hexdigest(),
        'host_tests_sha256': hashlib.sha256(tests_bytes).hexdigest(),
        'host_archive_sha256': sha_file(archive_path),
        'launch_approval': False,
        'paid_submission': False,
        'binds_old_scientific_image_allowlist': False,
        'synthetic_fixture': True,
        'observation_provenance': 'synthetic_test_fixture',
    }
    review_path = root / 'host_submission_review.json'
    review_path.write_text(json.dumps(review, sort_keys=True, indent=2) + '\n')
    return {
        'host_review_path': review_path,
        'host_archive_path': archive_path,
        'host_tests_path': host_tests_copy,
    }


def _bundle(tmp_path, smoke_paths, *, ledger, tests=526):
    checkout = stage_compact_checkout(tmp_path / 'checkout')
    supervisor, complete = smoke_paths
    stage = tmp_path / 'stage'
    info = launch.create_isolated_stage(
        checkout_root=checkout, stage_root=stage,
        smoke_supervisor_path=supervisor, smoke_complete_path=complete,
        require_free_space=False)
    archive = tmp_path / 'a.tar.gz'
    arch = launch.build_immutable_archive(
        stage, archive, snapshot=info['snapshot'])
    junit = write_junit(tmp_path / 'full_tests.xml', tests=tests)
    junit_sha = sha_file(junit)
    source_review = write_source_review(
        tmp_path / 'source_review.json',
        source_files=info['source_files'],
        packaging=info['packaging_source_files'],
        tests=tests, junit_sha=junit_sha,
        archive_sha=arch['immutable_archive_sha256'])
    source_review_sha = sha_file(source_review)
    review = make_review(
        info['source_files'], info['packaging_source_files'],
        info['packaging_helper_sha256'],
        archive_sha=arch['immutable_archive_sha256'],
        tests_passed=tests, junit_sha=junit_sha,
        source_review_sha=source_review_sha)
    campaign = tmp_path / 'campaign'
    campaign.mkdir()
    apps = [{
        'app_id': launch.ACCEPTED_SMOKE_APP_ID,
        'state': 'stopped',
        'tasks': '0',
    }]
    freshness = freshness_for(
        apps=apps, campaign_root=campaign, source_root=stage, ledger=ledger)
    freshness['observation_provenance'] = 'synthetic_test_fixture'
    freshness['live_authority'] = False
    review_json = json.dumps(review, sort_keys=True, separators=(',', ':'))
    expected = hashlib.sha256(review_json.encode()).hexdigest()
    host = write_host_evidence(tmp_path / 'host_evidence')
    return dict(
        info=info, arch=arch, stage=stage, campaign=campaign, apps=apps,
        ledger=ledger, review=review, review_json=review_json,
        expected_review_sha256=expected, junit=junit, junit_sha=junit_sha,
        source_review=source_review, source_review_sha=source_review_sha,
        supervisor=supervisor, complete=complete, archive_path=archive,
        freshness=freshness, tests=tests, output_dir=tmp_path / 'out',
        host_review_path=host['host_review_path'],
        host_archive_path=host['host_archive_path'],
        host_tests_path=host['host_tests_path'],
    )


def _kwargs(bundle, provider):
    bundle['output_dir'].mkdir(parents=True, exist_ok=True)
    return dict(
        provider=provider,
        output_dir=bundle['output_dir'],
        review=bundle['review'],
        source_files=bundle['info']['source_files'],
        packaging_source_files=bundle['info']['packaging_source_files'],
        packaging_helper_sha256=bundle['info']['packaging_helper_sha256'],
        ledger=bundle['ledger'],
        apps=bundle['apps'],
        campaign_root=bundle['campaign'],
        source_root=bundle['stage'],
        proposal=proposal(),
        tests=bundle['tests'],
        junit_sha=bundle['junit_sha'],
        archive_sha=bundle['arch']['immutable_archive_sha256'],
        source_review_sha=bundle['source_review_sha'],
        freshness=bundle['freshness'],
        archive_path=bundle['archive_path'],
        junit_path=bundle['junit'],
        source_review_path=bundle['source_review'],
        smoke_supervisor_path=bundle['supervisor'],
        smoke_complete_path=bundle['complete'],
        host_review_path=bundle['host_review_path'],
        host_archive_path=bundle['host_archive_path'],
        host_tests_path=bundle['host_tests_path'],
        review_json=bundle['review_json'],
        expected_review_sha256=bundle['expected_review_sha256'],
    )


def test_host_module_not_in_frozen_image_allowlist():
    assert sub.HOST_MODULE_REL not in c.FILES
    assert sub.HOST_MODULE_REL not in pkg.packaging_candidate_rels()
    assert len(c.FILES) == 19
    assert len(pkg.packaging_candidate_rels()) == 21
    assert budget_v3.TOTAL == 150.0
    assert budget_v2.TOTAL == 100.0
    assert 'import modal' not in Path(sub.__file__).read_text()
    assert 'injected_live_path_test' in sub.ALLOWED_OBSERVATION_PROVENANCE
    with pytest.raises(ValueError, match='locked|live_submission|FakeProvider'):
        sub.DeferredRealProviderAdapter().submit(
            review_json='{}', expected_review_sha256='0' * 64,
            surface=sub.FIXED_PROVIDER_SURFACE)


def test_insufficient_budget_zero_provider_activity(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=current_ledger())
    provider = sub.FakeProviderAdapter()
    sys.modules.pop('modal', None)
    with pytest.raises(ValueError, match='cannot fit|reserve|operating|150'):
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert provider.calls == []
    assert not (bundle['output_dir'] / sub.ATTEMPT_NAME).exists()
    assert not list(bundle['campaign'].iterdir())


def test_missing_provenance_refused_before_attempt(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    bundle['freshness'].pop('observation_provenance')
    provider = sub.FakeProviderAdapter()
    with pytest.raises(ValueError, match='observation_provenance'):
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert provider.calls == []
    assert not (bundle['output_dir'] / sub.ATTEMPT_NAME).exists()


def test_existing_attempt_refused(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    first = sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert first['synthetic'] is True
    with pytest.raises((ValueError, FileExistsError), match='exists|overwrite|symlink|exclusive|owner'):
        sub.orchestrate_submission(**_kwargs(bundle, sub.FakeProviderAdapter()))
    assert len(provider.calls) == 1


def test_dangling_symlink_attempt_refused(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    out = bundle['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    (out / sub.ATTEMPT_NAME).symlink_to(out / 'missing_attempt.json')
    provider = sub.FakeProviderAdapter()
    with pytest.raises((ValueError, FileExistsError), match='symlink|exists|overwrite|exclusive|owner'):
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert provider.calls == []


def test_fake_success_is_synthetic_pending_not_completion(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    sys.modules.pop('modal', None)
    result = sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert result['status'] == 'synthetic_submitted_pending_audit'
    assert result['synthetic'] is True
    assert result['launch_approval'] is False
    assert result['paid_submission'] is False
    assert result['completion_claimed'] is False
    assert result['training_claimed'] is False
    assert result['audit_claimed'] is False
    assert result['ledger_mutated_by_host'] is False
    assert result['app_id'].startswith('ap-')
    assert result['function_call_id'].startswith('fc-')
    assert len(provider.calls) == 1
    assert provider.calls[0]['surface'] == sub.FIXED_PROVIDER_SURFACE
    record = json.loads(Path(result['attempt_path']).read_text())
    assert record['app_id'] == result['app_id']
    assert record['function_call_id'] == result['function_call_id']
    assert record['host_module_sha256'] == sub.host_module_sha256()
    assert record['validated_provider_identity'] is True
    assert record['host_evidence']['host_archive_sha256']
    events = Path(result['events_path']).read_text().strip().splitlines()
    assert any('attempt_created' in line for line in events)
    assert any('provider_ids_bound' in line for line in events)
    assert 'modal' not in sys.modules


def test_exception_before_dispatch_no_ids(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter(fail_before_dispatch=True)
    with pytest.raises(RuntimeError, match='BEFORE_DISPATCH'):
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert len(provider.calls) == 1
    attempt = bundle['output_dir'] / sub.ATTEMPT_NAME
    assert attempt.is_file()
    record = json.loads(attempt.read_text())
    assert record['app_id'] is None
    assert record['function_call_id'] is None
    assert 'failed' in record['status'] or 'uncertain' in record['status']


def test_persistence_failure_after_ids_marks_uncertain(tmp_path, smoke_paths, monkeypatch):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    writes = {'n': 0}
    real = sub.rewrite_owned_json

    def flaky(path, payload, *, expected_attempt_id):
        writes['n'] += 1
        # 1=raw_id preserve; 2=validated id persist fails; later failure-record may succeed.
        if writes['n'] == 2 and Path(path).name == sub.ATTEMPT_NAME:
            raise OSError('FAKE_ID_PERSIST_FAIL')
        return real(path, payload, expected_attempt_id=expected_attempt_id)

    monkeypatch.setattr(sub, 'rewrite_owned_json', flaky)
    with pytest.raises(RuntimeError, match='persistence|NEVER retry|uncertain') as caught:
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    assert len(provider.calls) == 1
    assert getattr(caught.value, 'attempt_record', {}).get('function_call_id')
    record = json.loads((bundle['output_dir'] / sub.ATTEMPT_NAME).read_text())
    assert record['status'] == 'uncertain_pending_reconciliation'
    assert record['function_call_id'].startswith('fc-')


def test_drifted_review_hash_refused(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    kw = _kwargs(bundle, provider)
    kw['expected_review_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='hash|mismatch|review'):
        sub.orchestrate_submission(**kw)
    assert provider.calls == []


def test_deferred_real_adapter_refused(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    with pytest.raises(ValueError, match='FakeProviderAdapter|refused|offline'):
        sub.orchestrate_submission(
            **_kwargs(bundle, sub.DeferredRealProviderAdapter()))


def test_fixed_surface_mismatch_refused(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    bad = dict(sub.FIXED_PROVIDER_SURFACE, gpu='H100')
    with pytest.raises(ValueError, match='Provider surface|fixed'):
        provider.submit(
            review_json=bundle['review_json'],
            expected_review_sha256=bundle['expected_review_sha256'],
            surface=bad)


def test_host_evidence_required_and_byte_bound(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter()
    kw = _kwargs(bundle, provider)
    kw['host_review_path'] = None
    with pytest.raises(ValueError, match='host|submission review|submission evidence'):
        sub.orchestrate_submission(**kw)
    assert provider.calls == []
    assert not (bundle['output_dir'] / sub.ATTEMPT_NAME).exists()


def test_raw_ids_preserved_on_invalid_execution_metadata(tmp_path, smoke_paths):
    bundle = _bundle(tmp_path, smoke_paths, ledger=fitting_ledger())
    provider = sub.FakeProviderAdapter(response={
        'submitted': True, 'execution': 'unexpected_identity',
        'job': c.JOB, 'app_id': 'ap-returnedDiagnostic',
        'function_call_id': 'fc-returnedDiagnostic',
        'synthetic': True, 'launch_approval': False,
    })
    with pytest.raises(ValueError, match='execution|job|identity') as caught:
        sub.orchestrate_submission(**_kwargs(bundle, provider))
    record = json.loads((bundle['output_dir'] / sub.ATTEMPT_NAME).read_text())
    assert record['raw_returned_app_id'] == 'ap-returnedDiagnostic'
    assert record['raw_returned_function_call_id'] == 'fc-returnedDiagnostic'
    assert record['validated_provider_identity'] is False
    assert record['app_id'] is None
    assert 'uncertain' in record['status']
    assert getattr(caught.value, 'attempt_record', {}).get(
        'raw_returned_app_id') == 'ap-returnedDiagnostic'


@pytest.mark.parametrize('field', ['app_id', 'function_call_id'])
def test_bind_rejects_oversized_and_non_str_ids(field):
    ids = dict(app_id='ap-synthetic', function_call_id='fc-synthetic')
    ids[field] = ids[field] + ('x' * 100_000)
    with pytest.raises(ValueError, match='[Ii]nvalid|[Ll]ength|bounded|identity') as caught:
        sub.bind_provider_ids({}, **ids)
    assert len(str(caught.value)) < 4096
    ids = dict(app_id='ap-synthetic', function_call_id='fc-synthetic')
    ids[field] = {'nested': 'x' * 1000}
    with pytest.raises(ValueError, match='[Ii]nvalid|str|identity') as caught:
        sub.bind_provider_ids({}, **ids)
    assert len(str(caught.value)) < 4096
    assert 'x' * 100 not in str(caught.value)

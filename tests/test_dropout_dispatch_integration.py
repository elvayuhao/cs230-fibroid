"""Offline durable dispatch integration tests — inert SDK doubles only.

No real Modal/network/ledger/MRI. Does not unlock fake-only orchestrator.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_dispatch_integration as disp
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import launch_dropout as launch
from tests.test_dropout_provider_transport import (
    InertStagedWrapperLoader,
    _transport_bundle,
    resolve_smoke_paths,
)
from tests.test_launch_dropout import current_ledger, fitting_ledger, proposal


REPO = Path(__file__).resolve().parents[1]


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def restore_fake_modules():
    names = ['modal', tr.WRAPPER_MODULE]
    old = {key: sys.modules.get(key) for key in names}
    for key in names:
        sys.modules.pop(key, None)
    yield
    for key, value in old.items():
        sys.modules.pop(key, None)
        if value is not None:
            sys.modules[key] = value


def write_host_dispatch_six_evidence(root):
    """Exact-six-file host archive + external review + actual JUnit binding."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    live = {}
    digests = {}
    for rel in sorted(disp.HOST_DISPATCH_SIX_FILES):
        payload = (REPO / rel).read_bytes()
        live[rel] = payload
        digests[rel] = hashlib.sha256(payload).hexdigest()
    archive_path = root / 'host_dispatch_six.tar.gz'
    dir_names = sorted(launch.allowed_archive_directories(disp.HOST_DISPATCH_SIX_FILES))
    with tarfile.open(archive_path, 'w:gz') as tar:
        for dirname in dir_names:
            info = tarfile.TarInfo(name=dirname)
            info.type = tarfile.DIRTYPE
            info.size = 0
            info.mtime = 0
            info.mode = 0o755
            tar.addfile(info)
        for name in sorted(live):
            payload = live[name]
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))
    junit_path = root / 'host_dispatch_tests.xml'
    cases = ''.join(
        f'<testcase classname="tests.synthetic_dispatch" name="case_{i}" />'
        for i in range(3))
    junit_path.write_text(
        '<?xml version="1.0" ?>\n'
        f'<testsuites><testsuite name="dispatch" tests="3" '
        f'failures="0" errors="0" skipped="0">{cases}'
        '</testsuite></testsuites>\n')
    junit_sha = sha_file(junit_path)
    review = {
        'status': disp.HOST_DISPATCH_REVIEW_STATUS,
        'execution': c.NAME,
        'job': c.JOB,
        'host_dispatch_rels': sorted(disp.HOST_DISPATCH_SIX_FILES),
        'host_dispatch_digests': digests,
        'host_dispatch_source_test_map': digests,
        'host_dispatch_archive_sha256': sha_file(archive_path),
        'host_dispatch_junit_sha256': junit_sha,
        'test_report_sha256': junit_sha,
        'tests_passed': 3,
        'tests_failed': 0,
        'tests_errors': 0,
        'tests_skipped': 0,  # must match actual zero-skips JUnit evidence
        'launch_approval': False,
        'paid_submission': False,
        'binds_old_scientific_image_allowlist': False,
        'synthetic_fixture': True,
        'observation_provenance': 'synthetic_test_fixture',
    }
    review_path = root / 'host_dispatch_review.json'
    review_path.write_text(json.dumps(review, sort_keys=True, indent=2) + '\n')
    return {
        'host_dispatch_review_path': review_path,
        'host_dispatch_archive_path': archive_path,
        'host_dispatch_junit_path': junit_path,
    }


def _dispatch_kwargs(tmp_path, *, ledger, loader=None, sink=None):
    smoke = resolve_smoke_paths()
    bundle = _transport_bundle(tmp_path / 'bundle', smoke, ledger=ledger)
    stage = Path(bundle['stage'])
    for rel in (
            'campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json',
            'campaigns/elva_20261127/run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json'):
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(REPO / rel, target)
    six = write_host_dispatch_six_evidence(tmp_path / 'dispatch_host')
    if loader is None:
        loader = InertStagedWrapperLoader(stage)
    else:
        if hasattr(loader, 'stage_root'):
            loader.stage_root = stage
    out = tmp_path / 'dispatch_out'
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(
        loader=loader,
        output_dir=out,
        review=bundle['review'],
        review_json=bundle['review_json'],
        expected_review_sha256=bundle['expected_review_sha256'],
        ledger=bundle['ledger'],
        campaign_root=bundle['campaign'],
        packaging_source_files=bundle['info']['packaging_source_files'],
        source_files=bundle['info']['source_files'],
        freshness=bundle['freshness'],
        expected_wrapper_source_digest=sha_file(stage / tr.WRAPPER_REL),
        expected_origin_root=stage,
        packaging_helper_sha256=bundle['info']['packaging_helper_sha256'],
        apps=bundle['apps'],
        source_root=bundle['stage'],
        proposal=proposal(),
        tests=bundle['tests'],
        junit_sha=bundle['junit_sha'],
        archive_sha=bundle['arch']['immutable_archive_sha256'],
        source_review_sha=bundle['source_review_sha'],
        archive_path=bundle['archive_path'],
        junit_path=bundle['junit'],
        source_review_path=bundle['source_review'],
        smoke_supervisor_path=bundle['supervisor'],
        smoke_complete_path=bundle['complete'],
        host_review_path=bundle['host_review_path'],
        host_archive_path=bundle['host_archive_path'],
        host_tests_path=bundle['host_tests_path'],
        host_dispatch_review_path=six['host_dispatch_review_path'],
        host_dispatch_archive_path=six['host_dispatch_archive_path'],
        host_dispatch_junit_path=six['host_dispatch_junit_path'],
    )
    if sink is not None:
        kw['receipt_sink'] = sink
    return kw, bundle, stage, out


def test_dispatch_outside_frozen_image_allowlist():
    assert disp.DISPATCH_MODULE_REL not in c.FILES
    assert disp.DISPATCH_MODULE_REL not in pkg.packaging_candidate_rels()
    assert disp.DISPATCH_TESTS_REL not in c.FILES
    assert len(disp.HOST_DISPATCH_SIX_FILES) == 6
    assert len(disp.HOST_LIVE_EIGHT_FILES) == 8
    assert disp.LIVE_SUBMISSION_MODULE_REL in disp.HOST_LIVE_EIGHT_FILES
    assert disp.LIVE_SUBMISSION_MODULE_REL not in pkg.packaging_candidate_rels()
    assert budget_v3.TOTAL == 150.0
    assert budget_v2.TOTAL == 100.0
    assert 'import modal' not in Path(disp.__file__).read_text()


def test_current_budget_zero_attempt_and_provider(tmp_path):
    loader = InertStagedWrapperLoader(tmp_path / 'stage')
    kw, _, _, out = _dispatch_kwargs(
        tmp_path, ledger=current_ledger(), loader=loader)
    with pytest.raises(ValueError, match='cannot fit|reserve|operating|150'):
        disp.run_durable_host_dispatch(**kw)
    assert loader.calls == []
    assert not (out / sub.ATTEMPT_NAME).exists()
    assert not (out / tr.TRANSPORT_CLAIM_NAME).exists()


def test_missing_six_file_evidence_refused(tmp_path):
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger())
    loader = kw['loader']
    kw['host_dispatch_review_path'] = None
    with pytest.raises(ValueError, match='host dispatch review|evidence'):
        disp.run_durable_host_dispatch(**kw)
    assert loader.calls == []
    assert not (out / sub.ATTEMPT_NAME).exists()


def test_altered_six_archive_member_refused(tmp_path):
    evidence = write_host_dispatch_six_evidence(tmp_path / 'six')
    # Corrupt one archive member while rehashing review — still wrong vs REPO.
    archive = evidence['host_dispatch_archive_path']
    with tarfile.open(archive, 'r:gz') as old:
        entries = [(m, old.extractfile(m).read() if m.isfile() else None)
                   for m in old.getmembers()]
    for index, (member, payload) in enumerate(entries):
        if member.name == disp.DISPATCH_MODULE_REL:
            bogus = b'# not the dispatch module\n'
            member.size = len(bogus)
            entries[index] = (member, bogus)
    with tarfile.open(archive, 'w:gz') as new:
        for member, payload in entries:
            new.addfile(member, io.BytesIO(payload) if payload is not None else None)
    note = json.loads(evidence['host_dispatch_review_path'].read_text())
    note['host_dispatch_archive_sha256'] = sha_file(archive)
    evidence['host_dispatch_review_path'].write_text(json.dumps(note))
    with pytest.raises(ValueError, match='digest|mismatch|archive|bytes|dispatch'):
        disp.verify_host_dispatch_six_file_evidence(
            host_dispatch_review_path=evidence['host_dispatch_review_path'],
            host_dispatch_archive_path=evidence['host_dispatch_archive_path'],
            host_dispatch_junit_path=evidence['host_dispatch_junit_path'])


def test_six_archive_closure_rejects_extra_member(tmp_path):
    evidence = write_host_dispatch_six_evidence(tmp_path / 'six')
    archive = evidence['host_dispatch_archive_path']
    with tarfile.open(archive, 'r:gz') as old:
        entries = [(m, old.extractfile(m).read() if m.isfile() else None)
                   for m in old.getmembers()]
    extra = tarfile.TarInfo('../escape')
    extra.type = tarfile.DIRTYPE
    entries.append((extra, None))
    with tarfile.open(archive, 'w:gz') as new:
        for member, payload in entries:
            new.addfile(member, io.BytesIO(payload) if payload is not None else None)
    note = json.loads(evidence['host_dispatch_review_path'].read_text())
    note['host_dispatch_archive_sha256'] = sha_file(archive)
    evidence['host_dispatch_review_path'].write_text(json.dumps(note))
    with pytest.raises(ValueError, match='[Aa]rchive|[Dd]uplicate|member|traversal|path'):
        disp.verify_host_dispatch_six_file_evidence(
            host_dispatch_review_path=evidence['host_dispatch_review_path'],
            host_dispatch_archive_path=evidence['host_dispatch_archive_path'],
            host_dispatch_junit_path=evidence['host_dispatch_junit_path'])


def test_synthetic_success_disk_receipts_before_exit(tmp_path):
    kw, _, stage, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger())
    result = disp.run_durable_host_dispatch(**kw)
    assert result['synthetic'] is True
    assert result['paid_submission'] is False
    assert result['status'] == 'synthetic_submitted_pending_supervisor'
    assert result['receipt_sink'] == 'filesystem_receipt_sink'
    record = result['readback']['record']
    assert record['app_id'] == result['app_id']
    assert record['function_call_id'] == result['function_call_id']
    assert record['validated_provider_identity'] is True
    events = result['readback']['events']
    app_idx = next(i for i, e in enumerate(events)
                   if e.get('event') == 'filesystem_app_id_receipt')
    both_idx = next(i for i, e in enumerate(events)
                    if e.get('event') == 'filesystem_submission_ids_receipt')
    assert app_idx < both_idx
    assert (out / sub.ATTEMPT_NAME).is_file()
    assert (out / tr.TRANSPORT_CLAIM_NAME).is_file()
    assert kw['loader'].calls
    assert kw['loader'].last_wrapper.experiment.spawn_calls == [
        ((kw['review_json'], kw['expected_review_sha256']), {})]


def test_app_receipt_failure_refuses_spawn_and_keeps_claim(tmp_path):
    kw, _, stage, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger())
    # Pre-create attempt path bindings by running gates path via sink injected after
    # attempt creation is internal — use fail_on sink by constructing after attempt
    # through monkeypatch of FilesystemReceiptSink default. Easier: pass sink that
    # wraps paths once attempt exists by subclassing run... Instead create attempt
    # manually then call transport — but API is integrated. Use fail_on factory:
    created = []

    class FailingFsSink(disp.FilesystemReceiptSink):
        def __init__(self, **kwargs):
            kwargs['fail_on'] = 'app_id'
            super().__init__(**kwargs)
            created.append(self)

    # Patch constructor used when receipt_sink is None — pass sink after we have paths.
    # Build via partial run: first create evidence/gates through public API by
    # constructing sink lazily inside a custom loader wrapper is hard.
    # Use monkeypatch on module FilesystemReceiptSink.
    real = disp.FilesystemReceiptSink

    def factory(**kwargs):
        sink = real(**kwargs)
        sink.fail_on = 'app_id'
        created.append(sink)
        return sink

    import campaigns.elva_20261127.dropout_dispatch_integration as mod
    monkey = pytest.MonkeyPatch()
    monkey.setattr(mod, 'FilesystemReceiptSink', factory)
    try:
        with pytest.raises(RuntimeError, match='app_id|receipt|refuse spawn|uncertain') as caught:
            disp.run_durable_host_dispatch(**kw)
    finally:
        monkey.undo()
    assert getattr(caught.value, 'observed_ids', {}).get('spawned') is False
    assert (out / tr.TRANSPORT_CLAIM_NAME).is_file()
    assert kw['loader'].last_wrapper.experiment.spawn_calls == []
    # Durable claim retained — second call refused.
    sys.modules.pop('modal', None)
    sys.modules.pop(tr.WRAPPER_MODULE, None)
    with pytest.raises(ValueError, match='claim|pristine|repeat|status|transport|exists|overwrite'):
        disp.run_durable_host_dispatch(**kw)


def test_second_invocation_refused(tmp_path):
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger())
    disp.run_durable_host_dispatch(**kw)
    calls = len(kw['loader'].calls)
    sys.modules.pop('modal', None)
    sys.modules.pop(tr.WRAPPER_MODULE, None)
    with pytest.raises(ValueError, match='claim|pristine|repeat|status|transport|exists|overwrite'):
        disp.run_durable_host_dispatch(**kw)
    assert len(kw['loader'].calls) == calls


def test_filesystem_sink_rejects_foreign_attempt(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    attempt = sub.create_attempt_identity(
        output_dir=out,
        review_sha256='a' * 64,
        archive_sha256='b' * 64,
        host_module_digest='c' * 64,
        observation_provenance='synthetic_test_fixture')
    with pytest.raises(ValueError, match='foreign|ownership|mismatch'):
        disp.FilesystemReceiptSink(
            attempt_path=attempt['attempt_path'],
            events_path=attempt['events_path'],
            expected_attempt_id='attempt-foreign',
            expected_review_sha256='a' * 64,
            expected_archive_sha256='b' * 64,
            expected_host_module_sha256='c' * 64)


def test_interrupted_owned_rewrite_preserves_prior_receipt(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    attempt = sub.create_attempt_identity(
        output_dir=out,
        review_sha256='a' * 64,
        archive_sha256='b' * 64,
        host_module_digest='c' * 64,
        observation_provenance='synthetic_test_fixture')
    sink = disp.FilesystemReceiptSink(
        attempt_path=attempt['attempt_path'],
        events_path=attempt['events_path'],
        expected_attempt_id=attempt['record']['attempt_id'],
        expected_review_sha256='a' * 64,
        expected_archive_sha256='b' * 64,
        expected_host_module_sha256='c' * 64)
    sink.persist_app_id(
        attempt_id=attempt['record']['attempt_id'],
        app_id='ap-durablePrior01',
        record_snapshot={'status': 'x', 'raw_returned_app_id': 'ap-durablePrior01'})
    prior = Path(attempt['attempt_path']).read_bytes()

    def no_write(fd, data):
        raise OSError('SYNTHETIC_WRITE_INTERRUPTED')

    monkeypatch.setattr(sub.os, 'write', no_write)
    with pytest.raises(OSError, match='SYNTHETIC_WRITE_INTERRUPTED'):
        sink.persist_submission_ids(
            attempt_id=attempt['record']['attempt_id'],
            app_id='ap-durablePrior01',
            function_call_id='fc-new',
            record_snapshot={})
    assert Path(attempt['attempt_path']).read_bytes() == prior
    assert 'ap-durablePrior01' in prior.decode()

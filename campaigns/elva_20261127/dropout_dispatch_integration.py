"""Durable host dispatch integration — offline composition only.

Composes accepted prelaunch gates → exclusive attempt → fixed transport →
filesystem ReceiptSink → readback. NOT part of frozen exact20/exact18 maps.

Injected inert SDK loaders only. No default live loader, submitting CLI, unlock
token, FakeProviderAdapter subclass, or unlock of fake-only orchestrate_submission.
Runtime budget authority is reviewed budget_v3 150/140/10; frozen budget_v2
remains for historical checks. No network/remote ledger mutation/MRI.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import launch_dropout as launch

REPO = Path(__file__).resolve().parents[2]

DISPATCH_MODULE_REL = 'campaigns/elva_20261127/dropout_dispatch_integration.py'
DISPATCH_TESTS_REL = 'tests/test_dropout_dispatch_integration.py'
SUBMISSION_MODULE_REL = sub.HOST_MODULE_REL
SUBMISSION_TESTS_REL = sub.HOST_TESTS_REL
TRANSPORT_MODULE_REL = tr.TRANSPORT_MODULE_REL
TRANSPORT_TESTS_REL = tr.TRANSPORT_TESTS_REL

HOST_DISPATCH_SIX_FILES = frozenset({
    SUBMISSION_MODULE_REL,
    TRANSPORT_MODULE_REL,
    DISPATCH_MODULE_REL,
    SUBMISSION_TESTS_REL,
    TRANSPORT_TESTS_REL,
    DISPATCH_TESTS_REL,
})
# Live closure adds live_submission source+own-test (exact8). Offline path keeps six.
LIVE_SUBMISSION_MODULE_REL = 'campaigns/elva_20261127/dropout_live_submission.py'
LIVE_SUBMISSION_TESTS_REL = 'tests/test_dropout_live_submission.py'
HOST_LIVE_EIGHT_FILES = frozenset(
    HOST_DISPATCH_SIX_FILES
    | {LIVE_SUBMISSION_MODULE_REL, LIVE_SUBMISSION_TESTS_REL})
HOST_DISPATCH_REVIEW_STATUS = 'host_dispatch_integration_review_passed_local_only'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dispatch_module_sha256():
    return file_sha(REPO / DISPATCH_MODULE_REL)


def require_not_in_frozen_maps(*, packaging_source_files, source_files):
    for rel in sorted(HOST_DISPATCH_SIX_FILES):
        require(rel not in packaging_source_files and rel not in source_files,
                f'Host dispatch component must stay outside frozen maps: {rel}')
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved budget_v3 150/140/10 required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 must remain unchanged')
    require(len(pkg.packaging_candidate_rels()) == 21 and len(c.FILES) == 19,
            'Base19/packaging21 counts required after budget_v3 integration')
    require(len(HOST_DISPATCH_SIX_FILES) == 6,
            'Offline host dispatch evidence remains exact six')
    require(len(HOST_LIVE_EIGHT_FILES) == 8,
            'Live host closure is exact eight (six + live_submission pair)')


def inspect_host_dispatch_junit(junit_path):
    """Inspect actual host JUnit report bytes (synthetic fixtures stay labeled)."""
    path = launch.require_nonsymlink_file(junit_path, 'host dispatch junit')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        root = ET.fromstring(raw.decode('utf-8'))
    except (ET.ParseError, UnicodeDecodeError) as exc:
        raise ValueError(f'host dispatch junit must be parseable XML: {exc}') from exc
    suites = root.findall('.//testsuite')
    if root.tag == 'testsuite':
        suites = [root] + [s for s in suites if s is not root]
    require(suites, 'host dispatch junit must contain testsuite')
    tests = failures = errors = skipped = 0
    for suite in suites:
        tests += int(suite.attrib.get('tests', 0) or 0)
        failures += int(suite.attrib.get('failures', 0) or 0)
        errors += int(suite.attrib.get('errors', 0) or 0)
        skipped += int(suite.attrib.get('skipped', 0) or 0)
    # Inspect actual testcase bodies — suite totals alone are insufficient.
    cases = root.findall('.//testcase')
    require(cases, 'host dispatch junit must contain actual testcase elements')
    require(len(cases) == tests,
            'host dispatch junit suite tests count must match actual testcase elements')
    actual_failures = sum(1 for case in cases if case.find('failure') is not None)
    actual_errors = sum(1 for case in cases if case.find('error') is not None)
    actual_skipped = sum(1 for case in cases if case.find('skipped') is not None)
    require(actual_failures == failures,
            'host dispatch junit suite failures must match actual failure elements')
    require(actual_errors == errors,
            'host dispatch junit suite errors must match actual error elements')
    require(actual_skipped == skipped,
            'host dispatch junit suite skipped must match actual skipped elements')
    require(tests > 0, 'host dispatch junit must report tests_passed/count > 0')
    require(failures == 0 and errors == 0 and skipped == 0
            and actual_failures == 0 and actual_errors == 0
            and actual_skipped == 0,
            'host dispatch junit must have zero failures/errors/skips for local evidence')
    return {
        'host_dispatch_junit_sha256': digest,
        'test_report_sha256': digest,
        'tests_passed': tests,
        'tests_failed': failures,
        'tests_errors': errors,
        'tests_skipped': skipped,
        'junit_path': str(path),
    }


def verify_host_dispatch_six_file_evidence(
        *,
        host_dispatch_review_path,
        host_dispatch_archive_path,
        host_dispatch_junit_path,
        host_dispatch_tests_root=None):
    """Exact-six-file host archive + external review + actual JUnit binding.

    Binds accepted submission + transport + this dispatch module and their three
    own test modules. Review sits outside the archive. Synthetic fixtures must
    be labeled and are not production acceptance.
    """
    require(host_dispatch_review_path is not None,
            'host dispatch review evidence required')
    require(host_dispatch_archive_path is not None,
            'host dispatch archive evidence required')
    require(host_dispatch_junit_path is not None,
            'host dispatch junit/test_report evidence required')
    review_path = launch.require_nonsymlink_file(
        host_dispatch_review_path, 'host dispatch review')
    archive_path = launch.require_nonsymlink_file(
        host_dispatch_archive_path, 'host dispatch archive')
    junit_info = inspect_host_dispatch_junit(host_dispatch_junit_path)

    live_bytes = {}
    live_digests = {}
    for rel in sorted(HOST_DISPATCH_SIX_FILES):
        path = launch.require_nonsymlink_file(REPO / rel, f'host dispatch:{rel}')
        payload = path.read_bytes()
        live_bytes[rel] = payload
        live_digests[rel] = hashlib.sha256(payload).hexdigest()

    if host_dispatch_tests_root is not None:
        root = launch.require_nonsymlink_directory(
            host_dispatch_tests_root, 'host dispatch tests root')
        for rel in (SUBMISSION_TESTS_REL, TRANSPORT_TESTS_REL, DISPATCH_TESTS_REL):
            supplied = launch.require_nonsymlink_file(
                root / Path(rel).name, f'supplied host tests:{rel}')
            require(supplied.read_bytes() == live_bytes[rel],
                    f'host dispatch test bytes must match accepted own tests: {rel}')

    archive_digest = file_sha(archive_path)
    note = json.loads(review_path.read_text())
    require(note.get('status') == HOST_DISPATCH_REVIEW_STATUS,
            'host dispatch review status mismatch')
    require(note.get('execution') == c.NAME and note.get('job') == c.JOB,
            'host dispatch review execution/job mismatch')
    require(set(note.get('host_dispatch_rels') or []) == HOST_DISPATCH_SIX_FILES,
            'host dispatch review must bind exact six host files')
    require(note.get('host_dispatch_digests') == live_digests,
            'host dispatch review digests mismatch vs actual six-file bytes')
    require(note.get('host_dispatch_archive_sha256') == archive_digest,
            'host dispatch review archive digest mismatch')
    require('junit' in str(note.keys()).lower()
            or note.get('test_report_sha256') is not None
            or note.get('tests_passed') is not None
            or note.get('host_dispatch_junit_sha256') is not None,
            'host dispatch review missing junit/test_report evidence keys')
    require(note.get('tests_passed') == junit_info['tests_passed'],
            'host dispatch review tests_passed mismatch vs actual junit')
    require(note.get('test_report_sha256') == junit_info['test_report_sha256'],
            'host dispatch review test_report_sha256 mismatch vs actual junit')
    require(note.get('host_dispatch_junit_sha256')
            == junit_info['host_dispatch_junit_sha256'],
            'host dispatch review junit digest mismatch vs actual report bytes')
    require(note.get('tests_failed') == 0 and note.get('tests_errors') == 0
            and note.get('tests_skipped') == 0,
            'host dispatch review must bind zero junit failures/errors/skips')
    require(note.get('tests_skipped') == junit_info['tests_skipped'],
            'host dispatch review tests_skipped mismatch vs actual junit')
    require(note.get('host_dispatch_source_test_map') == live_digests,
            'host dispatch review source/test map must equal six-file digests')
    require(note.get('launch_approval') is False,
            'host dispatch review must not grant launch_approval')
    require(note.get('paid_submission') is False,
            'host dispatch review must not claim paid_submission')
    require(note.get('binds_old_scientific_image_allowlist') is False,
            'host dispatch review must not amend frozen 20/18 maps')
    if note.get('synthetic_fixture') is True:
        require(note.get('observation_provenance') == 'synthetic_test_fixture',
                'synthetic host dispatch evidence must be explicitly labeled')

    try:
        tar = tarfile.open(archive_path, 'r:gz')
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError(
            f'host dispatch archive must be gzipped tar: {exc}') from exc
    with tar:
        file_members, _dirs = launch.inspect_archive_member_layout(
            tar, HOST_DISPATCH_SIX_FILES)
        for info in file_members:
            extracted = tar.extractfile(info)
            require(extracted is not None,
                    f'host dispatch archive member unreadable: {info.name}')
            payload = extracted.read()
            bare = launch.normalize_archive_member_name(info.name)
            require(payload == live_bytes[bare]
                    and hashlib.sha256(payload).hexdigest() == live_digests[bare],
                    f'host dispatch archive bytes mismatch: {bare}')
    return {
        'host_dispatch_digests': live_digests,
        'host_dispatch_archive_sha256': archive_digest,
        'host_dispatch_review_sha256': file_sha(review_path),
        'host_dispatch_rels': sorted(HOST_DISPATCH_SIX_FILES),
        'host_dispatch_junit_sha256': junit_info['host_dispatch_junit_sha256'],
        'test_report_sha256': junit_info['test_report_sha256'],
        'tests_passed': junit_info['tests_passed'],
        'tests_failed': junit_info['tests_failed'],
        'tests_errors': junit_info['tests_errors'],
        'tests_skipped': junit_info['tests_skipped'],
        'synthetic_fixture': bool(note.get('synthetic_fixture')),
        'launch_approval': False,
    }


def require_filesystem_receipt_sink(receipt_sink):
    """Refuse MemoryReceiptSink subclasses before attempt/provider effects."""
    if receipt_sink is None:
        return None
    require(isinstance(receipt_sink, FilesystemReceiptSink),
            'dispatch requires FilesystemReceiptSink; Memory/other sinks refused')
    require(not isinstance(receipt_sink, tr.MemoryReceiptSink),
            'MemoryReceiptSink subclasses refused before attempt/provider')
    return receipt_sink


class FilesystemReceiptSink(tr.ReceiptSink):
    """Durable disk receipt sink: atomic rewrite + append_event + fsync."""

    name = 'filesystem_receipt_sink'

    def __init__(
            self, *,
            attempt_path,
            events_path,
            expected_attempt_id,
            expected_review_sha256,
            expected_archive_sha256,
            expected_host_module_sha256,
            expected_host_evidence=None,
            expected_host_dispatch_evidence=None,
            fail_on=None):
        self.attempt_path = Path(attempt_path)
        self.owned_events_path = Path(events_path)
        self.events_path = self.owned_events_path
        self.expected_attempt_id = expected_attempt_id
        self.expected_review_sha256 = expected_review_sha256
        self.expected_archive_sha256 = expected_archive_sha256
        self.expected_host_module_sha256 = expected_host_module_sha256
        self.fail_on = fail_on
        self.app_receipts = []
        self.submission_receipts = []
        # Freeze immutable attempt evidence bindings at construction.
        record, _path = self._load_owned_record(validate_events=True)
        if expected_host_evidence is None:
            expected_host_evidence = record.get('host_evidence')
        self.expected_host_evidence = expected_host_evidence
        if expected_host_dispatch_evidence is None:
            expected_host_dispatch_evidence = record.get('host_dispatch_evidence')
        self.expected_host_dispatch_evidence = expected_host_dispatch_evidence
        require(record.get('host_evidence') == self.expected_host_evidence,
                'receipt sink: host_evidence mismatch at construction')
        if self.expected_host_dispatch_evidence is not None:
            require(record.get('host_dispatch_evidence')
                    == self.expected_host_dispatch_evidence,
                    'receipt sink: host_dispatch_evidence mismatch at construction')

    def _require_owned_events_path(self):
        events = Path(self.events_path)
        # Lexical supplied path/ancestors first — resolve() must not erase aliases.
        launch.refuse_symlink_ancestors(events, 'supplied events_path')
        require(str(events) == str(self.owned_events_path),
                'receipt sink: events_path must be the exact owned events path')
        launch.refuse_symlink_ancestors(self.owned_events_path, 'owned events')
        require(self.owned_events_path.exists()
                and not self.owned_events_path.is_symlink(),
                'receipt sink: owned events file missing; initial owner event required')
        launch.require_nonsymlink_file(self.owned_events_path, 'owned events')
        lines = [json.loads(line) for line in
                 self.owned_events_path.read_text().splitlines() if line]
        require(lines, 'receipt sink: owned events missing initial owner event')
        require(all(ev.get('attempt_id') == self.expected_attempt_id
                    for ev in lines),
                'receipt sink: owned events contain foreign attempt_id')
        require(any(ev.get('event') == 'attempt_created'
                    and ev.get('attempt_id') == self.expected_attempt_id
                    for ev in lines),
                'receipt sink: initial owner attempt_created event missing')
        return self.owned_events_path

    def _load_owned_record(self, *, validate_events=False):
        path = launch.require_nonsymlink_file(self.attempt_path, 'owned attempt')
        sub.fsync_path(path)
        sub.fsync_parent(path)
        record = json.loads(path.read_text())
        require(record.get('attempt_id') == self.expected_attempt_id,
                'receipt sink: foreign or mismatched attempt ownership')
        require(record.get('execution') == c.NAME and record.get('job') == c.JOB,
                'receipt sink: execution/job mismatch')
        require(record.get('review_sha256') == self.expected_review_sha256,
                'receipt sink: review_sha256 binding mismatch')
        require(record.get('immutable_archive_sha256')
                == self.expected_archive_sha256,
                'receipt sink: archive binding mismatch')
        require(record.get('host_module_sha256')
                == self.expected_host_module_sha256,
                'receipt sink: host_module binding mismatch')
        if validate_events or hasattr(self, 'expected_host_evidence'):
            if hasattr(self, 'expected_host_evidence'):
                require(record.get('host_evidence') == self.expected_host_evidence,
                        'receipt sink: host_evidence mutated/substituted')
                if getattr(self, 'expected_host_dispatch_evidence', None) is not None:
                    require(record.get('host_dispatch_evidence')
                            == self.expected_host_dispatch_evidence,
                            'receipt sink: host_dispatch_evidence mutated')
            self._require_owned_events_path()
        return record, path

    def _refuse_preserve(self, path, prior_bytes, message):
        current = path.read_bytes()
        require(current == prior_bytes,
                'receipt sink: refused update must preserve prior attempt bytes')
        raise ValueError(message)

    def persist_app_id(self, *, attempt_id, app_id, record_snapshot):
        require(attempt_id == self.expected_attempt_id,
                'receipt sink attempt_id mismatch')
        app_id = sub.require_bounded_provider_id(
            app_id, field='app_id', pattern=sub.APP_ID_RE)
        if self.fail_on == 'app_id':
            raise OSError('SYNTHETIC_FS_APP_ID_RECEIPT_FAIL')
        record, path = self._load_owned_record(validate_events=True)
        prior = path.read_bytes()
        existing_raw = record.get('raw_returned_app_id')
        existing_app = record.get('app_id')
        if existing_raw not in (None, '') and existing_raw != app_id:
            self._refuse_preserve(
                path, prior,
                'receipt sink: app receipt cannot replace different prior app')
        if existing_app not in (None, '') and existing_app != app_id:
            self._refuse_preserve(
                path, prior,
                'receipt sink: app receipt cannot replace different bound app_id')
        updated = dict(record)
        updated['raw_returned_app_id'] = app_id
        # Durable owned app identity before spawn (pre-spawn may still refuse).
        # Full validated bind of call id waits for submission receipt.
        updated['app_id'] = app_id
        updated['validated_provider_identity'] = False
        updated['status'] = 'uncertain_pending_reconciliation'
        updated['filesystem_app_receipt_unix'] = time.time()
        if type(record_snapshot) is dict:
            updated['receipt_snapshot_app'] = {
                'status': record_snapshot.get('status'),
                'raw_returned_app_id': record_snapshot.get('raw_returned_app_id'),
                'app_id': app_id,
            }
        sub.rewrite_owned_json(
            path, updated, expected_attempt_id=self.expected_attempt_id)
        after = self._load_owned_record(validate_events=True)[0]
        require(after.get('raw_returned_app_id') == app_id
                and after.get('app_id') == app_id,
                'receipt sink: app_id missing after write')
        require(after.get('host_evidence') == self.expected_host_evidence,
                'receipt sink: host_evidence drifted after app write')
        sub.append_event(self.owned_events_path, {
            'event': 'filesystem_app_id_receipt',
            'attempt_id': attempt_id,
            'app_id': app_id,
            'validated_provider_identity': False,
            'unix': updated['filesystem_app_receipt_unix'],
        })
        payload = {
            'attempt_id': attempt_id,
            'app_id': app_id,
            'attempt_path': str(path),
            'events_path': str(self.owned_events_path),
        }
        self.app_receipts.append(payload)
        return payload

    def persist_submission_ids(
            self, *, attempt_id, app_id, function_call_id, record_snapshot):
        require(attempt_id == self.expected_attempt_id,
                'receipt sink attempt_id mismatch')
        app_id = sub.require_bounded_provider_id(
            app_id, field='app_id', pattern=sub.APP_ID_RE)
        function_call_id = sub.require_bounded_provider_id(
            function_call_id, field='function_call_id',
            pattern=sub.FUNCTION_CALL_ID_RE)
        if self.fail_on == 'function_call_id':
            raise OSError('SYNTHETIC_FS_FUNCTION_CALL_RECEIPT_FAIL')
        record, path = self._load_owned_record(validate_events=True)
        prior = path.read_bytes()
        prior_raw = record.get('raw_returned_app_id')
        # Require durable matching prior app — do not allow None via `or`.
        if prior_raw != app_id:
            self._refuse_preserve(
                path, prior,
                'receipt sink: call receipt requires durable matching prior app')
        existing_call = record.get('function_call_id')
        if existing_call not in (None, '') and existing_call != function_call_id:
            self._refuse_preserve(
                path, prior,
                'receipt sink: call receipt cannot replace existing call id')
        existing_app = record.get('app_id')
        if existing_app not in (None, '', app_id) and existing_app != app_id:
            self._refuse_preserve(
                path, prior,
                'receipt sink: call receipt app_id conflicts with bound app')
        updated = dict(record)
        updated['app_id'] = app_id
        updated['function_call_id'] = function_call_id
        updated['raw_returned_app_id'] = app_id
        updated['raw_returned_function_call_id'] = function_call_id
        updated['validated_provider_identity'] = True
        updated['status'] = 'ids_bound_pending_receipt'
        # Preserve bound provider mode from snapshot/claim — do not rewrite labels.
        snap = dict(record_snapshot or {})
        for key in (
                'kind', 'synthetic', 'paid_submission', 'injected_test_mode',
                'potential_paid_activity', 'status_on_success'):
            if key in snap:
                updated[key] = snap[key]
            elif key in record:
                updated[key] = record[key]
        if 'synthetic' not in updated:
            updated['synthetic'] = True
        if 'paid_submission' not in updated:
            updated['paid_submission'] = False
        updated['launch_approval'] = False
        updated['filesystem_submission_receipt_unix'] = time.time()
        sub.rewrite_owned_json(
            path, updated, expected_attempt_id=self.expected_attempt_id)
        after = self._load_owned_record(validate_events=True)[0]
        require(after.get('app_id') == app_id
                and after.get('function_call_id') == function_call_id,
                'receipt sink: submission IDs missing after write')
        require(after.get('raw_returned_app_id') == app_id,
                'receipt sink: prior app receipt erased')
        require(after.get('host_evidence') == self.expected_host_evidence,
                'receipt sink: host_evidence drifted after call write')
        sub.append_event(self.owned_events_path, {
            'event': 'filesystem_submission_ids_receipt',
            'attempt_id': attempt_id,
            'app_id': app_id,
            'function_call_id': function_call_id,
            'validated_provider_identity': True,
            'unix': updated['filesystem_submission_receipt_unix'],
        })
        payload = {
            'attempt_id': attempt_id,
            'app_id': app_id,
            'function_call_id': function_call_id,
            'attempt_path': str(path),
            'events_path': str(self.owned_events_path),
        }
        self.submission_receipts.append(payload)
        return payload


def readback_dispatch_receipts(
        *,
        attempt_path,
        events_path,
        expected_attempt_id,
        expected_review_sha256=None,
        expected_archive_sha256=None,
        expected_host_module_sha256=None,
        expected_host_evidence=None,
        expected_host_dispatch_evidence=None):
    """Reconcile owner, IDs, order, and evidence from actual filesystem receipts."""
    path = launch.require_nonsymlink_file(attempt_path, 'attempt readback')
    events_file = launch.require_nonsymlink_file(events_path, 'events readback')
    launch.refuse_symlink_ancestors(events_file, 'events readback')
    sub.fsync_path(path)
    sub.fsync_path(events_file)
    record = json.loads(path.read_text())
    require(record.get('attempt_id') == expected_attempt_id,
            'readback attempt_id mismatch')
    require(record.get('execution') == c.NAME and record.get('job') == c.JOB,
            'readback execution/job mismatch vs immutable contract')
    if expected_review_sha256 is not None:
        require(record.get('review_sha256') == expected_review_sha256,
                'readback review_sha256 drifted from expected snapshot')
    if expected_archive_sha256 is not None:
        require(record.get('immutable_archive_sha256') == expected_archive_sha256,
                'readback immutable_archive_sha256 drifted from expected snapshot')
    if expected_host_module_sha256 is not None:
        require(record.get('host_module_sha256') == expected_host_module_sha256,
                'readback host_module_sha256 drifted from expected snapshot')
    if expected_host_evidence is not None:
        require(record.get('host_evidence') == expected_host_evidence,
                'readback host_evidence drifted from expected snapshot')
    if expected_host_dispatch_evidence is not None:
        require(record.get('host_dispatch_evidence')
                == expected_host_dispatch_evidence,
                'readback host_dispatch_evidence drifted from expected snapshot')
    lines = [json.loads(line) for line in events_file.read_text().splitlines()
             if line]
    require(lines, 'readback events empty')
    require(all(ev.get('attempt_id') == expected_attempt_id for ev in lines),
            'readback refuses foreign event attempt_id')
    app_events = [i for i, ev in enumerate(lines)
                  if ev.get('event') == 'filesystem_app_id_receipt']
    both_events = [i for i, ev in enumerate(lines)
                   if ev.get('event') == 'filesystem_submission_ids_receipt']
    if record.get('raw_returned_app_id') or record.get('app_id'):
        require(app_events, 'readback missing filesystem app receipt event')
        for index in app_events:
            app_ev = lines[index]
            require(app_ev.get('app_id')
                    in (record.get('raw_returned_app_id'), record.get('app_id')),
                    'readback app receipt event ID disagrees with attempt')
    if record.get('function_call_id'):
        require(both_events, 'readback missing filesystem submission receipt event')
        require(app_events and app_events[0] < both_events[0],
                'readback requires app receipt event before submission receipt')
        for index in both_events:
            both_ev = lines[index]
            require(both_ev.get('app_id') == record.get('app_id'),
                    'readback submission event app_id mismatch')
            require(both_ev.get('function_call_id') == record.get('function_call_id'),
                    'readback submission event function_call_id mismatch')
    return {'record': record, 'events': lines, 'attempt_path': str(path),
            'events_path': str(events_file)}


def _persist_failure_state(
        *, attempt_path, events_path, expected_attempt_id, exc, observed=None):
    """Durable uncertain failure record; never imply success after exception."""
    secondary = list(getattr(exc, 'secondary_failures', []) or [])
    observed = dict(observed or getattr(exc, 'observed_ids', {}) or {})
    try:
        path = launch.require_nonsymlink_file(attempt_path, 'failure attempt')
        record = json.loads(path.read_text())
        if record.get('attempt_id') != expected_attempt_id:
            return
        updated = dict(record)
        updated['status'] = 'uncertain_pending_reconciliation'
        updated['error'] = {
            'type': type(exc).__name__,
            'message': tr.bound_preview(str(exc)),
        }
        if secondary:
            updated['secondary_failures'] = [
                tr.bound_preview(str(item)) for item in secondary]
        if observed.get('app_id'):
            # Durable owned app_id must survive pre-spawn/refresh refusal.
            updated['app_id'] = updated.get('app_id') or observed['app_id']
            updated['raw_returned_app_id'] = updated.get(
                'raw_returned_app_id') or observed['app_id']
        if observed.get('function_call_id'):
            updated['function_call_id'] = (
                updated.get('function_call_id') or observed['function_call_id'])
            updated['raw_returned_function_call_id'] = updated.get(
                'raw_returned_function_call_id') or observed['function_call_id']
        updated['validated_provider_identity'] = False
        updated['completion_claimed'] = False
        updated['training_claimed'] = False
        updated['audit_claimed'] = False
        sub.rewrite_owned_json(
            path, updated, expected_attempt_id=expected_attempt_id)
        try:
            sub.append_event(events_path, {
                'event': 'dispatch_failure_recorded',
                'attempt_id': expected_attempt_id,
                'status': updated['status'],
                'error_type': type(exc).__name__,
                'unix': time.time(),
            })
        except Exception as event_exc:
            secondary.append('failure_event:' + tr.bound_exc_text(event_exc))
            if not hasattr(exc, 'secondary_failures'):
                exc.secondary_failures = []
            exc.secondary_failures.extend(secondary[-1:])
    except Exception as persist_exc:
        if not hasattr(exc, 'secondary_failures'):
            exc.secondary_failures = []
        exc.secondary_failures.append(
            'failure_persist:' + tr.bound_exc_text(persist_exc))


def run_durable_host_dispatch(
        *,
        loader,
        output_dir,
        review,
        review_json,
        expected_review_sha256,
        ledger,
        campaign_root,
        packaging_source_files,
        source_files,
        freshness,
        expected_wrapper_source_digest,
        expected_origin_root,
        packaging_helper_sha256,
        apps,
        source_root,
        proposal,
        tests,
        junit_sha,
        archive_sha,
        source_review_sha,
        archive_path,
        junit_path,
        source_review_path,
        smoke_supervisor_path,
        smoke_complete_path,
        host_review_path,
        host_archive_path,
        host_tests_path,
        host_dispatch_review_path,
        host_dispatch_archive_path,
        host_dispatch_junit_path,
        host_dispatch_tests_root=None,
        receipt_sink=None,
        now_unix=None):
    """Gates → exclusive attempt → transport → filesystem receipts → readback.

    Inert loader only. Returns synthetic submitted/pending-supervisor semantics.
    """
    require(isinstance(loader, tr.SdkModuleLoader)
            and type(loader) is not tr.SdkModuleLoader,
            'explicit injected SdkModuleLoader required; no default live loader')
    # Refuse Memory/non-filesystem sinks before any attempt/provider effect.
    require_filesystem_receipt_sink(receipt_sink)

    require_not_in_frozen_maps(
        packaging_source_files=packaging_source_files,
        source_files=source_files)
    require(json.loads(review_json) == review,
            'review_json must equal review object')
    require(hashlib.sha256(review_json.encode()).hexdigest()
            == expected_review_sha256,
            'review_json/expected_review_sha256 mismatch')

    gates = sub.validate_submission_gates(
        review=review,
        source_files=source_files,
        packaging_source_files=packaging_source_files,
        packaging_helper_sha256=packaging_helper_sha256,
        ledger=ledger,
        apps=apps,
        campaign_root=campaign_root,
        source_root=source_root,
        proposal=proposal,
        tests=tests,
        junit_sha=junit_sha,
        archive_sha=archive_sha,
        source_review_sha=source_review_sha,
        freshness=freshness,
        archive_path=archive_path,
        junit_path=junit_path,
        source_review_path=source_review_path,
        smoke_supervisor_path=smoke_supervisor_path,
        smoke_complete_path=smoke_complete_path,
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path,
        now_unix=now_unix)

    six = verify_host_dispatch_six_file_evidence(
        host_dispatch_review_path=host_dispatch_review_path,
        host_dispatch_archive_path=host_dispatch_archive_path,
        host_dispatch_junit_path=host_dispatch_junit_path,
        host_dispatch_tests_root=host_dispatch_tests_root)

    output_dir = launch.require_nonsymlink_directory(output_dir, 'output_dir')
    attempt = sub.create_attempt_identity(
        output_dir=output_dir,
        review_sha256=expected_review_sha256,
        archive_sha256=archive_sha,
        host_module_digest=gates['host_module_sha256'],
        observation_provenance=freshness['observation_provenance'],
        host_evidence=gates['host_evidence'])
    attempt_path = attempt['attempt_path']
    events_path = attempt['events_path']
    attempt_id = attempt['record']['attempt_id']
    bound = dict(attempt['record'])
    bound['host_dispatch_evidence'] = six
    bound['host_dispatch_archive_sha256'] = six['host_dispatch_archive_sha256']
    bound['host_dispatch_review_sha256'] = six['host_dispatch_review_sha256']
    bound['host_dispatch_junit_sha256'] = six['host_dispatch_junit_sha256']
    sub.rewrite_owned_json(
        attempt_path, bound, expected_attempt_id=attempt_id)
    rebound = json.loads(Path(attempt_path).read_text())
    require(rebound.get('status') == 'attempt_created_pending_provider',
            'six-file bind must preserve pristine attempt status')
    require(rebound.get('host_evidence') == gates['host_evidence'],
            'six-file bind must not alter accepted two-file host_evidence')
    require(rebound.get('host_dispatch_evidence') == six,
            'six-file host dispatch evidence missing from durable attempt')
    require(rebound.get('raw_returned_app_id') in (None, ''),
            'six-file bind must not introduce raw returned IDs')
    attempt['record'] = rebound

    if receipt_sink is None:
        receipt_sink = FilesystemReceiptSink(
            attempt_path=attempt_path,
            events_path=events_path,
            expected_attempt_id=attempt_id,
            expected_review_sha256=expected_review_sha256,
            expected_archive_sha256=archive_sha,
            expected_host_module_sha256=gates['host_module_sha256'],
            expected_host_evidence=gates['host_evidence'],
            expected_host_dispatch_evidence=six)
    else:
        require_filesystem_receipt_sink(receipt_sink)
        require(Path(receipt_sink.attempt_path).resolve()
                == Path(attempt_path).resolve(),
                'injected filesystem sink attempt_path must be owned attempt')
        require(Path(receipt_sink.owned_events_path).resolve()
                == Path(events_path).resolve(),
                'injected filesystem sink events_path must be owned events')
        require(receipt_sink.expected_attempt_id == attempt_id,
                'injected filesystem sink attempt_id mismatch')

    transport_result = None
    try:
        transport_result = tr.run_fixed_provider_transport(
            loader=loader,
            receipt_sink=receipt_sink,
            attempt_path=attempt_path,
            expected_attempt_id=attempt_id,
            review_json=review_json,
            expected_review_sha256=expected_review_sha256,
            ledger=ledger,
            campaign_root=campaign_root,
            packaging_source_files=packaging_source_files,
            source_files=source_files,
            freshness=freshness,
            expected_wrapper_source_digest=expected_wrapper_source_digest,
            expected_origin_root=expected_origin_root,
            review=review,
            packaging_helper_sha256=packaging_helper_sha256,
            apps=apps,
            source_root=source_root,
            proposal=proposal,
            tests=tests,
            junit_sha=junit_sha,
            archive_sha=archive_sha,
            source_review_sha=source_review_sha,
            archive_path=archive_path,
            junit_path=junit_path,
            source_review_path=source_review_path,
            smoke_supervisor_path=smoke_supervisor_path,
            smoke_complete_path=smoke_complete_path,
            host_review_path=host_review_path,
            host_archive_path=host_archive_path,
            host_tests_path=host_tests_path,
            now_unix=now_unix)

        # Final readback belongs inside the guarded lifecycle (requirement 6).
        # Revalidate immutable review/job/archive/source after context exit.
        readback = readback_dispatch_receipts(
            attempt_path=attempt_path,
            events_path=events_path,
            expected_attempt_id=attempt_id,
            expected_review_sha256=expected_review_sha256,
            expected_archive_sha256=archive_sha,
            expected_host_module_sha256=gates['host_module_sha256'],
            expected_host_evidence=gates['host_evidence'],
            expected_host_dispatch_evidence=six)
        record = readback['record']
        require(record.get('app_id') == transport_result['app_id'],
                'readback app_id disagrees with transport result')
        require(record.get('function_call_id')
                == transport_result['function_call_id'],
                'readback function_call_id disagrees with transport result')
        require(record.get('review_sha256') == expected_review_sha256,
                'readback review_sha256 drifted after context exit')
        require(record.get('immutable_archive_sha256') == archive_sha,
                'readback archive digest drifted after context exit')
        require(record.get('job') == c.JOB and record.get('execution') == c.NAME,
                'readback job/execution drifted after context exit')
        require(record.get('host_evidence') == gates['host_evidence'],
                'readback host_evidence drifted')
        require(record.get('host_dispatch_evidence') == six,
                'readback host_dispatch_evidence drifted')

        return {
            'submitted': True,
            'status': 'synthetic_submitted_pending_supervisor',
            'execution': c.NAME,
            'job': c.JOB,
            'attempt_id': attempt_id,
            'attempt_path': str(attempt_path),
            'events_path': str(events_path),
            'app_id': transport_result['app_id'],
            'function_call_id': transport_result['function_call_id'],
            'synthetic': True,
            'launch_approval': False,
            'paid_submission': False,
            'completion_claimed': False,
            'training_claimed': False,
            'audit_claimed': False,
            'transport': transport_result,
            'readback': readback,
            'host_dispatch': six,
            'receipt_sink': receipt_sink.name,
        }
    except Exception as exc:
        observed = dict(getattr(exc, 'observed_ids', {}) or {})
        if transport_result is not None:
            if observed.get('app_id') in (None, ''):
                observed['app_id'] = transport_result.get('app_id')
            if observed.get('function_call_id') in (None, ''):
                observed['function_call_id'] = transport_result.get(
                    'function_call_id')
        if not hasattr(exc, 'observed_ids'):
            exc.observed_ids = dict(observed)
        else:
            for key, value in observed.items():
                if exc.observed_ids.get(key) in (None, '', 0, False):
                    exc.observed_ids[key] = value
        _persist_failure_state(
            attempt_path=attempt_path,
            events_path=events_path,
            expected_attempt_id=attempt_id,
            exc=exc,
            observed=observed)
        try:
            failure_readback = readback_dispatch_receipts(
                attempt_path=attempt_path,
                events_path=events_path,
                expected_attempt_id=attempt_id)
            exc.readback = failure_readback
            # Successful IDs must not read as completion after failure.
            require(failure_readback['record'].get('status')
                    != 'synthetic_submitted_pending_supervisor',
                    'failure must not leave success status on disk')
            require(failure_readback['record'].get('status')
                    == 'uncertain_pending_reconciliation',
                    'failure must leave uncertain_pending_reconciliation on disk')
        except Exception as read_exc:
            if not hasattr(exc, 'secondary_failures'):
                exc.secondary_failures = []
            exc.secondary_failures.append(
                'readback:' + tr.bound_exc_text(read_exc))
        raise

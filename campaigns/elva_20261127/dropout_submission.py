"""Host-side ordinary_dropout_v1 submission orchestration.

Durable local attempt lifecycle with a strict provider boundary. This module is
NOT a scientific image dependency and must not be appended to the frozen exact20
packaging allowlist. Importing it launches nothing and writes nothing.

This lease exercises the lifecycle with fake adapters only. Real provider SDK
import/build/spawn remains deferred behind every gate and is never the default
execution path here. Host must not double-reserve/settle the campaign ledger —
wrapper owns cloud reservation. Runtime budget authority is reviewed budget_v3
150/140/10; unamended 100-ledgers fail closed. Remote ledger not mutated here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tarfile
import time
import uuid
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import launch_dropout as launch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'campaigns' / 'elva_20261127' / 'run_outputs'
EXPECTED_REPO = launch.EXPECTED_REPO

HOST_MODULE_REL = 'campaigns/elva_20261127/dropout_submission.py'
HOST_TESTS_REL = 'tests/test_dropout_submission.py'
ATTEMPT_NAME = f'{c.NAME}_submission_attempt.json'
ATTEMPT_EVENTS_NAME = f'{c.NAME}_submission_events.jsonl'
HOST_REVIEW_STATUS = 'host_submission_review_passed_local_only'

FIXED_PROVIDER_SURFACE = {
    'app_name': 'umd-fibroid-elva-ordinary-dropout-v1',
    'module': 'campaigns.elva_20261127.modal_dropout',
    'entrypoint': 'launch',
    'function': 'experiment',
    'invocation': 'spawn',
    'gpu': 'A10G',
    'cpu': (4, 4),
    'memory_mib': (16384, 16384),
    'retries': 0,
    'timeout_seconds': c.TIMEOUT,
    'startup_seconds': c.STARTUP,
    'include_source': False,
    'volume_id': c.VOLUME_ID,
    'data_volume': 'umd-fibroid',
    'output_volume': 'umd-fibroid-elva-runs',
    'wandb_entity': 'elvayu-stanford-university',
    'wandb_project': 'umd-fibroid',
    'packaging_candidate_count': 21,
    'base_source_file_count': 19,
}

APP_ID_RE = re.compile(r'^ap-[A-Za-z0-9]+$')
FUNCTION_CALL_ID_RE = re.compile(r'^fc-[A-Za-z0-9]+$')
RAW_ID_MAX_LEN = 128
RAW_DIAG_TYPE_MAX = 32
HOST_ARCHIVE_EXPECTED_FILES = frozenset({HOST_MODULE_REL, HOST_TESTS_REL})

ALLOWED_OBSERVATION_PROVENANCE = frozenset({
    'synthetic_test_fixture',
    'live_observed_not_authority',
    # Explicit inert exercise of the live control-flow path — never live authority.
    'injected_live_path_test',
})

MISSING_PRODUCTION_GATES = (
    'live_fresh_idle_app_ledger_output_checks',
    'full_repository_tests_and_independent_source_review',
    'final_immutable_production_archive_external_review',
    'explicit_numeric_budget_amendment_if_approved',
    'real_provider_submission_integration_review',
    'durable_new_app_functioncall_identity_under_live_authority',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def host_module_sha256():
    """External binding digest for this host module (not a self-hash constant)."""
    return file_sha(REPO / HOST_MODULE_REL)


def fsync_fd(fd):
    os.fsync(fd)


def fsync_path(path):
    path = Path(path)
    fd = os.open(str(path), os.O_RDONLY)
    try:
        fsync_fd(fd)
    finally:
        os.close(fd)


def fsync_parent(path):
    fsync_path(Path(path).parent)


def require_absent(path, label):
    """Reuse accepted launcher lexical absent/ancestor checks (no resolve alias)."""
    return launch.require_absent_destination(path, label)


def exclusive_write_bytes(path, data: bytes, *, label='exclusive path'):
    """Atomic exclusive claim: O_CREAT|O_EXCL, then fsync file + parent."""
    path = Path(path)
    require(path.is_absolute(), f'{label} must be absolute')
    launch.refuse_symlink_ancestors(path, label)
    if path.exists() or path.is_symlink():
        raise FileExistsError(
            f'{label} exclusive create failed; existing owner retained: {path}')
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(path), flags, 0o644)
    except FileExistsError as exc:
        raise FileExistsError(
            f'{label} exclusive create failed; existing owner retained: {path}'
        ) from exc
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        fsync_fd(fd)
    finally:
        os.close(fd)
    fsync_parent(path)
    return path


def exclusive_write_json(path, payload, *, label='exclusive json'):
    raw = (json.dumps(payload, sort_keys=True, indent=2) + '\n').encode()
    return exclusive_write_bytes(path, raw, label=label)


def rewrite_owned_json(path, payload, *, expected_attempt_id):
    """Atomic owned update: staged+fsynced snapshot, then replace.

    Never O_TRUNC the durable claim in place. Failed partial staging files are
    retained for diagnosis; the prior durable claim/events stay untouched.
    """
    path = Path(path)
    launch.require_nonsymlink_file(path, 'owned attempt')
    current = json.loads(path.read_text())
    require(current.get('attempt_id') == expected_attempt_id,
            'attempt ownership lost; refuse overwrite of foreign claim')
    require(type(payload) is dict
            and payload.get('attempt_id') == expected_attempt_id,
            'rewrite payload must retain the same attempt identity')
    raw = (json.dumps(payload, sort_keys=True, indent=2) + '\n').encode()
    staging = path.parent / f'{path.name}.partial.{uuid.uuid4().hex}'
    # Leave staging in place on any failure (preserve failed partial snapshot).
    exclusive_write_bytes(staging, raw, label='attempt rewrite staging')
    current = json.loads(path.read_text())
    require(current.get('attempt_id') == expected_attempt_id,
            'attempt ownership lost before atomic replace; prior claim retained')
    os.replace(str(staging), str(path))
    fsync_path(path)
    fsync_parent(path)
    return payload


def append_event(events_path, event):
    """Append-only immutable receipt line with fsync; refuse ancestor aliases."""
    events_path = Path(events_path)
    require(events_path.is_absolute(), 'events path must be absolute')
    launch.refuse_symlink_ancestors(events_path, 'submission events')
    if events_path.exists() or events_path.is_symlink():
        launch.require_nonsymlink_file(events_path, 'submission events')
    else:
        parent = events_path.parent
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        launch.require_nonsymlink_directory(parent, 'events parent')
        exclusive_write_bytes(events_path, b'', label='submission events')
    line = json.dumps(event, sort_keys=True, separators=(',', ':')) + '\n'
    with events_path.open('a', encoding='utf-8') as handle:
        handle.write(line)
        handle.flush()
        fsync_fd(handle.fileno())
    fsync_parent(events_path)
    return event


def require_observation_provenance(freshness):
    require(type(freshness) is dict, 'freshness snapshot required')
    provenance = freshness.get('observation_provenance')
    require(provenance in ALLOWED_OBSERVATION_PROVENANCE,
            'freshness.observation_provenance required '
            '(synthetic_test_fixture|live_observed_not_authority|'
            'injected_live_path_test)')
    require(freshness.get('live_authority') is not True,
            'freshness must not claim live_authority')
    return provenance


def require_fixed_provider_surface(surface):
    require(type(surface) is dict, 'provider surface required')
    require(surface == FIXED_PROVIDER_SURFACE,
            'Provider surface must equal fixed ordinary_dropout_v1 identity')
    return surface


def require_fixed_image_identity(*, packaging_source_files, source_files):
    require(type(source_files) is dict and set(source_files) == set(c.FILES)
            and len(source_files) == 19,
            'Base review source_files must remain exact base 19')
    require(type(packaging_source_files) is dict
            and set(packaging_source_files) == set(pkg.packaging_candidate_rels())
            and len(packaging_source_files) == 21,
            'Packaging image map must remain exact 21')
    require(HOST_MODULE_REL not in packaging_source_files
            and HOST_MODULE_REL not in source_files
            and HOST_TESTS_REL not in packaging_source_files
            and HOST_TESTS_REL not in source_files,
            'Host submission module/tests must not enter frozen image/source allowlists')
    require(c.RESOURCES['gpu'] == 'A10G'
            and c.RESOURCES['cpu_max'] == 4
            and c.RESOURCES['ram_max_mib'] == 16384
            and c.RESOURCES['retries'] == 0,
            'Fixed A10G/4CPU/16GiB/retries0 resources required')
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved budget_v3 150/140/10 required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 must remain unchanged')
    return True


def verify_host_submission_evidence(
        *,
        host_review_path,
        host_archive_path,
        host_tests_path,
        host_module_path=None):
    """Byte-verify separate host review/archive/tests. Not old scientific review.

    Archive binds host module + accepted own host tests only. Review sits outside
    the archive and references those digests — no circular self-hash. Host test
    bytes must match the actual own test source, not an arbitrary caller file.
    """
    require(host_review_path is not None,
            'host submission review evidence required')
    require(host_archive_path is not None,
            'host submission archive evidence required')
    require(host_tests_path is not None,
            'host submission tests evidence required')
    module_path = Path(host_module_path) if host_module_path is not None else (
        REPO / HOST_MODULE_REL)
    accepted_tests_path = REPO / HOST_TESTS_REL
    review_path = launch.require_nonsymlink_file(host_review_path, 'host review')
    archive_path = launch.require_nonsymlink_file(host_archive_path, 'host archive')
    tests_path = launch.require_nonsymlink_file(host_tests_path, 'host tests')
    module_path = launch.require_nonsymlink_file(module_path, 'host module')
    accepted_tests_path = launch.require_nonsymlink_file(
        accepted_tests_path, 'accepted own host tests')

    module_bytes = module_path.read_bytes()
    accepted_tests_bytes = accepted_tests_path.read_bytes()
    supplied_tests_bytes = tests_path.read_bytes()
    require(supplied_tests_bytes == accepted_tests_bytes,
            'host test source bytes must match accepted own host test source')
    module_digest = hashlib.sha256(module_bytes).hexdigest()
    tests_digest = hashlib.sha256(accepted_tests_bytes).hexdigest()
    archive_digest = file_sha(archive_path)
    note = json.loads(review_path.read_text())
    require(note.get('status') == HOST_REVIEW_STATUS,
            'host submission review status mismatch')
    require(note.get('execution') == c.NAME and note.get('job') == c.JOB,
            'host submission review execution/job mismatch')
    require(note.get('host_module_rel') == HOST_MODULE_REL,
            'host submission review module rel mismatch')
    require(note.get('host_tests_rel') == HOST_TESTS_REL,
            'host submission review tests rel mismatch')
    require(note.get('host_module_sha256') == module_digest,
            'host submission review module digest mismatch vs actual bytes')
    require(note.get('host_tests_sha256') == tests_digest,
            'host submission review tests digest mismatch vs accepted own tests')
    require(note.get('host_archive_sha256') == archive_digest,
            'host submission review archive digest mismatch vs actual bytes')
    require(note.get('launch_approval') is False,
            'host submission review must not grant launch_approval')
    require(note.get('paid_submission') is False,
            'host submission review must not claim paid_submission')
    require(note.get('binds_old_scientific_image_allowlist') is False,
            'host review must not pretend to amend frozen 20/18 maps')
    if note.get('synthetic_fixture') is True:
        require(note.get('observation_provenance') == 'synthetic_test_fixture',
                'synthetic host evidence must be explicitly labeled')

    try:
        tar = tarfile.open(archive_path, 'r:gz')
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ValueError(f'host submission archive must be gzipped tar: {exc}') from exc
    with tar:
        # Validate ALL members (dirs/files/types/duplicates/traversal) via
        # accepted launcher layout inspector — not isfile()-only filtering.
        file_members, _dirs = launch.inspect_archive_member_layout(
            tar, HOST_ARCHIVE_EXPECTED_FILES)
        for info in file_members:
            extracted = tar.extractfile(info)
            require(extracted is not None,
                    f'host archive member unreadable: {info.name}')
            payload = extracted.read()
            bare = launch.normalize_archive_member_name(info.name)
            if bare == HOST_MODULE_REL:
                require(payload == module_bytes
                        and hashlib.sha256(payload).hexdigest() == module_digest,
                        'host archive module bytes mismatch')
            else:
                require(payload == accepted_tests_bytes
                        and hashlib.sha256(payload).hexdigest() == tests_digest,
                        'host archive tests bytes mismatch vs accepted own tests')
    return {
        'host_module_sha256': module_digest,
        'host_tests_sha256': tests_digest,
        'host_archive_sha256': archive_digest,
        'host_review_sha256': file_sha(review_path),
        'synthetic_fixture': bool(note.get('synthetic_fixture')),
        'launch_approval': False,
    }


class ProviderAdapter:
    """Provider boundary. Tests inject fakes; real SDK must stay deferred."""

    name = 'provider_adapter'

    def submit(self, *, review_json, expected_review_sha256, surface):
        raise NotImplementedError


class FakeProviderAdapter(ProviderAdapter):
    """Inert fake adapter for offline lifecycle tests. Never imports Modal."""

    name = 'fake_provider_adapter'

    def __init__(self, *, app_id='ap-fakeSyntheticOrdinary01',
                 function_call_id='fc-fakeSyntheticOrdinary01',
                 fail_before_dispatch=False,
                 fail_after_ids=False,
                 response=None):
        self.app_id = app_id
        self.function_call_id = function_call_id
        self.fail_before_dispatch = fail_before_dispatch
        self.fail_after_ids = fail_after_ids
        self.response = response
        self.calls = []

    def submit(self, *, review_json, expected_review_sha256, surface):
        require('modal' not in sys.modules,
                'FakeProviderAdapter must not run with modal loaded')
        require_fixed_provider_surface(surface)
        require(type(review_json) is str and review_json,
                'review_json required')
        require(c.valid_hash(expected_review_sha256),
                'expected_review_sha256 required')
        require(hashlib.sha256(review_json.encode()).hexdigest()
                == expected_review_sha256,
                'review_json hash mismatch before fake dispatch')
        self.calls.append({
            'review_sha256': expected_review_sha256,
            'surface': dict(surface),
        })
        if self.fail_before_dispatch:
            raise RuntimeError('FAKE_PROVIDER_FAIL_BEFORE_DISPATCH')
        payload = self.response or {
            'submitted': True,
            'execution': c.NAME,
            'job': c.JOB,
            'app_id': self.app_id,
            'function_call_id': self.function_call_id,
            'synthetic': True,
            'launch_approval': False,
        }
        return dict(payload)


class DeferredRealProviderAdapter(ProviderAdapter):
    """Real SDK path remains locked on the offline fake orchestration API.

    Truthful live wiring lives in ``dropout_live_submission`` under complete
    evidence; this adapter must never be unlocked via token/monkeypatch here.
    """

    name = 'deferred_real_provider_adapter'

    def __init__(self, *, unlock_token=None):
        self.unlock_token = unlock_token

    def submit(self, *, review_json, expected_review_sha256, surface):
        require(False,
                'DeferredRealProviderAdapter stays locked on the offline API; '
                'use FakeProviderAdapter for synthetic tests, or the distinct '
                'dropout_live_submission live entry with complete evidence')


def validate_submission_gates(
        *,
        review,
        source_files,
        packaging_source_files,
        packaging_helper_sha256,
        ledger,
        apps,
        campaign_root,
        source_root,
        proposal,
        tests,
        junit_sha,
        archive_sha,
        source_review_sha,
        freshness,
        archive_path,
        junit_path,
        source_review_path,
        smoke_supervisor_path,
        smoke_complete_path,
        host_review_path,
        host_archive_path,
        host_tests_path,
        provider_surface=None,
        now_unix=None):
    """All gates before creating an attempt or touching a provider adapter."""
    require('modal' not in sys.modules,
            'validate_submission_gates must not run with modal loaded')
    require_observation_provenance(freshness)
    require_fixed_image_identity(
        packaging_source_files=packaging_source_files,
        source_files=source_files)
    surface = require_fixed_provider_surface(
        provider_surface if provider_surface is not None else FIXED_PROVIDER_SURFACE)

    # Budget must refuse current measured ledger before attempt/provider.
    c.check_budget_capacity(
        ledger, output_exists=c.output_identity_present(campaign_root))

    host_evidence = verify_host_submission_evidence(
        host_review_path=host_review_path,
        host_archive_path=host_archive_path,
        host_tests_path=host_tests_path)

    prelaunch = launch.prelaunch_validation(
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
        now_unix=now_unix)
    require(prelaunch.get('launch_approval') is False,
            'prelaunch must not grant launch_approval')
    return {
        'prelaunch': prelaunch,
        'provider_surface': surface,
        'host_evidence': host_evidence,
        'host_module_sha256': host_evidence['host_module_sha256'],
        'observation_provenance': freshness['observation_provenance'],
        'launch_approval': False,
        'paid_submission': False,
    }


def create_attempt_identity(*, output_dir, review_sha256, archive_sha256,
                            host_module_digest, observation_provenance,
                            host_evidence=None):
    """Exclusive durable attempt record BEFORE provider dispatch."""
    output_dir = launch.require_nonsymlink_directory(output_dir, 'output_dir')
    attempt_path = output_dir / ATTEMPT_NAME
    events_path = output_dir / ATTEMPT_EVENTS_NAME
    # Lexical absent/ancestor checks first (accepted launcher helpers).
    require_absent(attempt_path, 'submission attempt')
    require_absent(events_path, 'submission events')

    attempt_id = f'attempt-{uuid.uuid4().hex}'
    record = {
        'status': 'attempt_created_pending_provider',
        'attempt_id': attempt_id,
        'execution': c.NAME,
        'job': c.JOB,
        'review_sha256': review_sha256,
        'immutable_archive_sha256': archive_sha256,
        'host_module_rel': HOST_MODULE_REL,
        'host_module_sha256': host_module_digest,
        'host_evidence': host_evidence,
        'provider_surface': FIXED_PROVIDER_SURFACE,
        'observation_provenance': observation_provenance,
        'app_id': None,
        'function_call_id': None,
        'raw_returned_app_id': None,
        'raw_returned_function_call_id': None,
        'validated_provider_identity': False,
        'launch_approval': False,
        'supervisor_acceptance': False,
        'paid_submission': False,
        'synthetic': None,
        'completion_claimed': False,
        'training_claimed': False,
        'audit_claimed': False,
        'ledger_mutated_by_host': False,
        'created_unix': time.time(),
        'missing_production_gates': list(MISSING_PRODUCTION_GATES),
    }
    # Exclusive ownership claim — racing owner retained on FileExistsError.
    exclusive_write_json(attempt_path, record, label='submission attempt')
    append_event(events_path, {
        'event': 'attempt_created',
        'attempt_id': attempt_id,
        'status': record['status'],
        'unix': record['created_unix'],
    })
    # Record + parent already fsynced by exclusive_write; re-fsync before return.
    fsync_path(attempt_path)
    fsync_parent(attempt_path)
    return {
        'attempt_path': attempt_path,
        'events_path': events_path,
        'record': record,
    }


def _bounded_error_preview(value):
    """Keep refusal messages bounded; never embed oversized/nested payloads."""
    if type(value) is not str:
        return f'<{type(value).__name__[:RAW_DIAG_TYPE_MAX]}>'
    if len(value) <= RAW_ID_MAX_LEN:
        return value
    return f'{value[:RAW_ID_MAX_LEN]}…(len={len(value)})'


def require_bounded_provider_id(value, *, field, pattern):
    """Accept only real bounded strings that match identity regex.

    Do not ``str()`` arbitrary objects. Oversized raw responses cannot be
    re-promoted to validated job identity.
    """
    if type(value) is not str:
        raise ValueError(
            f'Invalid {field}: identity must be actual str, not '
            f'{type(value).__name__[:RAW_DIAG_TYPE_MAX]}')
    if len(value) > RAW_ID_MAX_LEN:
        raise ValueError(
            f'Invalid {field}: length {len(value)} exceeds bounded '
            f'identity max {RAW_ID_MAX_LEN}; '
            f'preview={_bounded_error_preview(value)}')
    if pattern.fullmatch(value) is None:
        raise ValueError(
            f'Invalid {field}: {_bounded_error_preview(value)}')
    return value


def bind_provider_ids(record, *, app_id, function_call_id):
    app_id = require_bounded_provider_id(
        app_id, field='app_id', pattern=APP_ID_RE)
    function_call_id = require_bounded_provider_id(
        function_call_id, field='function_call_id', pattern=FUNCTION_CALL_ID_RE)
    require(record.get('app_id') in (None, app_id),
            'app_id already bound to a different value')
    require(record.get('function_call_id') in (None, function_call_id),
            'function_call_id already bound to a different value')
    record = dict(record)
    record['app_id'] = app_id
    record['function_call_id'] = function_call_id
    record['validated_provider_identity'] = True
    return record


def bound_raw_identity_value(value, *, field):
    """Retain only bounded string identity diagnostics; never nest/huge blobs."""
    meta = {'field': field}
    if type(value) is not str:
        meta['invalid'] = True
        meta['reason'] = 'non_string_type'
        meta['observed_type'] = type(value).__name__[:RAW_DIAG_TYPE_MAX]
        return None, meta
    if len(value) > RAW_ID_MAX_LEN:
        meta['truncated'] = True
        meta['original_length'] = len(value)
        meta['retained_prefix_length'] = RAW_ID_MAX_LEN
        return value[:RAW_ID_MAX_LEN], meta
    return value, None


def preserve_raw_returned_ids(record, response):
    """Keep bounded raw returned IDs even when response metadata is rejected.

    Malformed/truncated diagnostics are never treated as validated job identity.
    """
    record = dict(record)
    diagnostics = []
    if type(response) is not dict:
        diagnostics.append({
            'invalid': True,
            'reason': 'non_dict_response',
            'observed_type': type(response).__name__[:RAW_DIAG_TYPE_MAX],
        })
        record['raw_id_diagnostics'] = diagnostics
        return record
    if 'app_id' in response:
        bounded, meta = bound_raw_identity_value(
            response.get('app_id'), field='app_id')
        record['raw_returned_app_id'] = bounded
        if meta is not None:
            diagnostics.append(meta)
    if 'function_call_id' in response:
        bounded, meta = bound_raw_identity_value(
            response.get('function_call_id'), field='function_call_id')
        record['raw_returned_function_call_id'] = bounded
        if meta is not None:
            diagnostics.append(meta)
    if diagnostics:
        record['raw_id_diagnostics'] = diagnostics
    # Never imply validated identity from raw diagnostics alone.
    record['validated_provider_identity'] = False
    return record


def orchestrate_submission(
        *,
        provider,
        output_dir,
        review,
        source_files,
        packaging_source_files,
        packaging_helper_sha256,
        ledger,
        apps,
        campaign_root,
        source_root,
        proposal,
        tests,
        junit_sha,
        archive_sha,
        source_review_sha,
        freshness,
        archive_path,
        junit_path,
        source_review_path,
        smoke_supervisor_path,
        smoke_complete_path,
        host_review_path=None,
        host_archive_path=None,
        host_tests_path=None,
        review_json=None,
        expected_review_sha256=None,
        now_unix=None):
    """Full host lifecycle with injected provider adapter.

    Fake-only in this lease. Does not mutate live ledger. Does not claim
    training/audit completion. Second call with existing attempt fails closed.
    """
    require(isinstance(provider, FakeProviderAdapter),
            'This offline lease only permits FakeProviderAdapter')

    secondary = []
    attempt = None
    dispatched = False
    record = None
    try:
        gates = validate_submission_gates(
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

        if review_json is None:
            review_json = json.dumps(review, sort_keys=True, separators=(',', ':'))
        if expected_review_sha256 is None:
            expected_review_sha256 = hashlib.sha256(
                review_json.encode()).hexdigest()
        require(hashlib.sha256(review_json.encode()).hexdigest()
                == expected_review_sha256,
                'review_json/expected_review_sha256 mismatch')
        require(json.loads(review_json) == review,
                'review object and review_json disagree')

        attempt = create_attempt_identity(
            output_dir=output_dir,
            review_sha256=expected_review_sha256,
            archive_sha256=archive_sha,
            host_module_digest=gates['host_module_sha256'],
            observation_provenance=gates['observation_provenance'],
            host_evidence=gates['host_evidence'])
        record = dict(attempt['record'])
        attempt_path = attempt['attempt_path']
        events_path = attempt['events_path']
        attempt_id = record['attempt_id']

        append_event(events_path, {
            'event': 'provider_dispatch_begin',
            'attempt_id': attempt_id,
            'provider': provider.name,
            'unix': time.time(),
        })
        dispatched = True
        response = provider.submit(
            review_json=review_json,
            expected_review_sha256=expected_review_sha256,
            surface=FIXED_PROVIDER_SURFACE)

        # Preserve raw returned IDs immediately for reconciliation, before
        # accepting response metadata as this job's validated identity.
        record = preserve_raw_returned_ids(record, response)
        if (record.get('raw_returned_app_id') is not None
                or record.get('raw_returned_function_call_id') is not None
                or record.get('raw_id_diagnostics')):
            record['status'] = 'uncertain_pending_reconciliation'
            try:
                rewrite_owned_json(
                    attempt_path, record, expected_attempt_id=attempt_id)
                append_event(events_path, {
                    'event': 'raw_returned_ids_preserved',
                    'attempt_id': attempt_id,
                    'raw_returned_app_id': record.get('raw_returned_app_id'),
                    'raw_returned_function_call_id': record.get(
                        'raw_returned_function_call_id'),
                    'raw_id_diagnostics': record.get('raw_id_diagnostics'),
                    'validated_provider_identity': False,
                    'unix': time.time(),
                })
            except Exception as persist_exc:
                secondary.append(
                    f'raw_id_persist:{type(persist_exc).__name__}: {persist_exc}')

        require(type(response) is dict, 'provider response dict required')
        require(response.get('submitted') is True,
                'provider response missing submitted=true')
        require(response.get('execution') == c.NAME
                and response.get('job') == c.JOB,
                'provider response execution/job identity mismatch')
        require(response.get('launch_approval') is False,
                'provider must not grant launch_approval')

        record = bind_provider_ids(
            record,
            app_id=response.get('app_id'),
            function_call_id=response.get('function_call_id'))
        try:
            record['status'] = 'ids_bound_pending_receipt'
            record['synthetic'] = bool(response.get('synthetic'))
            rewrite_owned_json(
                attempt_path, record, expected_attempt_id=attempt_id)
            append_event(events_path, {
                'event': 'provider_ids_bound',
                'attempt_id': attempt_id,
                'app_id': record['app_id'],
                'function_call_id': record['function_call_id'],
                'validated_provider_identity': True,
                'unix': time.time(),
            })
        except Exception as persist_exc:
            secondary.append(
                f'id_persist:{type(persist_exc).__name__}: {persist_exc}')
            record['status'] = 'uncertain_pending_reconciliation'
            record['persistence_error'] = str(persist_exc)
            try:
                rewrite_owned_json(
                    attempt_path, record, expected_attempt_id=attempt_id)
            except Exception as secondary_persist:
                secondary.append(
                    f'secondary_persist:{type(secondary_persist).__name__}: '
                    f'{secondary_persist}')
            err = RuntimeError(
                'Provider IDs returned but durable receipt persistence failed; '
                'inspect, NEVER retry/spawn again')
            err.secondary_failures = list(secondary)
            err.attempt_record = record
            raise err from persist_exc

        require(response.get('synthetic') is True,
                'Non-synthetic provider response refused in this offline lease')
        record['status'] = 'synthetic_submitted_pending_audit'
        record['completion_claimed'] = False
        record['training_claimed'] = False
        record['audit_claimed'] = False
        record['paid_submission'] = False
        record['launch_approval'] = False
        # Early raw-receipt errors must survive even if later writes recover.
        if secondary:
            record['secondary_failures'] = list(secondary)
            record['receipt_error_free'] = False
        else:
            record['receipt_error_free'] = True
        rewrite_owned_json(attempt_path, record, expected_attempt_id=attempt_id)
        append_event(events_path, {
            'event': 'synthetic_submitted_pending_audit',
            'attempt_id': attempt_id,
            'app_id': record['app_id'],
            'function_call_id': record['function_call_id'],
            'secondary_failures': list(secondary) if secondary else [],
            'unix': time.time(),
        })
        result = {
            'status': record['status'],
            'attempt_id': attempt_id,
            'attempt_path': str(attempt_path),
            'events_path': str(events_path),
            'app_id': record['app_id'],
            'function_call_id': record['function_call_id'],
            'synthetic': True,
            'launch_approval': False,
            'paid_submission': False,
            'completion_claimed': False,
            'training_claimed': False,
            'audit_claimed': False,
            'ledger_mutated_by_host': False,
            'provider_calls': len(getattr(provider, 'calls', [])),
            'missing_production_gates': list(MISSING_PRODUCTION_GATES),
            'receipt_error_free': not bool(secondary),
            'record': record,
        }
        if secondary:
            result['secondary_failures'] = list(secondary)
        return result
    except Exception as exc:
        if attempt is not None and record is not None:
            attempt_id = record.get('attempt_id')
            if record.get('raw_returned_app_id') or record.get(
                    'raw_returned_function_call_id') or record.get('function_call_id'):
                record['status'] = 'uncertain_pending_reconciliation'
            elif dispatched:
                record['status'] = 'provider_dispatch_failed_uncertain'
            else:
                record['status'] = 'attempt_failed_before_provider'
            record['error'] = {
                'type': type(exc).__name__,
                'message': str(exc),
            }
            if secondary:
                record['secondary_failures'] = list(secondary)
            try:
                rewrite_owned_json(
                    attempt['attempt_path'], record,
                    expected_attempt_id=attempt_id)
                append_event(attempt['events_path'], {
                    'event': 'attempt_failure_recorded',
                    'attempt_id': attempt_id,
                    'status': record['status'],
                    'unix': time.time(),
                })
            except Exception as write_exc:
                secondary.append(
                    f'failure_record:{type(write_exc).__name__}: {write_exc}')
                if not hasattr(exc, 'secondary_failures'):
                    exc.secondary_failures = []
                exc.secondary_failures.extend(secondary)
        if secondary and not hasattr(exc, 'secondary_failures'):
            exc.secondary_failures = list(secondary)
        if record is not None and not hasattr(exc, 'attempt_record'):
            exc.attempt_record = record
        raise

"""Fixed ordinary_dropout_v1 provider transport — inert doubles only.

Separately reviewed host component. NOT part of the frozen exact20 scientific
image / exact18 base maps. Importing this module launches nothing and writes
nothing.

Implements actual SDK control-flow ordering (app.run → app_id receipt →
experiment.spawn once → FunctionCall.object_id receipt) against an explicitly
injected loader and receipt sink. No default live Modal loader, unlock token,
or automatically reachable live import. Does not unlock Fake-only
``orchestrate_submission``.

Runtime budget authority is reviewed budget_v3 150/140/10; frozen budget_v2
remains for historical checks. No network/remote ledger mutation/MRI.
"""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import AbstractContextManager
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import launch_dropout as launch

REPO = Path(__file__).resolve().parents[2]
TRANSPORT_MODULE_REL = 'campaigns/elva_20261127/dropout_provider_transport.py'
TRANSPORT_TESTS_REL = 'tests/test_dropout_provider_transport.py'
WRAPPER_MODULE = 'campaigns.elva_20261127.modal_dropout'
WRAPPER_REL = 'campaigns/elva_20261127/modal_dropout.py'
TRANSPORT_CLAIM_NAME = f'{c.NAME}_transport_claim.json'
PRISTINE_ATTEMPT_STATUS = 'attempt_created_pending_provider'
CLAIMED_ATTEMPT_STATUS = 'transport_claimed_pending_provider'
DIAG_TEXT_LIMIT = 240

FIXED_TRANSPORT = {
    'app_name': 'umd-fibroid-elva-ordinary-dropout-v1',
    'module': WRAPPER_MODULE,
    'entrypoint': 'launch',
    'function': 'experiment',
    'invocation': 'spawn',
    'environment_name': 'main',
    'detach': True,
    'interactive': False,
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
    'packaging_candidate_count': 21,
    'base_source_file_count': 19,
}

REQUIRED_RUN_KWARGS = {
    'detach': True,
    'interactive': False,
    'environment_name': 'main',
}

# Grounded markers from the frozen wrapper source (not fake .kwargs).
WRAPPER_SOURCE_MARKERS = (
    "modal.App('umd-fibroid-elva-ordinary-dropout-v1'",
    'include_source=False',
    "gpu='A10G'",
    'cpu=(4, 4)',
    'memory=(16384, 16384)',
    'retries=0',
    "Secret.from_name('wandb')",
    "Volume.from_name('umd-fibroid')",
    "Volume.from_name('umd-fibroid-elva-runs')",
    'read_only=True',
    'def experiment(',
    'experiment.spawn',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transport_module_sha256():
    return file_sha(REPO / TRANSPORT_MODULE_REL)


def bound_preview(value, *, limit=DIAG_TEXT_LIMIT):
    if type(value) is not str:
        return f'<{type(value).__name__[:sub.RAW_DIAG_TYPE_MAX]}>'
    if len(value) <= limit:
        return value
    return f'{value[:limit]}…(len={len(value)})'


def bound_exc_text(exc):
    return bound_preview(f'{type(exc).__name__}: {exc}')


class SdkModuleLoader:
    """Caller-injected loader. Subclasses/tests must not hide a live import default."""

    name = 'sdk_module_loader'

    def load(self, *, expected_module, expected_source_digest, expected_origin_root):
        raise NotImplementedError


class ReceiptSink:
    """Caller-injected durable receipt callback. Missing sink fails closed."""

    name = 'receipt_sink'

    def persist_app_id(self, *, attempt_id, app_id, record_snapshot):
        raise NotImplementedError

    def persist_submission_ids(
            self, *, attempt_id, app_id, function_call_id, record_snapshot):
        raise NotImplementedError


class MemoryReceiptSink(ReceiptSink):
    """Inert sink for offline tests; records ordered receipts without network."""

    name = 'memory_receipt_sink'

    def __init__(self, *, fail_on=None):
        self.fail_on = fail_on
        self.app_receipts = []
        self.submission_receipts = []

    def persist_app_id(self, *, attempt_id, app_id, record_snapshot):
        if self.fail_on == 'app_id':
            raise OSError('SYNTHETIC_APP_ID_RECEIPT_FAIL')
        payload = {
            'attempt_id': attempt_id,
            'app_id': app_id,
            'record_snapshot': dict(record_snapshot),
        }
        self.app_receipts.append(payload)
        return payload

    def persist_submission_ids(
            self, *, attempt_id, app_id, function_call_id, record_snapshot):
        if self.fail_on == 'function_call_id':
            raise OSError('SYNTHETIC_FUNCTION_CALL_RECEIPT_FAIL')
        payload = {
            'attempt_id': attempt_id,
            'app_id': app_id,
            'function_call_id': function_call_id,
            'record_snapshot': dict(record_snapshot),
        }
        self.submission_receipts.append(payload)
        return payload


def require_injected_loader(loader):
    require(loader is not None, 'sdk module loader evidence required')
    require(isinstance(loader, SdkModuleLoader),
            'sdk module loader must be an explicit SdkModuleLoader injection')
    require(type(loader) is not SdkModuleLoader,
            'abstract SdkModuleLoader is not a usable live or inert loader')
    return loader


def require_injected_sink(receipt_sink):
    require(receipt_sink is not None, 'receipt sink evidence required')
    require(isinstance(receipt_sink, ReceiptSink),
            'receipt sink must be an explicit ReceiptSink injection')
    require(type(receipt_sink) is not ReceiptSink,
            'abstract ReceiptSink is not a usable receipt callback')
    return receipt_sink


def require_origin_equals_validated_source_root(expected_origin_root, source_root):
    """Loader root must be the same canonical tree prelaunch just validated.

    A substitute tree with identical exact20 campaign files but altered fibroid
    (or other unreviewed payload) is refused before any loader call.
    """
    origin_root = launch.require_nonsymlink_directory(
        expected_origin_root, 'expected_origin_root')
    validated_root = launch.require_nonsymlink_directory(
        source_root, 'validated source_root')
    require(origin_root.resolve() == validated_root.resolve(),
            'expected_origin_root must equal accepted validated source_root; '
            'substitute trees with unreviewed fibroid/content refused')
    return validated_root


def require_staged_origin_byte_binding(
        *,
        expected_origin_root,
        source_root,
        packaging_source_files,
        expected_wrapper_source_digest):
    """Refuse shadowed/stale/substitute staged origins before any loader call."""
    origin_root = require_origin_equals_validated_source_root(
        expected_origin_root, source_root)
    require(type(packaging_source_files) is dict
            and set(packaging_source_files) == set(pkg.packaging_candidate_rels()),
            'packaging_source_files must remain exact21 for origin binding')
    for relative, digest in sorted(packaging_source_files.items()):
        path = origin_root / relative
        launch.require_nonsymlink_file(path, f'staged origin:{relative}')
        require(file_sha(path) == digest,
                f'staged origin scientific source drift: {relative}')
    wrapper_path = launch.require_nonsymlink_file(
        origin_root / WRAPPER_REL, 'reviewed wrapper')
    digest = file_sha(wrapper_path)
    require(digest == expected_wrapper_source_digest,
            'wrapper source digest stale or mismatched vs expected staged digest')
    require(digest == packaging_source_files.get(WRAPPER_REL),
            'wrapper digest disagrees with validated packaging map')
    return wrapper_path, digest


def require_pristine_owned_attempt(
        attempt_path, *,
        expected_attempt_id,
        expected_review_sha256,
        expected_archive_sha256,
        expected_host_module_sha256,
        expected_host_evidence):
    """Pristine owned attempt bound to freshly validated gates; fsynced."""
    path = launch.require_nonsymlink_file(attempt_path, 'submission attempt')
    sub.fsync_path(path)
    sub.fsync_parent(path)
    raw = path.read_bytes()
    require(raw, 'submission attempt empty; undurable claim refused')
    record = json.loads(raw.decode())
    require(type(record) is dict, 'submission attempt must be object')
    require(record.get('attempt_id') == expected_attempt_id,
            'foreign or mismatched attempt_id; transport refused')
    require(record.get('execution') == c.NAME and record.get('job') == c.JOB,
            'attempt execution/job identity mismatch')
    require(record.get('status') == PRISTINE_ATTEMPT_STATUS,
            'attempt status is not pristine attempt_created_pending_provider')
    require(record.get('transport_dispatch_claimed') is not True,
            'attempt already has transport dispatch claim; repeat refused')
    require(record.get('review_sha256') == expected_review_sha256,
            'attempt review_sha256 mismatch vs validated review')
    require(record.get('immutable_archive_sha256') == expected_archive_sha256,
            'attempt archive digest mismatch vs validated gates')
    require(record.get('host_module_sha256') == expected_host_module_sha256,
            'attempt host_module_sha256 mismatch vs validated host evidence')
    require(record.get('host_evidence') == expected_host_evidence,
            'attempt host_evidence mismatch vs validated gates')
    require(record.get('raw_returned_app_id') in (None, ''),
            'attempt already has raw_returned_app_id; history refused')
    require(record.get('raw_returned_function_call_id') in (None, ''),
            'attempt already has raw_returned_function_call_id; history refused')
    require(not record.get('raw_id_diagnostics'),
            'attempt already has raw_id_diagnostics; history refused')
    require(record.get('validated_provider_identity') is not True,
            'attempt already has validated provider identity; repeat refused')
    require(record.get('function_call_id') in (None, ''),
            'attempt already bound function_call_id; repeat invocation refused')
    require(record.get('app_id') in (None, ''),
            'attempt already bound app_id; repeat invocation refused')
    require(record.get('paid_submission') is not True,
            'attempt must not claim paid_submission')
    require(record.get('launch_approval') is not True,
            'attempt must not claim launch_approval')
    claim_path = path.parent / TRANSPORT_CLAIM_NAME
    require(not claim_path.exists() and not claim_path.is_symlink(),
            'transport claim already exists; repeat invocation refused')
    return record, path


_LIFECYCLE_PERMIT_SEAL = object()

REQUIRED_HOST_EVIDENCE_KEYS = (
    'host_module_sha256',
    'host_tests_sha256',
    'host_archive_sha256',
    'host_review_sha256',
    'synthetic_fixture',
    'launch_approval',
)


def require_complete_host_evidence(host_evidence):
    """Full host evidence schema — a lone hash key is not authority."""
    require(type(host_evidence) is dict, 'host_evidence dict required')
    for key in REQUIRED_HOST_EVIDENCE_KEYS:
        require(key in host_evidence,
                f'host_evidence missing required binding:{key}')
    for key in (
            'host_module_sha256', 'host_tests_sha256',
            'host_archive_sha256', 'host_review_sha256'):
        require(type(host_evidence[key]) is str
                and c.valid_hash(host_evidence[key]),
                f'host_evidence.{key} must be a valid SHA-256')
    require(host_evidence.get('launch_approval') is False,
            'host_evidence must not grant launch_approval')
    require(type(host_evidence.get('synthetic_fixture')) is bool,
            'host_evidence.synthetic_fixture must be bool')
    return host_evidence


class _BoundLifecyclePermit:
    """Private sealed permit — not a public effect-enabling entry.

    Issued only inside ``run_fixed_provider_transport`` / live entry after those
    public paths have fully revalidated file-backed evidence. A caller dict of
    guessed hashes cannot unlock the shared lifecycle.
    """

    __slots__ = ('_seal', 'host_evidence', 'provider_mode', 'gate_attestation')

    def __init__(self, seal, *, host_evidence, provider_mode, gate_attestation):
        require(seal is _LIFECYCLE_PERMIT_SEAL,
                '_BoundLifecyclePermit is not publicly constructible')
        self._seal = seal
        self.host_evidence = dict(host_evidence)
        self.provider_mode = provider_mode
        self.gate_attestation = dict(gate_attestation)


def _issue_bound_lifecycle_permit(*, host_evidence, provider_mode, gate_attestation):
    """Private issuer used only after a public entry completed real gates."""
    require(isinstance(provider_mode, ProviderMode),
            'provider_mode must be a bound ProviderMode')
    host_evidence = require_complete_host_evidence(host_evidence)
    require(type(gate_attestation) is dict, 'gate_attestation dict required')
    require(gate_attestation.get('launch_approval') is False,
            'gate_attestation must not grant launch_approval')
    require(gate_attestation.get('host_evidence') == host_evidence,
            'gate_attestation.host_evidence must equal issued host_evidence')
    require(gate_attestation.get('host_module_sha256')
            == host_evidence['host_module_sha256'],
            'gate_attestation host_module_sha256 mismatch')
    return _BoundLifecyclePermit(
        _LIFECYCLE_PERMIT_SEAL,
        host_evidence=host_evidence,
        provider_mode=provider_mode,
        gate_attestation=gate_attestation)


def _require_bound_lifecycle_permit(lifecycle_permit, *, host_evidence, provider_mode):
    require(type(lifecycle_permit) is _BoundLifecyclePermit,
            'lifecycle_permit must be an exact private _BoundLifecyclePermit')
    require(lifecycle_permit._seal is _LIFECYCLE_PERMIT_SEAL,
            'lifecycle_permit seal invalid')
    require_complete_host_evidence(host_evidence)
    require(lifecycle_permit.host_evidence == host_evidence,
            'lifecycle_permit host_evidence mismatch')
    require(isinstance(provider_mode, ProviderMode)
            and lifecycle_permit.provider_mode is provider_mode,
            'lifecycle_permit provider_mode mismatch')
    require(lifecycle_permit.gate_attestation.get('host_evidence')
            == host_evidence,
            'lifecycle_permit gate attestation host_evidence mismatch')
    return lifecycle_permit


class ProviderMode:
    """Immutable provider-activity labels bound BEFORE claim/spawn.

    Offline synthetic, injected live-path tests, and real live paid modes are
    distinct. Labels must not be rewritten after provider activity starts.
    """

    __slots__ = (
        'kind', 'synthetic', 'paid_submission', 'injected_test_mode',
        'potential_paid_activity', 'status_on_success',
    )

    def __init__(
            self, *, kind, synthetic, paid_submission, injected_test_mode,
            potential_paid_activity, status_on_success):
        require(kind in ('synthetic', 'injected_live_path', 'live'),
                'provider mode kind refused')
        require(type(synthetic) is bool and type(paid_submission) is bool
                and type(injected_test_mode) is bool
                and type(potential_paid_activity) is bool,
                'provider mode flags must be bool')
        if kind == 'synthetic':
            require(synthetic is True and paid_submission is False
                    and injected_test_mode is False
                    and potential_paid_activity is False,
                    'offline synthetic mode flags inconsistent')
        elif kind == 'injected_live_path':
            require(synthetic is False and paid_submission is False
                    and injected_test_mode is True
                    and potential_paid_activity is True,
                    'injected live-path mode flags inconsistent')
        else:
            require(synthetic is False and paid_submission is True
                    and injected_test_mode is False
                    and potential_paid_activity is True,
                    'live paid mode flags inconsistent')
        self.kind = kind
        self.synthetic = synthetic
        self.paid_submission = paid_submission
        self.injected_test_mode = injected_test_mode
        self.potential_paid_activity = potential_paid_activity
        self.status_on_success = status_on_success

    def as_dict(self):
        return {
            'kind': self.kind,
            'synthetic': self.synthetic,
            'paid_submission': self.paid_submission,
            'injected_test_mode': self.injected_test_mode,
            'potential_paid_activity': self.potential_paid_activity,
            'status_on_success': self.status_on_success,
        }

    @staticmethod
    def offline_synthetic():
        return ProviderMode(
            kind='synthetic',
            synthetic=True,
            paid_submission=False,
            injected_test_mode=False,
            potential_paid_activity=False,
            status_on_success='synthetic_submitted_pending_supervisor')

    @staticmethod
    def injected_live_path():
        return ProviderMode(
            kind='injected_live_path',
            synthetic=False,
            paid_submission=False,
            injected_test_mode=True,
            potential_paid_activity=True,
            status_on_success='injected_live_path_pending_supervisor')

    @staticmethod
    def live_paid():
        return ProviderMode(
            kind='live',
            synthetic=False,
            paid_submission=True,
            injected_test_mode=False,
            potential_paid_activity=True,
            status_on_success='live_submitted_pending_supervisor')


def claim_transport_dispatch(
        attempt_path, record, *, expected_attempt_id, provider_mode):
    """Exclusive durable transport claim BEFORE any loader/provider activity."""
    require(isinstance(provider_mode, ProviderMode),
            'provider_mode must be a bound ProviderMode')
    attempt_path = Path(attempt_path)
    claim_path = attempt_path.parent / TRANSPORT_CLAIM_NAME
    sub.require_absent(claim_path, 'transport claim')
    claim = {
        'attempt_id': expected_attempt_id,
        'status': 'transport_dispatch_claimed',
        'execution': c.NAME,
        'job': c.JOB,
        'unix': time.time(),
        **provider_mode.as_dict(),
    }
    sub.exclusive_write_json(claim_path, claim, label='transport claim')
    updated = dict(record)
    updated['status'] = CLAIMED_ATTEMPT_STATUS
    updated['transport_dispatch_claimed'] = True
    updated['transport_claim_sha256'] = file_sha(claim_path)
    updated.update(provider_mode.as_dict())
    sub.rewrite_owned_json(
        attempt_path, updated, expected_attempt_id=expected_attempt_id)
    sub.fsync_path(claim_path)
    sub.fsync_parent(claim_path)
    return updated, claim_path


def verify_loaded_wrapper(wrapper, *, expected_module, expected_source_digest,
                          expected_wrapper_path):
    """Public SDK surface only: name/app_id/run + Function.spawn; source markers.

    ``__file__`` must be the exact reviewed WRAPPER_REL nonsymlink path — not a
    nested unreviewed copy under the tree with identical bytes.
    """
    require(wrapper is not None, 'loader returned no wrapper')
    require(getattr(wrapper, '__name__', None) == expected_module,
            f'wrapper module name mismatch: {getattr(wrapper, "__name__", None)}')
    origin = Path(getattr(wrapper, '__file__', '') or '')
    origin = launch.require_nonsymlink_file(origin, 'loaded wrapper')
    expected = launch.require_nonsymlink_file(
        expected_wrapper_path, 'reviewed wrapper path')
    require(origin.resolve() == expected.resolve(),
            'loaded wrapper.__file__ must equal exact reviewed WRAPPER_REL path; '
            'nested unreviewed paths refused')
    digest = file_sha(origin)
    require(digest == expected_source_digest,
            'wrapper source digest stale or mismatched vs expected staged digest')
    source_text = origin.read_text(encoding='utf-8')
    for marker in WRAPPER_SOURCE_MARKERS:
        require(marker in source_text,
                f'frozen wrapper declaration marker missing: {marker}')
    app = getattr(wrapper, 'app', None)
    require(app is not None, 'wrapper missing app')
    require(getattr(app, 'name', None) == FIXED_TRANSPORT['app_name'],
            'wrapper App name mismatch')
    experiment = getattr(wrapper, 'experiment', None)
    require(experiment is not None, 'wrapper missing experiment')
    require(callable(getattr(experiment, 'spawn', None)),
            'experiment.spawn required')
    require(callable(getattr(app, 'run', None)),
            'app.run context manager required')
    return {
        'wrapper': wrapper,
        'app': app,
        'experiment': experiment,
        'origin': origin,
        'source_digest': digest,
    }


def _capture_app_id(app):
    app_id = getattr(app, 'app_id', None)
    if callable(app_id):
        app_id = app_id()
    return app_id


def _safe_capture_app_id(app, secondary):
    """Lookup failures are secondary only — never mask the original error."""
    try:
        return _capture_app_id(app)
    except Exception as lookup_exc:
        secondary.append('app_id_lookup:' + bound_exc_text(lookup_exc))
        return None


def _bind_partial_app_id(raw_id, observed):
    if raw_id is None:
        return None
    try:
        app_id = sub.require_bounded_provider_id(
            raw_id, field='app_id', pattern=sub.APP_ID_RE)
    except ValueError:
        observed['app_id'] = None
        observed['app_id_invalid'] = bound_preview(raw_id)
        return None
    observed['app_id'] = app_id
    return app_id


def _persist_partial_app_receipt(
        *, receipt_sink, attempt_id, app_id, record, secondary):
    snapshot = dict(record)
    snapshot['raw_returned_app_id'] = app_id
    snapshot['status'] = 'uncertain_pending_reconciliation'
    snapshot['validated_provider_identity'] = False
    try:
        receipt_sink.persist_app_id(
            attempt_id=attempt_id,
            app_id=app_id,
            record_snapshot=snapshot)
    except Exception as persist_exc:
        secondary.append('app_id_persist:' + bound_exc_text(persist_exc))
        return False
    return True


def _capture_object_id(function_call):
    require(function_call is not None, 'spawn returned no FunctionCall')
    object_id = getattr(function_call, 'object_id', None)
    if callable(object_id):
        object_id = object_id()
    return object_id


def _attach_observed(exc, observed, secondary):
    if not hasattr(exc, 'observed_ids'):
        exc.observed_ids = dict(observed)
    else:
        for key, value in observed.items():
            if exc.observed_ids.get(key) in (None, '', 0, False):
                exc.observed_ids[key] = value
    if secondary:
        if not hasattr(exc, 'secondary_failures'):
            exc.secondary_failures = list(secondary)
        else:
            for item in secondary:
                if item not in exc.secondary_failures:
                    exc.secondary_failures.append(item)
    return exc


def run_fixed_provider_transport(
        *,
        loader,
        receipt_sink,
        attempt_path,
        expected_attempt_id,
        review_json,
        expected_review_sha256,
        ledger,
        campaign_root,
        packaging_source_files,
        source_files,
        freshness,
        expected_wrapper_source_digest,
        expected_origin_root,
        review,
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
        run_kwargs=None,
        now_unix=None):
    """Execute fixed transport ordering with injected inert loader/sink only.

    Public offline path always revalidates accepted offline gates, then calls the
    private shared lifecycle. Live wiring uses the same private helper only after
    its own complete live evidence revalidation. There is no public skip-gates
    issuer or unchecked lifecycle entry.
    """
    require(TRANSPORT_MODULE_REL not in packaging_source_files
            and TRANSPORT_MODULE_REL not in source_files
            and TRANSPORT_TESTS_REL not in packaging_source_files
            and TRANSPORT_TESTS_REL not in source_files,
            'Transport module/tests must not enter frozen image/source allowlists')
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved budget_v3 150/140/10 required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 must remain unchanged')

    # Accepted actual-byte gates (budget/host/prelaunch) BEFORE loader/claim.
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
    require(gates.get('launch_approval') is False,
            'gates must not grant launch_approval')
    provider_mode = ProviderMode.offline_synthetic()
    lifecycle_permit = _issue_bound_lifecycle_permit(
        host_evidence=gates['host_evidence'],
        provider_mode=provider_mode,
        gate_attestation=gates)

    return _execute_bound_provider_lifecycle(
        lifecycle_permit=lifecycle_permit,
        loader=loader,
        receipt_sink=receipt_sink,
        attempt_path=attempt_path,
        expected_attempt_id=expected_attempt_id,
        review_json=review_json,
        expected_review_sha256=expected_review_sha256,
        archive_sha=archive_sha,
        packaging_source_files=packaging_source_files,
        source_files=source_files,
        expected_wrapper_source_digest=expected_wrapper_source_digest,
        expected_origin_root=expected_origin_root,
        source_root=source_root,
        host_evidence=gates['host_evidence'],
        provider_mode=provider_mode,
        run_kwargs=run_kwargs,
        pre_spawn_refresh=None,
        review=review)


def _execute_bound_provider_lifecycle(
        *,
        lifecycle_permit,
        loader,
        receipt_sink,
        attempt_path,
        expected_attempt_id,
        review_json,
        expected_review_sha256,
        archive_sha,
        packaging_source_files,
        source_files,
        expected_wrapper_source_digest,
        expected_origin_root,
        source_root,
        host_evidence,
        provider_mode,
        review,
        run_kwargs=None,
        pre_spawn_refresh=None):
    """Private shared lifecycle after a public entry completed real gates.

    Not importable as a public skip-gates / dict-self-attestation path.
    """
    _require_bound_lifecycle_permit(
        lifecycle_permit,
        host_evidence=host_evidence,
        provider_mode=provider_mode)
    secondary = []
    observed = {
        'app_id': None,
        'function_call_id': None,
        'spawn_calls': 0,
        'spawn_returned': False,
        'loader_calls': 0,
        'context_entered': False,
        'spawned': False,
        'provider_mode': provider_mode.as_dict(),
    }
    primary_error = None
    context = None
    loader = require_injected_loader(loader)
    receipt_sink = require_injected_sink(receipt_sink)

    require(type(review_json) is str and review_json, 'review_json required')
    require(type(expected_review_sha256) is str
            and c.valid_hash(expected_review_sha256),
            'expected_review_sha256 required')
    require(hashlib.sha256(review_json.encode()).hexdigest()
            == expected_review_sha256,
            'review_json/expected_review_sha256 mismatch')
    require(json.loads(review_json) == review,
            'review_json must equal validated review object')
    require(TRANSPORT_MODULE_REL not in packaging_source_files
            and TRANSPORT_MODULE_REL not in source_files
            and TRANSPORT_TESTS_REL not in packaging_source_files
            and TRANSPORT_TESTS_REL not in source_files,
            'Transport module/tests must not enter frozen image/source allowlists')

    record, attempt_file = require_pristine_owned_attempt(
        attempt_path,
        expected_attempt_id=expected_attempt_id,
        expected_review_sha256=expected_review_sha256,
        expected_archive_sha256=archive_sha,
        expected_host_module_sha256=host_evidence['host_module_sha256'],
        expected_host_evidence=host_evidence)

    reviewed_wrapper_path, _wrapper_digest = require_staged_origin_byte_binding(
        expected_origin_root=expected_origin_root,
        source_root=source_root,
        packaging_source_files=packaging_source_files,
        expected_wrapper_source_digest=expected_wrapper_source_digest)

    effective_run = dict(REQUIRED_RUN_KWARGS)
    if run_kwargs is not None:
        require(type(run_kwargs) is dict, 'run_kwargs must be dict when provided')
        effective_run.update(run_kwargs)
    require(effective_run == REQUIRED_RUN_KWARGS,
            'app.run kwargs must equal fixed detach/interactive/environment')

    # Durable exclusive claim — mode labels frozen before loader/provider.
    record, _claim_path = claim_transport_dispatch(
        attempt_file, record, expected_attempt_id=expected_attempt_id,
        provider_mode=provider_mode)

    observed['loader_calls'] = 1
    try:
        wrapper = loader.load(
            expected_module=FIXED_TRANSPORT['module'],
            expected_source_digest=expected_wrapper_source_digest,
            expected_origin_root=expected_origin_root)
    except Exception as exc:
        err = RuntimeError(
            'loader failed before app context: ' + bound_exc_text(exc))
        _attach_observed(err, observed, secondary)
        raise err from exc

    loaded = verify_loaded_wrapper(
        wrapper,
        expected_module=FIXED_TRANSPORT['module'],
        expected_source_digest=expected_wrapper_source_digest,
        expected_wrapper_path=reviewed_wrapper_path)
    app = loaded['app']
    experiment = loaded['experiment']

    try:
        context = app.run(**effective_run)
    except Exception as run_exc:
        # Factory may assign app_id then raise before returning a context.
        partial = _safe_capture_app_id(app, secondary)
        app_id = _bind_partial_app_id(partial, observed)
        if app_id is not None:
            _persist_partial_app_receipt(
                receipt_sink=receipt_sink,
                attempt_id=expected_attempt_id,
                app_id=app_id,
                record=record,
                secondary=secondary)
        _attach_observed(run_exc, observed, secondary)
        primary_error = run_exc
        raise

    require(isinstance(context, AbstractContextManager)
            or hasattr(context, '__enter__'),
            'app.run must return a context manager')
    try:
        try:
            entered = context.__enter__()
            observed['context_entered'] = True
        except Exception as enter_exc:
            # Context may assign app_id then raise — retain bounded partial ID,
            # report to receipt sink, keep receipt failures as secondary.
            partial = _safe_capture_app_id(app, secondary)
            app_id = _bind_partial_app_id(partial, observed)
            if app_id is not None:
                _persist_partial_app_receipt(
                    receipt_sink=receipt_sink,
                    attempt_id=expected_attempt_id,
                    app_id=app_id,
                    record=record,
                    secondary=secondary)
            _attach_observed(enter_exc, observed, secondary)
            primary_error = enter_exc
            raise

        active_app = entered if entered is not None else app
        raw_id = _safe_capture_app_id(active_app, secondary)
        try:
            app_id = sub.require_bounded_provider_id(
                raw_id, field='app_id', pattern=sub.APP_ID_RE)
        except ValueError as exc:
            primary_error = exc
            raise
        observed['app_id'] = app_id
        snapshot = dict(record)
        snapshot['raw_returned_app_id'] = app_id
        snapshot['status'] = 'uncertain_pending_reconciliation'
        snapshot['validated_provider_identity'] = False
        try:
            receipt_sink.persist_app_id(
                attempt_id=expected_attempt_id,
                app_id=app_id,
                record_snapshot=snapshot)
        except Exception as persist_exc:
            secondary.append(
                'app_id_persist:' + bound_exc_text(persist_exc))
            err = RuntimeError(
                'app_id assigned but durable receipt failed; refuse spawn; '
                'uncertain app lifecycle; NEVER retry/auto-cancel')
            err.attempt_record = snapshot
            _attach_observed(err, observed, secondary)
            primary_error = err
            raise err from persist_exc

        if pre_spawn_refresh is not None:
            try:
                pre_spawn_refresh(owned_app_id=app_id)
            except Exception as refresh_exc:
                err = RuntimeError(
                    'pre-spawn live observation refresh failed; retain app_id; '
                    'NEVER auto-retry: ' + bound_exc_text(refresh_exc))
                _attach_observed(err, observed, secondary)
                primary_error = err
                raise err from refresh_exc

        # Increment attempted spawn BEFORE provider invoke (may have dispatched).
        observed['spawn_calls'] = observed['spawn_calls'] + 1
        try:
            function_call = experiment.spawn(
                review_json, expected_review_sha256)
            observed['spawned'] = True
            observed['spawn_returned'] = True
        except Exception as spawn_exc:
            # Bound output text; preserve original as cause for reconciliation.
            err = RuntimeError(
                'spawn failed after attempt: ' + bound_exc_text(spawn_exc))
            _attach_observed(err, observed, secondary)
            primary_error = err
            raise err from spawn_exc

        try:
            object_id = _capture_object_id(function_call)
            object_id = sub.require_bounded_provider_id(
                object_id, field='function_call_id',
                pattern=sub.FUNCTION_CALL_ID_RE)
        except Exception as id_exc:
            primary_error = id_exc
            raise

        observed['function_call_id'] = object_id
        snapshot = dict(record)
        snapshot['app_id'] = app_id
        snapshot['function_call_id'] = object_id
        snapshot['raw_returned_app_id'] = app_id
        snapshot['raw_returned_function_call_id'] = object_id
        snapshot['validated_provider_identity'] = True
        snapshot['status'] = 'ids_bound_pending_receipt'
        snapshot.update(provider_mode.as_dict())
        snapshot['launch_approval'] = False
        try:
            receipt_sink.persist_submission_ids(
                attempt_id=expected_attempt_id,
                app_id=app_id,
                function_call_id=object_id,
                record_snapshot=snapshot)
        except Exception as persist_exc:
            secondary.append(
                'call_id_persist:' + bound_exc_text(persist_exc))
            err = RuntimeError(
                'FunctionCall object_id returned but durable receipt failed; '
                'inspect, NEVER retry/spawn again')
            err.attempt_record = snapshot
            _attach_observed(err, observed, secondary)
            primary_error = err
            raise err from persist_exc

        result = {
            'submitted': True,
            'status': provider_mode.status_on_success,
            'execution': c.NAME,
            'job': c.JOB,
            'attempt_id': expected_attempt_id,
            'app_id': app_id,
            'function_call_id': object_id,
            'launch_approval': False,
            'completion_claimed': False,
            'training_claimed': False,
            'audit_claimed': False,
            'spawn_calls': observed['spawn_calls'],
            'loader_calls': observed['loader_calls'],
            'receipt_error_free': not bool(secondary),
            'provider_surface': dict(FIXED_TRANSPORT),
            **provider_mode.as_dict(),
        }
        if secondary:
            result['secondary_failures'] = list(secondary)
        return result
    except Exception as exc:
        if primary_error is None:
            primary_error = exc
        _attach_observed(primary_error, observed, secondary)
        raise primary_error
    finally:
        if observed['context_entered'] and context is not None:
            try:
                context.__exit__(None, None, None)
            except Exception as exit_exc:
                note = 'context_exit:' + bound_exc_text(exit_exc)
                secondary.append(note)
                if primary_error is not None:
                    _attach_observed(primary_error, observed, secondary)
                elif observed.get('spawned') or observed.get('app_id'):
                    err = RuntimeError(
                        'app.run exit failed after potential dispatch; '
                        'retain bounded observed IDs; NEVER retry')
                    _attach_observed(err, observed, secondary)
                    raise err from exit_exc
                else:
                    raise

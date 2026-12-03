"""Pure ordinary_dropout_v2 production contract; never launch authority.

Binds unchanged budget_v4 and exact current post-probe200 history. The27-file
base is not complete packaging: audit_pilot and the new helper are separate.
Historical failure/probe evidence never licenses repeating their identities.
"""
from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import budget_v4
from campaigns.elva_20261127 import dropout_bounded_sink_v2 as bounded
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_runner_v2 as runner
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as runtime_gate
from fibroid import paired_continuation as p

NAME = runner.EXECUTION  # ordinary_dropout_v2
JOB = '20261203_' + NAME
TIMEOUT = 79740
STARTUP = 300
RESERVE = (TIMEOUT + STARTUP) / 3600 * 2 + .5
PRIVATE_LOGGING_SECONDS = 3060
UPDATES_PER_ARM = runner.PRODUCTION_FIXED['additional_epochs'] * runner.PRODUCTION_FIXED[
    'steps_per_epoch']
RESOURCES = {'gpu': 'A10G', 'cpu_max': 4, 'ram_max_mib': 16384, 'retries': 0}
SOURCE = Path('/opt/elva')
CANONICAL_RUNS = Path('/__modal/volumes/vo-8YwJhQf3TIVnwSXuB37IAH')
CAMPAIGN = 'elva_campaign_20261127'
OUTPUT_RELATIVE = f'{CAMPAIGN}/{NAME}'
VOLUME_ID = 'vo-8YwJhQf3TIVnwSXuB37IAH'

# Explicit27 base: old scientific modules are immutable gate dependencies only.
# Resource planners are historical evidence, NOT current200 budget adapters.
FILES = tuple('campaigns/elva_20261127/' + name for name in (
    'dropout_runner.py',
    'matched_dropout.py',
    'dropout_mask_audit.py',
    'dropout_checkpoint_audit.py',
    'dropout_parent_binding.py',
    'dropout_production_data.py',
    'mean_teacher_mount_contract.py',
    'dropout_bounded_sink.py',
    'dropout_wandb.py',
    'dropout_pipeline.py',
    'audit_dropout.py',
    'dropout_resource_bounds.py',
    'dropout_resource_plan.py',
    'budget_v2.py',
    'budget_v3.py',
    'budget_v4.py',
    'dropout_runtime_evidence.py',
    'dropout_runtime_gate_v2.py',
    'dropout_runner_v2.py',
    'audit_dropout_v2.py',
    'dropout_bounded_sink_v2.py',
    'dropout_wandb_v2.py',
    'dropout_pipeline_v2.py',
    'dropout_production_contract_v2.py',
    'dropout_production_worker_v2.py',
    'modal_dropout_v2.py',
    'launch_dropout_v2.py',
))
FUTURE_SOURCES = tuple('campaigns/elva_20261127/' + name for name in (
    'dropout_production_worker_v2.py', 'modal_dropout_v2.py', 'launch_dropout_v2.py',
))
FROZEN_FILES = {
    "campaigns/elva_20261127/dropout_runner.py": "97eedc50edfcc20213985a7b3b7a630a25fcde305ee32544189ea6df6fba0428",
    "campaigns/elva_20261127/matched_dropout.py": "3182a5a45c4415dce67a05ce6af877a47749cfc5978b4282c9919af7a2bc3ca9",
    "campaigns/elva_20261127/dropout_mask_audit.py": "bf135e13dceb390de860a29c695512d11409747c92e2c54b9911b3794409b555",
    "campaigns/elva_20261127/dropout_checkpoint_audit.py": "d4d79c41b9add94127f70bd78d3d4de9cd4b624db59a44aae3643363cf524d42",
    "campaigns/elva_20261127/dropout_parent_binding.py": "2fd550d3b8d3fe162b9b3a2e959dc92c254e31a981a70bea552fc286d1e83995",
    "campaigns/elva_20261127/dropout_production_data.py": "890462eb947eb4aedc4e3ff155b05e6c1b8bd50e0983fe0e075c27f93c86cfef",
    "campaigns/elva_20261127/mean_teacher_mount_contract.py": "ade137504ac07cf6a119157d02a9147685f08c3f6710bdf8f825090c52c6bc85",
    "campaigns/elva_20261127/dropout_bounded_sink.py": "d6047c37294afcc08e9592cdfa2f846ad1f30e8dd4ae198850cdc4a1cf6709e7",
    "campaigns/elva_20261127/dropout_wandb.py": "1bcf32ff6de9dd78a55be76fd486f1212bf45869fcd2dd64c54c67b805f1ac71",
    "campaigns/elva_20261127/dropout_pipeline.py": "7cdf838a99318496e57a39a3f3c8b85d71f58dd80790d1e7fef0306cbe0c0d7d",
    "campaigns/elva_20261127/audit_dropout.py": "c1f6e570eb51e0164abc7d672b78057b8686326359973ce5c75a49e0c7bfead4",
    "campaigns/elva_20261127/dropout_resource_bounds.py": "07a2154fcdf56bd473ed9206c410bb1fba8a876e642c3c677d53c1c69421cb0a",
    "campaigns/elva_20261127/dropout_resource_plan.py": "92ae1971c56942bc230ace77d933f459feaa7027d90e4b038323cdcbc6fc2554",
    "campaigns/elva_20261127/budget_v2.py": "63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2",
    "campaigns/elva_20261127/budget_v3.py": "09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77",
    "campaigns/elva_20261127/budget_v4.py": "6b197eadb5054b836d1d2e8edce26249093b9a861b5807372940f0884541cb77",
    "campaigns/elva_20261127/dropout_runtime_evidence.py": "2f23d6c8e7ced06315a855866d8efdff125fffc9f548f2393c8c2086f9f8e3ec",
    "campaigns/elva_20261127/dropout_runtime_gate_v2.py": "d9dfc294aa19f19fa08373108a3e143621e1c89c250c5db32b8a5983ccc2b16d",
    "campaigns/elva_20261127/dropout_runner_v2.py": "296abec95b8835028ffb58e711551a4c54f47136744bcc722dd19de0f83b1d12",
    "campaigns/elva_20261127/audit_dropout_v2.py": "feb14d97e1c0f09df9203db873f8949c97cce1789a85f45fa90f138693af456b",
    "campaigns/elva_20261127/dropout_bounded_sink_v2.py": "48a85c3628495edae2127ed1ba813f15e5824e40b609bdd0e2879a723cb38687",
    "campaigns/elva_20261127/dropout_wandb_v2.py": "783cbeb1e543473ed63bd5c225ccf348fb9b2c1535bc45d4f90756b9434e7c9e",
    "campaigns/elva_20261127/dropout_pipeline_v2.py": "306db817808ae21998137f43bd113ee9332d55bafdcdeecaed87733d7846d87a"
}
LAYOUT = {
    'execution_root': str(CANONICAL_RUNS / OUTPUT_RELATIVE),
    'runtime_gate': str(CANONICAL_RUNS / OUTPUT_RELATIVE / 'runtime_gate'),
    'study': str(CANONICAL_RUNS / OUTPUT_RELATIVE / 'study'),
    'results': str(CANONICAL_RUNS / OUTPUT_RELATIVE / 'results'),
}
BASELINE_RAW_SHA = 'fe32899db9dd206e4f5d0e3851657353dec50aba967b7970f501a7a1a379d510'
BASELINE_CANONICAL_SHA = '34855953201c01c3345a2fccae60ec6f0d23118e6ff1a43154f1e758d1d0049a'
BASELINE_COUNTS = {'entries': 18, 'reservations': 17, 'authorization_amendments': 3}
BASELINE_HASHES = {
    'entries': '5a32388359b56bbb6e563f365bc86015e4a46eeca83a4587f508c2d538ad9f05',
    'reservations': '72110146e68c7924af0dae16be9718ec1ded39e9bfc80c637632cfc079b9f8a1',
    'authorization_amendments': 'c2b7641f3694971267ff0a85ff7716614329f34117efee6893c4a499b7156e2b',
}
BASELINE_SETTLED = 131.63333333333333
FAILED_V1_SHA = '15743023dd357df7187b86cfd52bebbda97098e52c3e8ca54a96e89343c5f75c'
PROBE_OBSERVATION_SHA = '2aec050913723249c4254365ac790e874ae47ad58ce451de53dc4e90aab23fda'
PROBE_ACCEPTANCE_SHA = '21282ba93dcc5efb97ead3f401b9901e78e81d69ec93b1be77ceb9e05373439f'
FAILED_V1_REL = 'staged_dropout_v2_provenance/ordinary_dropout_v1/FAILED.json'
PROBE_OBSERVATION_REL = 'staged_dropout_v2_provenance/dropout_runtime_probe_v1/RUNTIME_OBSERVATION.json'
PROBE_ACCEPTANCE_REL = 'staged_dropout_v2_provenance/dropout_runtime_probe_v1/independent_acceptance.json'

NATIVE_AUDIT_SHA = '6b5107d64b91a9a584f2152831b7c5ba1bb7e0f75a5b07b93edffd8f99c51dae'
SMOKE_COMPLETE_SHA = (
    'eeb02955207f19423c669c2c7bbe3c24a655295296cabae30afbc746bf01f303')
SMOKE_SUPERVISOR_SHA = (
    'eb46c9a06eab3b13c1a27cd5ce45ae4ed863d53842273d29dcf705254920f5af')

# Accepted smoke JSON lives under local run_outputs today and is NOT assumed
# already present on the cloud campaign volume. Future workers must stage these
# exact bytes under this hash-protected layout before check_prior can pass.
STAGED_EVIDENCE_ROOT = 'staged_dropout_resource_evidence'
SMOKE_SUPERVISOR_REL = (
    f'{STAGED_EVIDENCE_ROOT}/dropout_smoke_v1_supervisor_review.json')
SMOKE_COMPLETE_REL = (
    f'{STAGED_EVIDENCE_ROOT}/remote/dropout_smoke_v1/SMOKE_COMPLETE.json')

PRIOR = {
    **{'paired_repair_v2/' + name: sha for name, sha in parent.BOUND_FILES.items()},
    'native_detail_v1/NATIVE_AUDIT.json': NATIVE_AUDIT_SHA,
    SMOKE_COMPLETE_REL: SMOKE_COMPLETE_SHA,
    SMOKE_SUPERVISOR_REL: SMOKE_SUPERVISOR_SHA,
    FAILED_V1_REL: FAILED_V1_SHA,
    PROBE_OBSERVATION_REL: PROBE_OBSERVATION_SHA,
    PROBE_ACCEPTANCE_REL: PROBE_ACCEPTANCE_SHA,
}

REVIEW_STATUS = 'approved_ordinary_dropout_v2_production_contract'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_hash(value):
    return (type(value) is str and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def check_review(review, source_files, *, tests, junit_sha, archive_sha,
                 source_review_sha):
    """Exact immutable review identity. Does not grant launch authority."""
    require(tests is not None and junit_sha is not None
            and archive_sha is not None and source_review_sha is not None,
            'Full test count, JUnit, archive, and source-review bindings required')
    require(type(source_files) is dict and set(source_files) == set(FILES)
            and all(valid_hash(h) for h in source_files.values()),
            'Exact production source allowlist required')
    require(all(source_files[name] == sha for name, sha in FROZEN_FILES.items()),
            'Accepted frozen source binding changed')
    require(review.get('production_layout') == LAYOUT
            and review.get('baseline_ledger_sha256') == BASELINE_RAW_SHA
            and review.get('baseline_counts') == BASELINE_COUNTS
            and review.get('baseline_history_sha256') == BASELINE_HASHES
            and review.get('budget_authorization_sha256')
                == budget_v4.TRUSTED_AUTHORIZATION_SHA256
            and review.get('budget_authority') == {'total': 200., 'operating': 190., 'buffer': 10.}
            and review.get('failed_v1_root_cause') == 'UNKNOWN'
            and review.get('probe_scope') == 'new_metadata_only_not_v1_reconstruction'
            and review.get('runtime_gate_required_before_data') is True,
            'Fixed v2 layout, current budget, provenance and runtime gate required')
    require(review.get('status') == REVIEW_STATUS
            and review.get('execution') == NAME
            and review.get('job') == JOB
            and review.get('output_relative') == OUTPUT_RELATIVE
            and review.get('canonical_runs') == str(CANONICAL_RUNS)
            and review.get('volume_id') == VOLUME_ID
            and review.get('staged_source_root') == str(SOURCE)
            and review.get('training_source_sha256') == parent.SOURCE
            and review.get('w0_sha256') == p.W0_EXPECTED_SHA256
            and review.get('source_files') == source_files
            and review.get('required_evidence') == PRIOR,
            'Exact immutable production review/evidence required')
    require(review.get('resources') == RESOURCES
            and review.get('timeout_seconds') == TIMEOUT
            and review.get('startup_seconds') == STARTUP
            and review.get('reservation_max_usd') == RESERVE
            and review.get('private_logging_seconds') == PRIVATE_LOGGING_SECONDS
            and review.get('private_logging_was_measured') is False
            and review.get('updates_per_arm') == UPDATES_PER_ARM
            and review.get('arms') == list(runner.ARMS)
            and review.get('production_protocol') == runner.PRODUCTION_FIXED,
            'Fixed production resources/workload/protocol required')
    require(review.get('user_authorized_continuation') is True
            and review.get('include_source') is False
            and review.get('invocation') == 'spawn'
            and review.get('test_pixels_loaded') == 0
            and review.get('smoke_weights_reused') is False
            and review.get('network_uploads_required') is True
            and review.get('wandb_access_required') == 'PRIVATE'
            and review.get('efficacy_claim') is False
            and review.get('launch_approval') is False
            and review.get('resource_estimate_hours_note')
            == 'conservative ~11h estimate is not a promise or efficacy claim',
            'Production safety/scope drift')
    require(review.get('smoke_complete_sha256') == SMOKE_COMPLETE_SHA
            and review.get('smoke_supervisor_sha256') == SMOKE_SUPERVISOR_SHA
            and review.get('required_evidence', {}).get(SMOKE_COMPLETE_REL)
            == SMOKE_COMPLETE_SHA
            and review.get('required_evidence', {}).get(SMOKE_SUPERVISOR_REL)
            == SMOKE_SUPERVISOR_SHA
            and SMOKE_COMPLETE_REL.startswith(STAGED_EVIDENCE_ROOT + '/')
            and SMOKE_SUPERVISOR_REL.startswith(STAGED_EVIDENCE_ROOT + '/'),
            'Accepted resource smoke hashes and staged evidence layout required')
    require(type(review.get('tests_passed')) is int and review['tests_passed'] >= 414
            and review.get('tests_failed') == 0
            and review.get('tests_errors') == 0
            and review.get('tests_skipped') == 0
            and valid_hash(review.get('test_report_sha256'))
            and valid_hash(review.get('independent_source_review_sha256'))
            and valid_hash(review.get('immutable_archive_sha256')),
            'Full passing tests, source review, and immutable archive required')
    require(tests == review['tests_passed'], 'Test count mismatch')
    require(junit_sha == review['test_report_sha256'], 'Test report mismatch')
    require(archive_sha == review['immutable_archive_sha256'],
            'Immutable archive mismatch')
    require(source_review_sha == review['independent_source_review_sha256'],
            'Independent source review mismatch')
    require(bounded.maximum_pair_logging_seconds() == PRIVATE_LOGGING_SECONDS,
            'Exact 3060s private logging allowance required')


def verify_source_files(source_root, review):
    """Canonical root + every allowlist path; reject symlink components.

    Future worker/wrapper/launcher paths are part of the exact allowlist, so a
    missing file fails closed. This is not source-only launch approval.
    """
    root = Path(source_root)
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and root.resolve(strict=True) == root,
            'Canonical source root required')
    actual = {}
    for relative in FILES:
        path = parent.child_file(root, relative)
        digest = p.file_sha256(path)
        require(valid_hash(digest), f'Invalid on-disk source hash: {relative}')
        actual[relative] = digest
    check_review(
        review, actual,
        tests=review['tests_passed'],
        junit_sha=review['test_report_sha256'],
        archive_sha=review['immutable_archive_sha256'],
        source_review_sha=review['independent_source_review_sha256'])
    require(actual == review['source_files'],
            'Source allowlist changed between review bind and verification')
    require(p.source_digest() == parent.SOURCE, 'Frozen fibroid source changed')
    for relative in FUTURE_SOURCES:
        require(relative in actual and (root / relative).is_file(),
                f'Future production source missing or unreviewed: {relative}')
    return actual


def assert_smoke_metadata(supervisor, complete):
    """Accepted smoke schema only; missing/changed/failed/synthetic refused."""
    require(type(supervisor) is dict and type(complete) is dict,
            'Smoke supervisor/complete payloads required')
    require(supervisor.get('status')
            == 'bounded_dropout_resource_smoke_supervisor_checked'
            and supervisor.get('execution') == 'dropout_smoke_v1'
            and supervisor.get('efficacy_claim') is False
            and supervisor.get('launch_approval') is False
            and supervisor.get('smoke_artifact_sha256') == SMOKE_COMPLETE_SHA
            and supervisor.get('resource_approval') is not True,
            'Accepted smoke supervisor metadata required')
    require(complete.get('status')
            == 'dropout_resource_smoke_complete_pending_independent_review'
            and complete.get('execution') == 'dropout_smoke_v1'
            and complete.get('fixture_mode') != 'synthetic'
            and complete.get('kind') != 'synthetic_timing'
            and complete.get('smoke_weights_reused') is False
            and complete.get('launch_approval') is not True,
            'Accepted raw smoke completion metadata required')


def check_prior(campaign_root):
    """Bind parent/native plus hash-protected staged smoke evidence.

    Smoke supervisor/complete bytes are required under
    ``staged_dropout_resource_evidence/`` mirroring local run_outputs layout.
    They are not assumed already uploaded onto the live campaign volume.
    """
    root = parent.canonical_directory(campaign_root)
    for relative, sha in PRIOR.items():
        require(p.file_sha256(parent.child_file(root, relative)) == sha,
                'Prior accepted evidence changed: ' + relative)
    for relative in (
            'native_detail_v1/FAILED.json',
            'native_detail_v1/results/FAILED.json',
            'dropout_smoke_v1/FAILED.json',
            'dropout_smoke_v1/results/FAILED.json',
            f'{OUTPUT_RELATIVE}/FAILED.json',
            f'{NAME}/FAILED.json'):
        require(not (root / relative).exists()
                and not (root / relative).is_symlink(),
                'Failed prior/output identity blocks production')
    supervisor = _read_bound_evidence(root, SMOKE_SUPERVISOR_REL)
    complete = _read_bound_evidence(root, SMOKE_COMPLETE_REL)
    assert_smoke_metadata(supervisor, complete)
    failed = _read_bound_evidence(root, FAILED_V1_REL)
    observed = _read_bound_evidence(root, PROBE_OBSERVATION_REL)
    accepted = _read_bound_evidence(root, PROBE_ACCEPTANCE_REL)
    assert_recovery_metadata(failed, observed, accepted)
    return {
        'failed_v1_sha256': FAILED_V1_SHA,
        'probe_observation_sha256': PROBE_OBSERVATION_SHA,
        'probe_acceptance_sha256': PROBE_ACCEPTANCE_SHA,
        'failed_v1_root_cause': 'UNKNOWN',
        'native_audit_sha256': NATIVE_AUDIT_SHA,
        'smoke_complete_sha256': SMOKE_COMPLETE_SHA,
        'smoke_supervisor_sha256': SMOKE_SUPERVISOR_SHA,
        'staged_resource_evidence_root': STAGED_EVIDENCE_ROOT,
        'smoke_weights_reused': False,
        'writes': False,
        'launch_approval': False,
    }


def _read_bound_evidence(root, relative):
    """Parse the exact bounded verified bytes; rebind inode/ancestors after cleanup.

    Uses only the frozen gate's descriptor helpers, never its measurement or
    consumer entry. This is metadata IO, not runtime observation or data access.
    """
    path = parent.child_file(root, relative)
    fds, names, failure, result = [], [], None, None
    try:
        outer = runtime_gate._open_chain(path.parent, fds)
        names = [(Path(*path.parent.parts[:i+1]), runtime_gate._identity(fd), None)
                 for i, fd in enumerate(fds)]
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=outer)
        fds.append(fd)
        item = os.fstat(fd)
        require(stat.S_ISREG(item.st_mode), 'Regular evidence file required')
        names.append((path, runtime_gate._identity(fd),
                      (item.st_size, item.st_mtime_ns, item.st_ctime_ns)))
        raw = os.read(fd, 4 * 1024 * 1024 + 1)
        require(0 < len(raw) <= 4 * 1024 * 1024
                and len(raw) == item.st_size
                and budget_v4.digest(raw) == PRIOR[relative],
                'Actual parsed evidence bytes changed: ' + relative)
        result = json.loads(raw)
        runtime_gate._verify_bindings(names)
    except BaseException as exc:
        failure = exc
    failure = runtime_gate._close_all(fds, failure)
    try:
        runtime_gate._verify_bindings(names)
    except BaseException as exc:
        if failure is None:
            failure = exc
        else:
            failure.add_note('Secondary provenance binding error: ' + repr(exc)[:2000])
    if failure is not None:
        raise failure
    return result


def assert_recovery_metadata(failed, observed, accepted):
    """Historical failure is required as failure; probe is metadata only."""
    require(type(failed) is dict and type(observed) is dict and type(accepted) is dict,
            'Recovery provenance objects required')
    require(failed.get('execution') == 'ordinary_dropout_v1'
            and failed.get('job') == '20261201_ordinary_dropout_v1'
            and failed.get('error') == 'ValueError: Archived compute mismatch'
            and failed.get('launch_approval') is False,
            'Actual failed v1 provenance required; no success substitution')
    require(observed.get('schema') == 'dropout_runtime_observation_v1'
            and observed.get('origin') == 'fixed_runtime_measurement'
            and observed.get('expected') == observed.get('observed')
            and type(observed.get('expected')) is dict
            and set(observed['expected']) == {'environment', 'compute'}
            and observed.get('field_differences') == {'environment': [], 'compute': []}
            and observed.get('pixels_read') == 0
            and observed.get('optimizer_updates') == 0
            and observed.get('failed_v1_values_reconstructed') is False
            and observed.get('training_performed') is False
            and observed.get('synthetic_fixture') is False
            and observed.get('production_evidence_accepted') is False
            and observed.get('launch_approval') is False,
            'New metadata observation only; no training or old-value reconstruction')
    require(accepted.get('status') == 'ACCEPTED_COMPLETED_METADATA_ONLY_STOPPED_SETTLED',
            'Independent completed metadata-only acceptance required')


def _digest(value):
    return budget_v4.digest(budget_v4.canonical(value))


def check_current_history(ledger, *, reserved=False):
    """Exact post-probe history; optional sole v2 reservation checked separately."""
    budget_v4.validate_authority(ledger)
    for key, count in BASELINE_COUNTS.items():
        rows = ledger[key]
        require(len(rows) >= count and _digest(rows[:count]) == BASELINE_HASHES[key],
                'Current completed historical prefix changed: ' + key)
    require(all(row['open'] is False for row in ledger['reservations'][:17]),
            'Completed historical reservation reopened')
    if reserved:
        require(len(ledger['entries']) == 18 and len(ledger['reservations']) == 18
                and len(ledger['authorization_amendments']) == 3,
                'Exact current history plus sole new reservation required')
    else:
        require(_digest(ledger) == BASELINE_CANONICAL_SHA,
                'Exact current baseline required; no reset, extra job or stale snapshot')


def check_ledger_bytes(raw, ledger):
    """Exact raw observation; live freshness/authentication remain host gates."""
    require(type(raw) is bytes and 0 < len(raw) <= 4 * 1024 * 1024
            and budget_v4.digest(raw) == BASELINE_RAW_SHA,
            'Exact current raw ledger bytes required')
    decoded = json.loads(raw)
    require(budget_v4.canonical(decoded) == budget_v4.canonical(ledger),
            'Actual raw ledger and supplied object disagree')
    check_current_history(decoded)
    return BASELINE_RAW_SHA


def check_resource_receipt(review, proposal):
    """Resource estimate must match the fixed contract; not a launch promise."""
    require(type(proposal) is dict, 'Resource proposal required')
    require(proposal.get('candidate_timeout_seconds') == TIMEOUT
            and proposal.get('startup_seconds') == STARTUP
            and proposal.get('conservative_reservation_usd') == RESERVE
            and proposal.get('private_logging_was_measured') is False
            and proposal.get('launch_approval') is False,
            'Resource receipt mismatch against fixed production contract')
    require(review.get('timeout_seconds') == proposal['candidate_timeout_seconds']
            and review.get('reservation_max_usd')
            == proposal['conservative_reservation_usd']
            and review.get('private_logging_seconds') == PRIVATE_LOGGING_SECONDS,
            'Review resource fields disagree with receipt')
    require(bounded.maximum_pair_logging_seconds()
            == review['private_logging_seconds']
            == PRIVATE_LOGGING_SECONDS,
            'Private logging allowance mismatch')


def check_idle(apps):
    require(type(apps) is list and all(
        type(a) is dict and a.get('state') == 'stopped'
        and str(a.get('tasks')) == '0' for a in apps),
            'Active or uncertain app; no overlap')


def output_identity_paths(campaign_root):
    root = Path(campaign_root)
    return (root / NAME, root / OUTPUT_RELATIVE)


def output_identity_present(campaign_root):
    """True if directory, regular file, or symlink (incl. dangling) exists."""
    for path in output_identity_paths(campaign_root):
        if path.exists() or path.is_symlink():
            return True
    return False


def refuse_existing_output(campaign_root):
    require(campaign_root is not None, 'campaign_root required')
    if output_identity_present(campaign_root):
        raise ValueError('Existing/uncertain output identity; no duplicate')


def check_budget_capacity(ledger, *, output_exists=False):
    """Pure current200 preflight, including the completed1.00 probe history."""
    require(type(output_exists) is bool, 'Boolean actual output identity required')
    require(budget_v4.TOTAL == 200.0 and budget_v4.CAP == 190.0
            and budget_v4.BUFFER == 10.0, 'Approved unchanged budget_v4 required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0
            and budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0,
            'Frozen prior budget adapters changed')
    budget_v4.validate_authority(ledger)
    spent, reserved = budget_v4.totals(ledger)
    for key, expected in (('estimated_spent_usd', spent), ('reserved_usd', reserved),
                          ('remaining_operating_usd', budget_v4.CAP-spent-reserved)):
        require(type(ledger.get(key)) in (int, float) and math.isfinite(ledger[key])
                and abs(ledger[key]-expected) < 1e-9, 'Ledger summary inconsistent')
    remaining = budget_v4.CAP - spent - reserved
    require(RESERVE <= remaining + 1e-8,
            f'Current operating capacity {remaining} cannot fit production reserve {RESERVE}')
    result = budget_v4.preflight(ledger, JOB, RESERVE, output_exists=output_exists)
    check_current_history(ledger)
    return result


def check_open_reservation(ledger):
    """Future worker sole-reservation check across the whole ledger.

    Requires exactly one open reservation in the entire ledger, and that open
    row must be this JOB with exact amount/timeout (including 44.966667 under
    v4). Same-job reservation history must be exactly that one row (closed
    prior same-job refused). Entries for the same job are also refused.
    """
    budget_v4.validate_authority(ledger)
    spent, reserved = budget_v4.totals(ledger)
    opened = [r for r in ledger['reservations'] if r.get('open')]
    same_job = [r for r in ledger['reservations'] if r.get('job') == JOB]
    require(len(opened) == 1 and opened[0].get('job') == JOB
            and opened[0].get('reserved_usd') == RESERVE
            and opened[0].get('timeout_s') == TIMEOUT + STARTUP,
            'Exact sole open production reservation required')
    require(len(same_job) == 1 and same_job[0] is opened[0],
            'Exact sole same-job reservation history required; '
            'closed same-job history refused')
    require(not any(e.get('job') == JOB for e in ledger['entries'])
            and spent + reserved <= budget_v4.CAP + 1e-8,
            'Previous production identity or budget cap')
    for key, expected in (
            ('estimated_spent_usd', spent),
            ('reserved_usd', reserved),
            ('remaining_operating_usd', budget_v4.CAP - spent - reserved)):
        require(type(ledger.get(key)) in (int, float)
                and math.isfinite(ledger[key])
                and abs(ledger[key] - expected) < 1e-6,
                'Ledger summary changed; no reset/repair')
    check_current_history(ledger, reserved=True)
    return True


def validate(*, review, source_files, ledger, ledger_raw, apps, campaign_root, source_root,
             proposal, tests, junit_sha, archive_sha, source_review_sha):
    """Compose pure guards. Never writes approval; never launches.

    All evidence bindings are required — omitting campaign_root, source_root,
    proposal, tests, junit_sha, archive_sha, or source_review_sha fails closed.
    Missing future sources, existing output identity, insufficient budget, or
    evidence drift also fail closed. Return value always has launch_approval=False.
    """
    require(ledger_raw is not None, 'ledger_raw required')
    require(campaign_root is not None, 'campaign_root required')
    require(source_root is not None, 'source_root required')
    require(proposal is not None, 'proposal required')
    require(tests is not None, 'tests required')
    require(junit_sha is not None, 'junit_sha required')
    require(archive_sha is not None, 'archive_sha required')
    require(source_review_sha is not None, 'source_review_sha required')
    check_review(
        review, source_files, tests=tests, junit_sha=junit_sha,
        archive_sha=archive_sha, source_review_sha=source_review_sha)
    check_resource_receipt(review, proposal)
    check_idle(apps)
    check_ledger_bytes(ledger_raw, ledger)
    refuse_existing_output(campaign_root)
    check_budget_capacity(
        ledger, output_exists=output_identity_present(campaign_root))
    prior = check_prior(campaign_root)
    sources = verify_source_files(source_root, review)
    return {
        'status': 'ordinary_dropout_v2_production_contract_validated_not_launch',
        'execution': NAME,
        'job': JOB,
        'production_layout': dict(LAYOUT),
        'baseline_ledger_sha256': BASELINE_RAW_SHA,
        'reserve_usd': RESERVE,
        'timeout_seconds': TIMEOUT,
        'startup_seconds': STARTUP,
        'prior': prior,
        'source_files': sources,
        'staged_resource_evidence_root': STAGED_EVIDENCE_ROOT,
        'launch_approval': False,
        'acceptance_marker_written': False,
        'writes': False,
        'network': False,
        'note': (
            'Contract validation only. Worker/wrapper/launcher, staging of '
            'hash-protected smoke evidence, full tests, independent source '
            'review, immutable archive, fresh authenticated observations and full reserve remain. '
            '200 authority is approved, but contract validation is not launch approval.'),
    }

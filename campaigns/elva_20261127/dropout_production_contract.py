"""Exact ordinary_dropout_v1 production identity contract.

Pure validation only: importing this module launches nothing, writes no
approval marker, opens no Modal/W&B/network sockets, and does not amend the
remote ledger. ``validate`` is not authority to run. Runtime budget authority
is the reviewed ``budget_v3`` adapter (150/140/10). Frozen ``budget_v2`` remains
in the source map because v3 imports it to verify prior authority; never treat
an unamended 100-ledger as approved capacity.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_bounded_sink as bounded
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_runner as runner
from fibroid import paired_continuation as p

NAME = runner.EXECUTION  # ordinary_dropout_v1
JOB = '20261201_' + NAME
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

# Exact 19 campaign Python files: prior 18 + reviewed budget_v3 adapter.
# budget_v2 remains because budget_v3 imports it for historical authority checks.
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
    'dropout_production_contract.py',
    'dropout_production_worker.py',
    'modal_dropout.py',
    'launch_dropout.py',
))
FUTURE_SOURCES = (
    'campaigns/elva_20261127/dropout_production_worker.py',
    'campaigns/elva_20261127/modal_dropout.py',
    'campaigns/elva_20261127/launch_dropout.py',
)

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
}

REVIEW_STATUS = 'approved_ordinary_dropout_v1_production_contract'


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
    supervisor = json.loads(
        parent.child_file(root, SMOKE_SUPERVISOR_REL).read_text())
    complete = json.loads(
        parent.child_file(root, SMOKE_COMPLETE_REL).read_text())
    assert_smoke_metadata(supervisor, complete)
    return {
        'native_audit_sha256': NATIVE_AUDIT_SHA,
        'smoke_complete_sha256': SMOKE_COMPLETE_SHA,
        'smoke_supervisor_sha256': SMOKE_SUPERVISOR_SHA,
        'staged_resource_evidence_root': STAGED_EVIDENCE_ROOT,
        'smoke_weights_reused': False,
        'writes': False,
        'launch_approval': False,
    }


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
    """Refuse when conservative reserve cannot fit approved 150/140/10 authority.

    Uses reviewed ``budget_v3`` (history-preserving). Unamended 100-ledgers fail
    closed before any reservation side effect. ``output_exists`` must reflect the
    real observed identity, never hard-coded False when a path/symlink exists.
    """
    require(budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
            and budget_v3.BUFFER == 10.0,
            'Approved budget_v3 150/140/10 authority required')
    require(budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
            and budget_v2.BUFFER == 10.0,
            'Frozen budget_v2 100/90/10 must remain unchanged')
    budget_v3.validate_authority(ledger)
    spent, reserved = budget_v3.totals(ledger)
    require(type(ledger.get('estimated_spent_usd')) in (int, float)
            and math.isfinite(ledger['estimated_spent_usd'])
            and type(ledger.get('reserved_usd')) in (int, float)
            and math.isfinite(ledger['reserved_usd'])
            and type(ledger.get('remaining_operating_usd')) in (int, float)
            and math.isfinite(ledger['remaining_operating_usd'])
            and abs(ledger['estimated_spent_usd'] - spent) < 1e-6
            and abs(ledger['reserved_usd'] - reserved) < 1e-6
            and abs(ledger['remaining_operating_usd']
                    - (budget_v3.CAP - spent - reserved)) < 1e-6,
            'Ledger summary inconsistent')
    remaining = budget_v3.CAP - spent - reserved
    if RESERVE > remaining + 1e-8:
        raise ValueError(
            f'Current operating capacity {remaining} cannot fit production '
            f'reserve {RESERVE} under approved 150/140/10 authority')
    return budget_v3.preflight(
        ledger, JOB, RESERVE, output_exists=bool(output_exists))


def check_open_reservation(ledger):
    """Future worker sole-reservation check across the whole ledger.

    Requires exactly one open reservation in the entire ledger, and that open
    row must be this JOB with exact amount/timeout (including 44.966667 under
    v3). Same-job reservation history must be exactly that one row (closed
    prior same-job refused). Entries for the same job are also refused.
    """
    budget_v3.validate_authority(ledger)
    spent, reserved = budget_v3.totals(ledger)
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
            and spent + reserved <= budget_v3.CAP + 1e-8,
            'Previous production identity or budget cap')
    for key, expected in (
            ('estimated_spent_usd', spent),
            ('reserved_usd', reserved),
            ('remaining_operating_usd', budget_v3.CAP - spent - reserved)):
        require(type(ledger.get(key)) in (int, float)
                and math.isfinite(ledger[key])
                and abs(ledger[key] - expected) < 1e-6,
                'Ledger summary changed; no reset/repair')
    return True


def validate(*, review, source_files, ledger, apps, campaign_root, source_root,
             proposal, tests, junit_sha, archive_sha, source_review_sha):
    """Compose pure guards. Never writes approval; never launches.

    All evidence bindings are required — omitting campaign_root, source_root,
    proposal, tests, junit_sha, archive_sha, or source_review_sha fails closed.
    Missing future sources, existing output identity, insufficient budget, or
    evidence drift also fail closed. Return value always has launch_approval=False.
    """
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
    refuse_existing_output(campaign_root)
    check_budget_capacity(
        ledger, output_exists=output_identity_present(campaign_root))
    prior = check_prior(campaign_root)
    sources = verify_source_files(source_root, review)
    return {
        'status': 'ordinary_dropout_v1_production_contract_validated_not_launch',
        'execution': NAME,
        'job': JOB,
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
            'review, immutable archive, and budget gates remain. $150 is not '
            'authorized. Smoke JSON is not assumed already on the cloud volume.'),
    }

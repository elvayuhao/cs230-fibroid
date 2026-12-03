"""Exact bounded resource-smoke contract. Pure guards; no launch on import."""
import math
from pathlib import Path

from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_runner as runner
from campaigns.elva_20261127 import budget_v2
from fibroid import paired_continuation as p

NAME = 'dropout_smoke_v1'
JOB = '20261201_' + NAME
TIMEOUT = 1800
STARTUP = 300
RESERVE = (TIMEOUT + STARTUP) / 3600 * 2 + .5
RESOURCES = {'gpu': 'A10G', 'cpu_max': 4, 'ram_max_mib': 16384, 'retries': 0}
SOURCE = Path('/opt/elva')
CANONICAL_RUNS = Path('/__modal/volumes/vo-8YwJhQf3TIVnwSXuB37IAH')
CAMPAIGN = 'elva_campaign_20261127'
FILES = tuple('campaigns/elva_20261127/' + name for name in (
    'dropout_runner.py', 'matched_dropout.py', 'dropout_mask_audit.py',
    'dropout_checkpoint_audit.py', 'dropout_parent_binding.py',
    'dropout_production_data.py', 'mean_teacher_mount_contract.py',
    'dropout_smoke_core.py', 'dropout_bounded_sink.py', 'dropout_resource_bounds.py',
    'dropout_resource_plan.py', 'dropout_wandb.py', 'budget_v2.py',
    'dropout_smoke_contract.py', 'dropout_smoke_worker.py',
    'modal_dropout_smoke.py', 'launch_dropout_smoke.py'))
NATIVE_AUDIT_SHA = '6b5107d64b91a9a584f2152831b7c5ba1bb7e0f75a5b07b93edffd8f99c51dae'
PRIOR = {'native_detail_v1/NATIVE_AUDIT.json': NATIVE_AUDIT_SHA,
         **{'paired_repair_v2/' + name: sha for name, sha in parent.BOUND_FILES.items()}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_hash(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def check_review(review, source_files, *, tests=None, junit_sha=None):
    require(type(source_files) is dict and set(source_files) == set(FILES)
            and all(valid_hash(h) for h in source_files.values()), 'Exact smoke source allowlist required')
    require(review.get('status') == 'approved_bounded_dropout_resource_smoke'
            and review.get('execution') == NAME
            and review.get('training_source_sha256') == parent.SOURCE
            and review.get('source_files') == source_files
            and review.get('required_evidence') == PRIOR, 'Exact immutable smoke review/evidence required')
    require(review.get('resources') == RESOURCES
            and review.get('timeout_seconds') == TIMEOUT
            and review.get('startup_seconds') == STARTUP
            and review.get('reservation_max_usd') == RESERVE
            and review.get('updates_per_arm') == 8
            and review.get('arms') == list(runner.ARMS)
            and review.get('production_protocol') == runner.PRODUCTION_FIXED,
            'Fixed bounded smoke resources/workload required')
    require(review.get('user_authorized_continuation') is True
            and review.get('include_source') is False
            and review.get('invocation') == 'spawn'
            and review.get('test_pixels_loaded') == 0
            and review.get('smoke_weights_reused') is False
            and review.get('network_uploads') is False
            and review.get('efficacy_claim') is False, 'Smoke safety scope drift')
    require(type(review.get('tests_passed')) is int and review['tests_passed'] >= 389
            and review.get('tests_failed') == 0 and review.get('tests_errors') == 0
            and review.get('tests_skipped') == 0 and valid_hash(review.get('test_report_sha256'))
            and valid_hash(review.get('independent_source_review_sha256')),
            'Full passing tests and separate source review required')
    if tests is not None:
        require(tests == review['tests_passed'], 'Test count mismatch')
    if junit_sha is not None:
        require(junit_sha == review['test_report_sha256'], 'Test report mismatch')


def verify_source_files(source_root, review):
    root = Path(source_root)
    require(root.is_absolute() and root.is_dir() and root.resolve() == root,
            'Canonical source root required')
    actual = {}
    for relative in FILES:
        path = parent.child_file(root, relative)
        actual[relative] = p.file_sha256(path)
    check_review(review, actual)
    require(p.source_digest() == parent.SOURCE, 'Frozen fibroid source changed')
    return actual


def check_prior(campaign_root):
    root = parent.canonical_directory(campaign_root)
    for relative, sha in PRIOR.items():
        require(p.file_sha256(parent.child_file(root, relative)) == sha,
                'Prior accepted evidence changed: ' + relative)
    for relative in ('native_detail_v1/FAILED.json', 'native_detail_v1/results/FAILED.json'):
        require(not (root / relative).exists(), 'Native prior failure blocks smoke')
    return {'native_audit_sha256': NATIVE_AUDIT_SHA,
            'parent_stays_incomplete': True, 'writes': False}


def check_idle(apps):
    require(type(apps) is list and all(type(a) is dict and a.get('state') == 'stopped'
            and str(a.get('tasks')) == '0' for a in apps), 'Active or uncertain app; no overlap')


def check_open_reservation(ledger):
    budget_v2.validate_authority(ledger)
    spent, reserved = budget_v2.totals(ledger)
    opened = [r for r in ledger['reservations'] if r.get('open')]
    require(len(opened) == 1 and opened[0].get('job') == JOB
            and opened[0].get('reserved_usd') == RESERVE
            and opened[0].get('timeout_s') == TIMEOUT + STARTUP,
            'Exact sole smoke reservation required')
    require(not any(e.get('job') == JOB for e in ledger['entries'])
            and spent + reserved <= budget_v2.CAP + 1e-8,
            'Previous smoke identity or budget cap')
    for key, expected in (('estimated_spent_usd', spent), ('reserved_usd', reserved),
                          ('remaining_operating_usd', budget_v2.CAP - spent - reserved)):
        require(type(ledger.get(key)) in (int, float)
                and math.isfinite(ledger[key]) and abs(ledger[key] - expected) < 1e-6,
                'Ledger summary changed; no reset/repair')
    return True

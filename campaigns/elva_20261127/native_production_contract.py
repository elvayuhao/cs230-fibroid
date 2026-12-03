"""Exact bounded production identity. Importing this module launches nothing."""
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_resource_smoke as smoke

NAME = 'native_detail_v1'
JOB = '20261130_' + NAME
TIMEOUT = 65700  # measured smoke extrapolation, 3x headroom + 1800s
STARTUP = 300
RESERVE = (TIMEOUT + STARTUP) / 3600 * 2 + .5
FILES = q.RUNTIME_FILES + tuple('campaigns/elva_20261127/' + x for x in (
    'budget_v2.py', 'audit_native_smoke_metadata.py', 'native_production_contract.py',
    'native_production_worker.py', 'modal_native_detail.py', 'launch_native_detail.py'))
REQUIRED = ('paired_repair_v2/results/split_ids.json',
    'efficiency_random_v1/EFFICIENCY_AUDIT.json', 'efficiency_random_v1/EFFICIENCY_COMPLETE.json',
    'native_smoke_v3/review.json', 'native_smoke_v3/cache/MANIFEST.json',
    'native_smoke_v3/cache/CACHE_COMPLETE.json', 'native_smoke_v3/results/SMOKE_COMPLETE.json',
    'native_smoke_v3/results/WORKLOAD.json', 'native_smoke_v3/results/profile/TIMING_PARTIAL.json',
    'native_smoke_v3/results/profile/reduced_detail_streams.json',
    'native_smoke_v3/results/profile/native_detail_streams.json')


def check_review(review, files, *, tests=None, junit_sha=None):
    if (review.get('status') != 'approved_native_detail_pilot' or review.get('execution') != NAME
            or review.get('protocol') != q.PROTOCOL or review.get('arms') != list(q.patches.ARMS)
            or review.get('training_source_sha256') != q.TRAINING_SHA
            or review.get('source_files') != files or set(files) != set(FILES)
            or review.get('timeout_seconds') != TIMEOUT or review.get('startup_seconds') != STARTUP
            or review.get('reservation_max_usd') != RESERVE
            or review.get('resources') != {'gpu': 'A10G', 'cpu_max': 4, 'ram_max_mib': 16384, 'retries': 0}
            or review.get('user_authorized_continuation') is not True
            or review.get('test_pixels_loaded') != 0 or review.get('include_source') is not False
            or review.get('invocation') != 'spawn' or review.get('wandb_access_required') != 'PRIVATE'
            or review.get('smoke_weights_reused') is not False
            or review.get('smoke_evidence_relative') != 'native_smoke_v3/results/SMOKE_COMPLETE.json'
            or review.get('smoke_evidence_sha256') != review.get('required_evidence', {}).get(REQUIRED[6])
            or set(review.get('required_evidence', {})) != set(REQUIRED)
            or not isinstance(review.get('tests_passed'), int) or review['tests_passed'] < 493
            or review.get('tests_failed') != 0 or review.get('tests_skipped') != 0):
        raise ValueError('Native production exact review/resources/protocol required')
    if tests is not None and tests != review['tests_passed']:
        raise ValueError('Full test count changed')
    if junit_sha is not None and junit_sha != review['test_report_sha256']:
        raise ValueError('Full test report changed')
    for sha in [*files.values(), *review['required_evidence'].values(),
                review.get('test_report_sha256'), review.get('resource_review_sha256')]:
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Invalid production evidence hash')
    if (review['cache_manifest_sha256'] != review['required_evidence'][REQUIRED[4]] or
            review['split_file_sha256'] != review['required_evidence'][REQUIRED[0]]):
        raise ValueError('Production cache/split identity mismatch')


def prior_check(root, review):
    for relative, sha in review['required_evidence'].items():
        if q.patches.file_hash(q.child(root, relative)) != sha:
            raise ValueError('Production prerequisite changed: ' + relative)
    report = q.read(q.child(root, REQUIRED[6]))
    if (report['status'] != 'native_resource_smoke_complete' or report['execution'] != 'native_smoke_v3'
            or report['estimate']['candidate_timeout_seconds'] != TIMEOUT
            or report['w0_file_sha256'] != q.p.W0_EXPECTED_SHA256
            or report['cache_manifest_sha256'] != review['cache_manifest_sha256']
            or report['test_pixels_loaded'] != 0):
        raise ValueError('Measured smoke does not support production bound')
    for relative in ('native_smoke_v3/FAILED.json', 'native_smoke_v3/results/FAILED.json',
                     'native_smoke_v3/cache/FAILED.json'):
        if q.child(root, relative).exists():
            raise ValueError('Smoke failed, production forbidden')
    return report


def check_idle(apps):
    if not isinstance(apps, list) or any(a.get('state') != 'stopped' or str(a.get('tasks')) != '0' for a in apps):
        raise RuntimeError('Active/uncertain app; no overlap')


def private_wandb(api=None):
    import wandb
    from wandb_gql import gql
    if api is None: api = wandb.Api(overrides={'base_url': q.p.BASE}, timeout=30)
    result = api.client.execute(gql('query { project(name: "umd-fibroid", '
        'entityName: "elvayu-stanford-university") { name access } }'))
    if result.get('project') != {'name': q.p.PROJECT, 'access': 'PRIVATE'}:
        raise RuntimeError('Private own W&B required before medical image upload')
    return {'entity': q.p.ENTITY, 'project': q.p.PROJECT, 'access': 'PRIVATE'}

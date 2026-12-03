"""Pure ordinary_dropout_v1 production worker around accepted pipeline.

Invoked by a future reviewed wrapper as::

  python -m campaigns.elva_20261127.dropout_production_worker \\
    --review /runs/elva_campaign_20261127/ordinary_dropout_v1/review.json \\
    --expected-review-sha256 <hash>

No Modal SDK, no ledger mutation, no launch authority. Emits only
``PRODUCTION_COMPLETE_PENDING_SUPERVISOR.json`` after the accepted pipeline;
never AUDIT_PASSED / PILOT_COMPLETE / launch approval.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
import time
import uuid
from pathlib import Path

import torch

from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_pipeline as pipe
from campaigns.elva_20261127 import dropout_production_contract as contract
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_runner as runner
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    resolve_reviewed_mount_child,
)
from fibroid import paired_augmentation as env
from fibroid import paired_continuation as p

LOGICAL_RUNS = Path('/runs')
ROOT = LOGICAL_RUNS / contract.CAMPAIGN
OWN = ROOT / contract.NAME
STUDY_NAME = 'study'
STUDY = OWN / STUDY_NAME
FIXED_REVIEW = OWN / 'review.json'
LEDGER_RELATIVE = 'elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
COMPLETE_NAME = 'PRODUCTION_COMPLETE_PENDING_SUPERVISOR.json'
STARTED_NAME = 'WORKER_STARTED.json'
FAILED_NAME = 'FAILED.json'
EXPECTED_BATCHES = contract.UPDATES_PER_ARM  # 12 * 291
PRODUCTION_VOLUMES = 36
PRODUCTION_MONTAGES = 824


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    return p.file_sha256(Path(path))


def peak_rss_bytes():
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == 'darwin' else raw * 1024


def inventory_tree(root):
    """Hash regular files; refuse any symlink instead of silently omitting it."""
    root = Path(root)
    rows = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(
                f'Artifact symlink refused in inventory: {path.relative_to(root)}')
        if path.is_file():
            rows[str(path.relative_to(root))] = {
                'sha256': file_hash(path), 'bytes': path.stat().st_size}
    return rows


def sole_open_reservation(ledger):
    """Exact sole open row content (contract already validated shape)."""
    contract.check_open_reservation(ledger)
    opened = [r for r in ledger['reservations'] if r.get('open')]
    require(len(opened) == 1, 'Exact sole open reservation required')
    return copy.deepcopy(opened[0])


def resolve_runs_child(relative):
    return Path(resolve_reviewed_mount_child(
        requested_root=LOGICAL_RUNS,
        reviewed_logical_root=LOGICAL_RUNS,
        approved_canonical_root=contract.CANONICAL_RUNS,
        relative_child=relative)['child_path'])


def apply_deterministic_runtime():
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def refuse_path(path, label):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(),
            f'Existing {label} identity refused')


def bind_review(review_path, expected_review_sha256):
    review_path = Path(review_path)
    require(review_path == FIXED_REVIEW, 'Fixed canonical own review path required')
    resolved = resolve_runs_child(
        f'{contract.CAMPAIGN}/{contract.NAME}/review.json')
    require(resolved == review_path.resolve() or resolved == review_path,
            'Review path escaped reviewed /runs volume')
    require(contract.valid_hash(expected_review_sha256),
            'Expected review SHA required')
    require(file_hash(review_path) == expected_review_sha256,
            'Expected review SHA mismatch')
    review = json.loads(review_path.read_text())
    contract.check_review(
        review, review['source_files'],
        tests=review['tests_passed'],
        junit_sha=review['test_report_sha256'],
        archive_sha=review['immutable_archive_sha256'],
        source_review_sha=review['independent_source_review_sha256'])
    return review


def read_ledger():
    return json.loads(resolve_runs_child(LEDGER_RELATIVE).read_text())


def assert_fresh_own_root(own):
    require(own.is_dir() and not own.is_symlink(),
            'Wrapper-owned execution root required')
    refuse_path(own / STARTED_NAME, 'worker-start')
    refuse_path(own / FAILED_NAME, 'failure')
    refuse_path(own / COMPLETE_NAME, 'pending-complete')
    refuse_path(STUDY, 'study')
    # Source/review archives prepared by the wrapper may exist under OWN.
    for banned in ('AUDIT_PASSED.json', 'PILOT_COMPLETE.json', 'DROPOUT_AUDIT.json'):
        refuse_path(own / banned, banned)


def _write_failure(own, payload):
    own = Path(own)
    require(own.is_dir() and not own.is_symlink(),
            'Failure requires wrapper-owned root')
    pending = own / COMPLETE_NAME
    if pending.exists() or pending.is_symlink():
        rejected = own / f'PRODUCTION_COMPLETE_PENDING_SUPERVISOR_rejected_{uuid.uuid4().hex}.json'
        pending.rename(rejected)
    study_complete = STUDY / pipe.COMPLETE_NAME
    if study_complete.exists() or study_complete.is_symlink():
        # Leave pipeline's own rename/failure path; never delete study evidence.
        pass
    record = {
        **payload,
        'attempt_id': uuid.uuid4().hex,
        'execution': contract.NAME,
        'job': contract.JOB,
        'acceptance_marker': False,
        'launch_approval': False,
    }
    attempt = own / f'FAILED_attempt_{record["attempt_id"]}.json'
    p.atomic_write_json(attempt, record)
    if not (own / FAILED_NAME).exists():
        p.atomic_write_json(own / FAILED_NAME, record)
    require(not (own / COMPLETE_NAME).exists(),
            'Failure must not leave authoritative pending-complete marker')
    return attempt


def _record_failure(own, payload, original):
    try:
        _write_failure(own, payload)
    except Exception as write_exc:
        note = f'{type(write_exc).__name__}: {write_exc}'
        try:
            original.worker_failure_record_error = note
        except Exception:
            pass
    raise original


def assert_audit_phase_schema(info, *, arm, phase, production_counts=True):
    """Match audit_dropout.audit_probabilities_and_qualitative phase fields."""
    require(type(info) is dict, f'{arm}/{phase}: phase info required')
    require('volumes' in info and 'montages' in info,
            f'{arm}/{phase}: real auditor schema uses volumes/montages')
    require('n_patients' not in info and 'n_slices' not in info,
            f'{arm}/{phase}: n_patients/n_slices are not auditor phase fields')
    require(info.get('dropout_active_during_eval') is False,
            f'{arm}/{phase}: dropout_active_during_eval must be False')
    if production_counts:
        require(info.get('volumes') == PRODUCTION_VOLUMES
                and info.get('montages') == PRODUCTION_MONTAGES,
                f'{arm}/{phase}: exact {PRODUCTION_VOLUMES} volumes / '
                f'{PRODUCTION_MONTAGES} montages required')


def _same_path(actual, expected):
    actual_path, expected_path = Path(actual), Path(expected)
    return (actual == str(expected_path)
            or actual_path == expected_path
            or (actual_path.exists() and expected_path.exists()
                and actual_path.resolve() == expected_path.resolve()))


def assert_pipeline_complete(complete, returned):
    """Read-back + exact production audit coverage from real auditor schema."""
    # JSON round-trip normalizes tuples→lists before equality.
    require(complete == json.loads(json.dumps(returned)),
            'PIPELINE_COMPLETE read-back mismatch')
    require(complete.get('status')
            == 'ordinary_dropout_pipeline_executed_and_audited_local_preparation',
            'Exact pipeline complete status required')
    require(complete.get('fixture_mode') == 'production'
            and complete.get('execution') == runner.EXECUTION
            and complete.get('launch_approval') is False
            and complete.get('acceptance_marker') is False,
            'Production pipeline envelope mismatch')
    require(_same_path(complete.get('study_root'), STUDY),
            'Pipeline study_root must be the fixed OWN/study path')
    require(_same_path(complete.get('results_root'), STUDY / pipe.RESULTS_NAME),
            'Pipeline results_root must be OWN/study/results')
    network = complete.get('network')
    require(type(network) is dict
            and network.get('injected_sink_may_network') is True,
            'Default production PrivateSink may network; envelope must say so')
    audit = complete.get('audit')
    require(type(audit) is dict
            and audit.get('status')
            == 'dropout_artifacts_checked_local_preparation'
            and audit.get('execution') == runner.EXECUTION
            and set(audit.get('arms', ())) == set(runner.ARMS)
            and audit.get('optimizer_updates_performed_by_auditor') == 0
            and audit.get('test_pixels_loaded') == 0
            and audit.get('acceptance_marker_written') is False
            and audit.get('launch_approval') is False
            and audit.get('fixture_mode') == 'production',
            'Full production audit status/execution/arms/optimizer required')
    arm_results = audit.get('arm_results')
    require(type(arm_results) is dict
            and set(arm_results) == set(runner.ARMS),
            'Both arm_results required')
    for arm in runner.ARMS:
        row = arm_results[arm]
        streams = row.get('streams')
        require(type(streams) is dict
                and streams.get('checked_batches') == EXPECTED_BATCHES
                and streams.get('checked_mask_batches') == EXPECTED_BATCHES,
                f'{arm}: expected {EXPECTED_BATCHES} checked batches and '
                f'checked_mask_batches')
        phases = row.get('phases')
        require(type(phases) is dict and set(phases) >= {'best', 'final'},
                f'{arm}: best/final phases required')
        for phase in ('best', 'final'):
            assert_audit_phase_schema(
                phases[phase], arm=arm, phase=phase, production_counts=True)
    for banned in (
            STUDY / 'AUDIT_PASSED.json',
            STUDY / 'PILOT_COMPLETE.json',
            STUDY / pipe.FAILED_NAME,
            STUDY / pipe.RESULTS_NAME / 'AUDIT_PASSED.json',
            STUDY / pipe.RESULTS_NAME / 'DROPOUT_AUDIT.json'):
        require(not banned.exists() and not banned.is_symlink(),
                f'Unexpected failure/acceptance marker: {banned.name}')


def refuse_post_pipeline_failure_markers(own):
    """Refuse owned FAILED markers including dangling symlinks after success path."""
    failed = Path(own) / FAILED_NAME
    require(not failed.exists() and not failed.is_symlink(),
            'Post-pipeline failure marker (including dangling symlink) refused')


def worker(review_path, expected_review_sha256, *, device='cuda'):
    """Fixed production entry. No configurable roots/data/model/logger callbacks."""
    require(device != 'cpu' and str(device).startswith('cuda'),
            'Production worker requires CUDA; CPU cannot masquerade as cloud')
    if not torch.cuda.is_available():
        raise RuntimeError('Production CUDA required; unavailable device refused')

    # Guards before any pixel load, logger, or optimizer.
    review = bind_review(review_path, expected_review_sha256)
    source_files = contract.verify_source_files(contract.SOURCE, review)
    campaign_root = ROOT.resolve(strict=True)
    prior = contract.check_prior(campaign_root)
    ledger = read_ledger()
    contract.check_open_reservation(ledger)
    mounts = data.verified_roots()
    require(p.source_digest() == parent.SOURCE, 'Frozen fibroid source mismatch')

    own = OWN
    assert_fresh_own_root(own)
    study = STUDY
    require(str(study) == str(own / STUDY_NAME),
            'Exact OWN/study path required for pipeline composition')

    reservation_before = sole_open_reservation(ledger)
    p.atomic_write_json(own / STARTED_NAME, {
        'execution': contract.NAME,
        'job': contract.JOB,
        'review_sha256': expected_review_sha256,
        'study_relative': f'{contract.CAMPAIGN}/{contract.NAME}/{STUDY_NAME}',
        'status': 'worker_started',
        'launch_approval': False,
        'network': {
            'worker_module_opens_sockets': False,
            'default_production_sink_may_network': True,
            'note': 'BoundedPrivateSink may perform private W&B I/O',
        },
    })

    started_mono = time.perf_counter()
    try:
        returned = pipe.run_production_pipeline(
            study,
            reviewed_execution_sources=review['source_files'],
            source_root=contract.SOURCE,
            sink_factory=None,
            device=device)
        elapsed = time.perf_counter() - started_mono
        require(math.isfinite(elapsed) and elapsed > 0, 'Finite worker elapsed required')

        # Rebind after pipeline; sole open reservation content must be unchanged.
        source_files_after = contract.verify_source_files(contract.SOURCE, review)
        require(source_files_after == source_files, 'Source map changed during train/audit')
        require(file_hash(FIXED_REVIEW) == expected_review_sha256,
                'Review bytes changed during train/audit')
        prior_after = contract.check_prior(ROOT.resolve(strict=True))
        require(prior_after['smoke_complete_sha256'] == prior['smoke_complete_sha256']
                and prior_after['smoke_supervisor_sha256']
                == prior['smoke_supervisor_sha256'],
                'Staged smoke evidence changed during train/audit')
        reservation_after = sole_open_reservation(read_ledger())
        require(reservation_after == reservation_before,
                'Sole open reservation content changed during train/audit')
        require(data.verified_roots() == mounts, 'Mount roots drifted during train/audit')

        complete_path = study / pipe.COMPLETE_NAME
        require(complete_path.is_file() and not complete_path.is_symlink(),
                'PIPELINE_COMPLETE.json required under OWN/study')
        complete = json.loads(complete_path.read_text())
        assert_pipeline_complete(complete, returned)
        refuse_post_pipeline_failure_markers(own)

        inventory = inventory_tree(own)
        require(type(inventory) is dict and inventory, 'Artifact inventory required')
        peak_rss = peak_rss_bytes()
        require(type(peak_rss) is int and peak_rss > 0, 'Finite peak RSS required')

        pending = {
            'status': 'ordinary_dropout_v1_production_complete_pending_supervisor',
            'execution': contract.NAME,
            'job': contract.JOB,
            'study_relative': f'{contract.CAMPAIGN}/{contract.NAME}/{STUDY_NAME}',
            'study_root': str(study),
            'results_root': str(study / pipe.RESULTS_NAME),
            'review_sha256': expected_review_sha256,
            'source_files_sha256': p.json_sha(source_files_after),
            'training_source_sha256': parent.SOURCE,
            'pipeline_complete_sha256': file_hash(complete_path),
            'artifact_inventory': inventory,
            'artifact_inventory_sha256': p.json_sha(
                {k: v['sha256'] for k, v in inventory.items()}),
            'prior_evidence': prior_after,
            'pipeline': complete,
            'open_reservation': reservation_after,
            'worker_elapsed_seconds': elapsed,
            'process_peak_rss_bytes': peak_rss,
            'peak_ram_mib': peak_rss / (1024 * 1024),
            'test_pixels_loaded': 0,
            'smoke_weights_reused': False,
            'acceptance_marker_written': False,
            'launch_approval': False,
            'supervisor_acceptance': False,
            'ledger_writes': False,
            'network': {
                'worker_module_opens_sockets': False,
                'default_production_sink_may_network': True,
                'pipeline_network': complete.get('network'),
                'note': (
                    'Default production sink is BoundedPrivateSink; private W&B '
                    'I/O may occur. Do not label the worker as network=false.'),
            },
            'writes': True,
            'note': (
                'Owned study outputs pending independent supervisor acceptance. '
                'Pipeline local-preparation status strings are not independent '
                'acceptance. Wrapper/launcher/staging/budget gates remain.'),
        }
        refuse_post_pipeline_failure_markers(own)
        p.atomic_write_json(own / COMPLETE_NAME, pending)
        refuse_post_pipeline_failure_markers(own)
        return pending
    except BaseException as exc:
        _record_failure(own, {
            'stage': 'production_worker',
            'error': f'{type(exc).__name__}: {exc}',
        }, exc)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', required=True)
    parser.add_argument('--expected-review-sha256', required=True)
    args = parser.parse_args(argv)
    apply_deterministic_runtime()
    env.require_pinned_remote_cpu()
    if not torch.cuda.is_available():
        raise RuntimeError('Reviewed CUDA production worker required')
    worker(args.review, args.expected_review_sha256, device='cuda')


if __name__ == '__main__':
    main()

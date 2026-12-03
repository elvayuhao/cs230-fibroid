"""Pure Dropout resource smoke worker: no Modal SDK, network or launch authority.

Invoked by the reviewed wrapper as:
  python -m campaigns.elva_20261127.dropout_smoke_worker \\
    --review <own/review.json> --expected-review-sha256 <hash>

Uses dropout_smoke_contract allowlist/schema. Completion is pending independent
resource review only; never production acceptance or permission to launch.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import shutil
import sys
import time
from pathlib import Path

import torch

from campaigns.elva_20261127 import dropout_bounded_sink as bounded_sink
from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_runner as runner
from campaigns.elva_20261127 import dropout_smoke_contract as c
from campaigns.elva_20261127 import dropout_smoke_core as smoke
from campaigns.elva_20261127.mean_teacher_mount_contract import (
    resolve_reviewed_mount_child,
)
from fibroid import paired_augmentation as env
from fibroid import paired_continuation as p

# Logical campaign roots; contract owns NAME/FILES/TIMEOUT/RESERVE schema.
LOGICAL_RUNS = Path('/runs')
ROOT = LOGICAL_RUNS / c.CAMPAIGN
OWN = ROOT / c.NAME
FIXED_REVIEW = OWN / 'review.json'
LEDGER = LOGICAL_RUNS / 'elva_campaign_20261116' / 'BUDGET_LEDGER_runtime.json'
COMPLETE_NAME = 'SMOKE_COMPLETE.json'
UPDATES = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    return p.file_sha256(Path(path))


def peak_rss_bytes():
    # Linux ru_maxrss is KiB; macOS reports bytes. Local tests are never cloud evidence.
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == 'darwin' else raw * 1024


def tree_bytes(root):
    total = 0
    for path in Path(root).rglob('*'):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return int(total)


def inventory_tree(root):
    root = Path(root)
    rows = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and not path.is_symlink():
            rows[str(path.relative_to(root))] = {
                'sha256': file_hash(path), 'bytes': path.stat().st_size}
    return rows


def private_logging_bound():
    """Exact reviewed allowance schema; NOT measured upload time."""
    return {
        'kind': 'enforced_unix_wall_deadlines_not_measured_upload_time',
        'source_sha256': file_hash(bounded_sink.__file__),
        'init_seconds': bounded_sink.INIT_SECONDS,
        'epoch_log_seconds': bounded_sink.LOG_SECONDS,
        'epoch_log_calls_per_arm': bounded_sink.EPOCH_LOG_CALLS,
        'finish_seconds': bounded_sink.FINISH_SECONDS,
        'failure_cleanup_seconds': bounded_sink.FAIL_SECONDS,
        'arms': 2,
        'pair_allowance_seconds': bounded_sink.maximum_pair_logging_seconds(),
    }


def projected_full_pair_output_bytes(profile_root):
    """Conservative full-12-epoch two-phase projection from measured smoke trees."""
    total = 0
    for arm in runner.ARMS:
        arm_root = Path(profile_root) / arm
        ckpt = (arm_root / 'smoke.pt').stat().st_size
        streams = (arm_root / 'smoke_streams.json').stat().st_size
        export = tree_bytes(arm_root / 'qualitative')
        total += 25 * ckpt + 2 * export + math.ceil(streams * (291 / 8) * 12)
    return int(total) + 512 * 1024 ** 2


def resolve_runs_child(relative):
    return Path(resolve_reviewed_mount_child(
        requested_root=LOGICAL_RUNS,
        reviewed_logical_root=LOGICAL_RUNS,
        approved_canonical_root=c.CANONICAL_RUNS,
        relative_child=relative)['child_path'])


def apply_deterministic_runtime():
    """Match archived paired_repair_v2 control compute flags before measuring."""
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Parent control archive has cudnn_allow_tf32 True; matmul TF32 stays False.
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def measure_runtime():
    environment = env.numerical_environment()
    compute = runner.measured_compute()
    require(environment['torch_threads'] == 4, 'Four CPU threads required before measure')
    return environment, compute


def reload_and_compare(prepared, environment, compute):
    """Keep original tensors alive; reload via known loader and compare inventories."""
    original_inventory = prepared['actual_tensor_inventory']
    require(original_inventory is prepared['actual_tensor_inventory'],
            'Original inventory reference must remain live')
    roots = prepared['roots']
    start = time.perf_counter()
    reloaded = parent.load_production_data(
        roots['parent'], roots['cache'], environment=environment, compute=compute)
    reload_seconds = time.perf_counter() - start
    require(reloaded['actual_tensor_inventory'] == original_inventory,
            'Reloaded tensor inventory mismatch')
    require(len(prepared['train']) == 204 and len(prepared['validation']) == 36,
            'Original 240-case evidence must remain after reload')
    require(prepared['actual_tensor_inventory'] == original_inventory,
            'Original inventory mutated during reload comparison')
    return reload_seconds, reloaded['actual_tensor_inventory']


def arm_resource_rows(profile):
    rows = {}
    for arm, measured in profile['arms'].items():
        rows[arm] = {
            'measured_updates': measured['measured_updates'],
            'input_preflight_epoch_seconds': measured['input_preflight_epoch_seconds'],
            'update_seconds': measured['update_seconds'],
            'validation_all_36_seconds': measured['validation_all_supplied_seconds'],
            'export_all_824_slices_seconds': measured['export_all_supplied_slices_seconds'],
            'audit_input_and_mask_batch_seconds': measured['audit_input_and_mask_batch_seconds'],
            'audit_infer_all_36_seconds': measured['audit_infer_and_decode_all_supplied_seconds'],
            'checkpoint_write_seconds': measured['checkpoint_write_seconds'],
            'checkpoint_sha256': measured['checkpoint_sha256'],
            'initialization_sha256': measured['initialization_sha256'],
            'output_audit': measured['output_audit'],
            'checkpoint_inspection': measured['checkpoint_inspection'],
            'smoke_weights_reused': measured['smoke_weights_reused'],
        }
    return rows


def worker(review_path, expected_review_sha256, *, device='cuda'):
    """Immutable own-identity resource smoke. No configurable roots or callbacks."""
    review_path = Path(review_path)
    require(review_path == FIXED_REVIEW, 'Fixed canonical own review path required')
    # Mount-bind the review path before any pixel decode.
    resolved_review = resolve_runs_child(f'{c.CAMPAIGN}/{c.NAME}/review.json')
    require(resolved_review == review_path.resolve() or resolved_review == review_path,
            'Review path escaped reviewed /runs volume')
    require(c.valid_hash(expected_review_sha256), 'Expected review SHA required')
    require(file_hash(review_path) == expected_review_sha256, 'Expected review SHA mismatch')
    review = json.loads(review_path.read_text())

    # Contract allowlist/schema + prior evidence + sole open reservation (read-only).
    source_files = c.verify_source_files(c.SOURCE, review)
    prior = c.check_prior(ROOT.resolve(strict=True))
    ledger = json.loads(resolve_runs_child(
        'elva_campaign_20261116/BUDGET_LEDGER_runtime.json').read_text())
    c.check_open_reservation(ledger)

    data.verified_roots()
    require(p.source_digest() == parent.SOURCE, 'Frozen fibroid source mismatch')

    own = OWN
    require(own.is_dir() and not own.is_symlink(), 'Wrapper-owned execution root required')
    complete = own / COMPLETE_NAME
    started = own / 'WORKER_STARTED.json'
    failed_path = own / 'FAILED.json'
    profile_root = own / 'profile'
    require(not complete.exists() and not complete.is_symlink(),
            'Existing smoke completion identity refused')
    require(not started.exists() and not started.is_symlink(),
            'Existing worker-start identity refused')
    require(not profile_root.exists() and not profile_root.is_symlink(),
            'Existing smoke profile identity refused')
    require(not failed_path.exists() and not failed_path.is_symlink(),
            'Existing failure identity refused')

    apply_deterministic_runtime()
    environment, compute = measure_runtime()

    p.atomic_write_json(started, {
        'execution': c.NAME, 'review_sha256': expected_review_sha256,
        'status': 'worker_started', 'launch_approval': False, 'network': False,
    })
    try:
        load_start = time.perf_counter()
        prepared = data.prepare_production_data(environment=environment, compute=compute)
        load_seconds = time.perf_counter() - load_start
        require(prepared['test_pixels_loaded'] == 0 and prepared['writes'] is False,
                'Unexpected pixel exposure or writes')
        require(len(prepared['train']) == 204 and len(prepared['validation']) == 36,
                'Full 240-case production coverage required')
        require(sum(len(c_['image']) for c_ in prepared['validation']) == 824,
                'Full 824 validation slices required')

        binding = prepared['binding']
        configs = {
            arm: runner.build_dropout_config(binding['config'], arm=arm,
                                             fixture_mode='production')
            for arm in runner.ARMS
        }
        profile = smoke.profile_pair(
            profile_root, train=prepared['train'], val=prepared['validation'],
            initial=prepared['initial_state'], configs=configs,
            parent_streams=binding['parent_streams'], split=binding['split'],
            mode='real_data', updates=UPDATES, device=device)

        reload_seconds, reload_inventory = reload_and_compare(
            prepared, environment, compute)

        peak_rss = peak_rss_bytes()
        if str(device).startswith('cuda') and torch.cuda.is_available():
            peak_gpu = int(torch.cuda.max_memory_allocated(device))
        else:
            peak_gpu = 0
        cloud_free = int(shutil.disk_usage(str(c.CANONICAL_RUNS)).free)
        projected = projected_full_pair_output_bytes(profile_root)
        require(math.isfinite(load_seconds) and load_seconds > 0, 'Finite load timing')
        require(math.isfinite(reload_seconds) and reload_seconds > 0, 'Finite reload timing')
        require(peak_rss > 0 and cloud_free > 0 and projected > 0, 'Finite resource values')

        # Fixed source/mount/W0/prior rechecks after profiling.
        c.verify_source_files(c.SOURCE, review)
        c.check_prior(ROOT.resolve(strict=True))
        require(file_hash(prepared['w0_path']) == data.W0_SHA256, 'W0 drifted after profile')
        require(data.verified_roots() == prepared['roots'],
                'Mount/evidence roots drifted after profile')
        # Reservation must remain the exact sole open smoke lease (read-only).
        c.check_open_reservation(json.loads(
            resolve_runs_child('elva_campaign_20261116/BUDGET_LEDGER_runtime.json').read_text()))

        logging_bound = private_logging_bound()
        require(logging_bound['pair_allowance_seconds'] == 3060,
                'Exact 3060s private logging allowance required')
        require('private_logging_was_measured' not in logging_bound,
                'Bound schema must not embed measurement disclaimer')

        report = {
            'status': 'dropout_resource_smoke_complete_pending_independent_review',
            'execution': c.NAME,
            'kind': 'raw_dropout_resource_smoke_evidence_not_reviewed',
            'review_sha256': expected_review_sha256,
            'source_files_sha256': p.json_sha(source_files),
            'training_source_sha256': parent.SOURCE,
            'w0_file_sha256': prepared['w0_file_sha256'],
            'resources': dict(c.RESOURCES),
            'timeout_seconds': c.TIMEOUT,
            'startup_seconds': c.STARTUP,
            'reservation_max_usd': c.RESERVE,
            'prior_evidence': prior,
            'counts': {
                'train': 204, 'validation': 36, 'unopened_test': 60,
                'validation_slices': 824, 'test_pixels_loaded': 0,
                'batch_size': 16, 'input_shape': [1, 256, 256],
            },
            'load_and_verify_all_240_seconds': load_seconds,
            'audit_reload_and_verify_all_240_seconds': reload_seconds,
            'audit_w0_all_36_seconds': max(
                profile['arms'][arm]['w0_all_supplied_seconds'] for arm in runner.ARMS),
            'artifact_hash_and_decode_seconds': sum(
                profile['arms'][arm]['audit_infer_and_decode_all_supplied_seconds']
                for arm in runner.ARMS),
            'arms': arm_resource_rows(profile),
            'kernel_profile': profile,
            'actual_tensor_inventory_sha256': p.json_sha(prepared['actual_tensor_inventory']),
            'reload_tensor_inventory_sha256': p.json_sha(reload_inventory),
            'process_peak_rss_bytes': peak_rss,
            'peak_ram_mib': peak_rss / (1024 * 1024),
            'gpu_peak_allocated_bytes': peak_gpu,
            'cloud_free_bytes': cloud_free,
            'projected_output_bytes': projected,
            'measured_smoke_output_bytes': tree_bytes(own),
            'artifact_inventory': inventory_tree(own),
            'private_logging_bound': logging_bound,
            'private_logging_was_measured': False,
            'environment': environment,
            'compute': compute,
            'test_pixels_loaded': 0,
            'smoke_weights_reused': False,
            'efficacy_claim': False,
            'network': False,
            'network_uploads': False,
            'shared_input_writes': False,
            'ledger_writes': False,
            'own_output_writes': True,
            'launch_approval': False,
            'resource_acceptance': False,
            'reviewed_real_dropout_resource_smoke': False,
            'measurement_scope': (
                'Cloud worker identity only when run under reviewed mounts/CUDA; '
                'local/synthetic monkeypatched tests are not real cloud measurements.'),
            'purpose': (
                'Raw resource evidence for independent Main review; never production '
                'acceptance, efficacy, or permission to launch.'),
        }
        p.atomic_write_json(complete, report)
        return report
    except BaseException as exc:
        p.atomic_write_json(failed_path, {
            'type': type(exc).__name__, 'error': str(exc),
            'execution': c.NAME, 'launch_approval': False,
            'resource_acceptance': False, 'network': False,
        })
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', required=True)
    parser.add_argument('--expected-review-sha256', required=True)
    args = parser.parse_args(argv)
    apply_deterministic_runtime()
    env.require_pinned_remote_cpu()
    if not torch.cuda.is_available():
        raise RuntimeError('Reviewed CUDA smoke required')
    worker(args.review, args.expected_review_sha256, device='cuda')


if __name__ == '__main__':
    main()

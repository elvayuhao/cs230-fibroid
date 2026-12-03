"""Fixed ordinary_dropout_v2 worker; no provider, ledger writes or launch authority.

The future wrapper owns the fresh execution root and sole reservation. This
worker invokes the accepted pipeline once; pending output is NOT supervisor
acceptance. All source/review/runtime/ledger bytes remain independently bound.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import resource
import stat
import sys
import time
import uuid
from pathlib import Path

import torch

from campaigns.elva_20261127 import dropout_parent_binding as parent
from campaigns.elva_20261127 import dropout_pipeline_v2 as pipe
from campaigns.elva_20261127 import dropout_production_contract_v2 as contract
from campaigns.elva_20261127 import dropout_packaging_contract_v2 as packaging
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_runner_v2 as runner
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as gate
from fibroid import paired_augmentation as env
from fibroid import paired_continuation as p

ROOT = contract.CANONICAL_RUNS / contract.CAMPAIGN
OWN = ROOT / contract.NAME
STUDY_NAME = 'study'
STUDY = OWN / STUDY_NAME
RESULTS = OWN / 'results'
FIXED_REVIEW = OWN / 'review.json'
LEDGER_RELATIVE = 'elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
COMPLETE_NAME = 'PRODUCTION_COMPLETE_PENDING_SUPERVISOR.json'
STARTED_NAME = 'WORKER_STARTED.json'
FAILED_NAME = 'FAILED.json'
EXPECTED_BATCHES = contract.UPDATES_PER_ARM
PRODUCTION_VOLUMES = 36
PRODUCTION_MONTAGES = 824


def require(ok, message):
    if not ok: raise ValueError(message)


def peak_rss_bytes():
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == 'darwin' else raw * 1024


def sole_open_reservation(ledger):
    contract.check_open_reservation(ledger)
    opened = [r for r in ledger['reservations'] if r.get('open')]
    require(len(opened) == 1, 'Exact sole open reservation required')
    return copy.deepcopy(opened[0])


def resolve_runs_child(relative):
    # No caller-controlled alias resolution; canonical path and all ancestors
    # are checked by the descriptor reader before actual use.
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Safe own volume child required')
    return contract.CANONICAL_RUNS / rel


def apply_deterministic_runtime():
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def refuse_path(path, label):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), f'Existing {label} identity refused')


def assert_fresh_own_root(own):
    require(own == OWN and own.is_dir() and not own.is_symlink()
            and own.resolve(strict=True) == own, 'Canonical wrapper-owned execution root required')
    require(OWN == contract.CANONICAL_RUNS / contract.OUTPUT_RELATIVE
            and STUDY == OWN / 'study' and RESULTS == OWN / 'results'
            and gate.EVIDENCE_ROOT == OWN / 'runtime_gate'
            and pipe.EXECUTION_ROOT == OWN and pipe.STUDY_ROOT == STUDY
            and pipe.RESULTS_ROOT == RESULTS, 'Fixed canonical v2 sibling layout required')
    for name in (STARTED_NAME, FAILED_NAME, COMPLETE_NAME, 'study', 'results',
                 'runtime_gate', 'AUDIT_PASSED.json', 'PILOT_COMPLETE.json', 'DROPOUT_AUDIT.json'):
        refuse_path(own / name, name)
    refuse_post_pipeline_failure_markers(own)


def _open_owner(own):
    require(own == OWN, 'Fixed worker owner required')
    fds = []
    try:
        gate._open_chain(own, fds)
        names = [(Path(*own.parts[:i+1]), gate._identity(fd), None)
                 for i, fd in enumerate(fds)]
        gate._verify_bindings(names)
        return {'path': own, 'fds': fds, 'names': names, 'created': {}, 'records': []}
    except BaseException as exc:
        raise gate._close_all(fds, exc)


def _verify_owner(owner):
    gate._verify_bindings(owner['names'])


def _owned_json(owner, name, payload):
    require(Path(name).name == name and name not in ('', '.', '..'), 'Owned basename required')
    _verify_owner(owner)
    raw = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    require(len(raw) <= packaging.MAX_BOUND_BYTES, 'Worker record exceeds bounded metadata limit')
    fd, failure, names = None, None, []
    try:
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=owner['fds'][-1])
        owner['created'][name] = {'file_identity': gate._identity(fd),
                                  'bytes_written': 0, 'write_sha256': hashlib.sha256(b'').hexdigest(),
                                  'persisted_readback_verified': False}
        written_hash = hashlib.sha256()
        offset = 0
        while offset < len(raw):
            count = os.write(fd, raw[offset:])
            require(count > 0, 'Worker metadata short write')
            written_hash.update(raw[offset:offset + count])
            offset += count
            owner['created'][name].update(bytes_written=offset,
                                         write_sha256=written_hash.hexdigest())
        os.fsync(fd)
        item = os.fstat(fd)
        names = [(OWN / name, gate._identity(fd),
                  (item.st_size, item.st_mtime_ns, item.st_ctime_ns))]
        os.fsync(owner['fds'][-1])
        os.lseek(fd, 0, os.SEEK_SET)
        chunks, remaining = [], len(raw) + 1
        while remaining:
            part = os.read(fd, min(65536, remaining))
            if not part: break
            chunks.append(part)
            remaining -= len(part)
        require(b''.join(chunks) == raw, 'Worker metadata readback mismatch')
        owner['created'][name]['persisted_readback_verified'] = True
        _verify_owner(owner)
        gate._verify_bindings(names)
    except BaseException as exc:
        failure = exc
    failure = gate._close_all([] if fd is None else [fd], failure)
    try:
        _verify_owner(owner)
        gate._verify_bindings(names)
    except BaseException as exc:
        if failure is None: failure = exc
        else: failure.add_note('Secondary worker record binding error: ' + repr(exc)[:2000])
    if failure is not None: raise failure
    owner['records'].extend(names)


def _pending_invalidation(owner):
    """Describe the original owned candidate without touching its pathname.

    POSIX stat+rename is not conditional on an inode. Retain every candidate or
    foreign replacement unchanged; exclusive failure records invalidate only
    the identity/bytes observed during OUR original write. A pending file alone
    is never authoritative. Failure to persist this record remains uncertain.
    """
    token = owner['created'].get(COMPLETE_NAME)
    return None if token is None else {
        'name': COMPLETE_NAME, 'original_owned_write': copy.deepcopy(token),
        'pending_invalidated': True, 'candidate_authoritative': False,
        'candidate_moved_or_deleted': False,
    }


def _write_failure(owner, payload):
    _verify_owner(owner)
    record = {**payload, 'attempt_id': uuid.uuid4().hex,
              'execution': contract.NAME, 'job': contract.JOB,
              'acceptance_marker': False, 'launch_approval': False,
              'pending_invalidation': _pending_invalidation(owner),
              'successful_worker_return': False}
    _owned_json(owner, 'FAILED_attempt_' + record['attempt_id'] + '.json', record)
    if not (OWN / FAILED_NAME).exists() and not (OWN / FAILED_NAME).is_symlink():
        _owned_json(owner, FAILED_NAME, record)


def _preserve_failure(owner, original):
    if STARTED_NAME not in owner['created']:
        return original  # No owned attempt: do not mutate preexisting namespaces.
    recovery = None
    try:
        _verify_owner(owner)
        recovery = _open_owner(OWN)
        require(recovery['names'] == owner['names'], 'Failure recovery namespace changed')
        recovery['created'] = dict(owner['created'])
        _write_failure(recovery, {'stage': 'production_worker',
                                 'error': repr(original)[:4000]},)
    except BaseException as exc:
        original.worker_failure_record_error = repr(exc)[:2000]
        original.add_note('Secondary worker failure record: ' + repr(exc)[:2000])
    finally:
        if recovery is not None:
            gate._close_all(recovery['fds'], original)
    return original


def bind_review(review_path, expected_review_sha256):
    require(Path(review_path) == FIXED_REVIEW, 'Fixed canonical own review path required')
    record = packaging.read_bound(FIXED_REVIEW, expected_sha256=expected_review_sha256,
                                  parse_json=True)
    review = record['json']
    contract.check_review(review, review['source_files'],
        tests=review['tests_passed'], junit_sha=review['test_report_sha256'],
        archive_sha=review['immutable_archive_sha256'],
        source_review_sha=review['independent_source_review_sha256'])
    packaging.check_packaging_source_files(
        review['source_files'], review['packaging_source_files'],
        packaging_helper_sha256=review['packaging_helper_sha256'])
    return record


def read_ledger():
    return packaging.read_bound(resolve_runs_child(LEDGER_RELATIVE), parse_json=True)


def _verify_sources(review):
    base = contract.verify_source_files(contract.SOURCE, review)
    full = packaging.verify_packaging_source_files(
        contract.SOURCE, base, review['packaging_source_files'],
        packaging_helper_sha256=review['packaging_helper_sha256'])
    packaging.verify_loaded_modules(contract.SOURCE, full,
                                    [sys.modules[__name__], packaging, pipe, contract, runner, gate])
    require(p.source_digest() == parent.SOURCE, 'Frozen loaded fibroid source mismatch')
    return full


def inventory_snapshot(root):
    """Stream regular artifacts without following aliases; retain inode bindings."""
    rows, bindings = {}, []
    namespace = packaging.tree_namespace(root, ignore_pycache=False)
    for path in sorted(Path(root).rglob('*')):
        require(not path.is_symlink(), 'Artifact symlink refused in inventory: ' + str(path))
        if not path.is_file(): continue
        fds, names, failure = [], [], None
        try:
            directory = gate._open_chain(path.parent, fds)
            names = [(Path(*path.parent.parts[:i+1]), gate._identity(fd), None)
                     for i, fd in enumerate(fds)]
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
            fds.append(fd)
            item = os.fstat(fd)
            require(stat.S_ISREG(item.st_mode) and item.st_size <= 2**31,
                    'Bounded regular artifact required')
            names.append((path, gate._identity(fd),
                          (item.st_size, item.st_mtime_ns, item.st_ctime_ns)))
            digest, total = hashlib.sha256(), 0
            while True:
                part = os.read(fd, 1024 * 1024)
                if not part: break
                total += len(part)
                require(total <= item.st_size, 'Artifact changed during inventory')
                digest.update(part)
            require(total == item.st_size, 'Artifact short read')
            gate._verify_bindings(names)
            rows[str(path.relative_to(root))] = {'sha256': digest.hexdigest(), 'bytes': total}
        except BaseException as exc:
            failure = exc
        failure = gate._close_all(fds, failure)
        try: gate._verify_bindings(names)
        except BaseException as exc:
            if failure is None: failure = exc
            else: failure.add_note('Secondary inventory binding error: ' + repr(exc)[:2000])
        if failure is not None: raise failure
        bindings.extend(names)
    gate._verify_bindings(bindings)
    require(packaging.tree_namespace(root, ignore_pycache=False) == namespace,
            'Artifact directory entries changed during inventory')
    return {'rows': rows, 'bindings': bindings, 'namespace': namespace}


def inventory_tree(root):
    return inventory_snapshot(root)['rows']


def _verify_inventory(snapshot, owner):
    gate._verify_bindings(snapshot['bindings'])
    current = packaging.tree_namespace(OWN, ignore_pycache=False)
    if COMPLETE_NAME in owner['created']:
        current.pop(COMPLETE_NAME, None)  # The sole permitted post-inventory addition.
    require(current == snapshot['namespace'], 'Artifact directory entries changed after inventory')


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
    return type(actual) is str and actual == str(expected)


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
    require(_same_path(complete.get('results_root'), RESULTS),
            'Pipeline results_root must be OWN/results')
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
            RESULTS / 'AUDIT_PASSED.json',
            RESULTS / 'DROPOUT_AUDIT.json'):
        require(not banned.exists() and not banned.is_symlink(),
                f'Unexpected failure/acceptance marker: {banned.name}')



def refuse_post_pipeline_failure_markers(own):
    # Unique records are authoritative failure evidence even when canonical
    # FAILED persistence failed. Never silently inventory them as success.
    for path in Path(own).rglob('*'):
        name = path.name
        failed = name in (FAILED_NAME, pipe.FAILED_NAME) or name.startswith((
            'FAILED_attempt_', 'PIPELINE_FAILED_attempt_', 'PRODUCTION_INVALIDATED_',
            'PRODUCTION_COMPLETE_PENDING_SUPERVISOR_rejected_', 'PIPELINE_COMPLETE_rejected_'))
        require(not failed, 'Retained failure/invalidation marker refused: ' + str(path))
        require(not path.is_symlink(), 'Output symlink refused before success: ' + str(path))


def _runtime_complete(complete, sources, owner):
    require(complete.get('execution_directory_identity') == owner['names'][-1][1],
            'Pipeline execution owner identity mismatch')
    binding = complete.get('runtime_gate')
    require(type(binding) is dict and type(binding.get('packet')) is dict,
            'Actual runtime gate receipt and packet required')
    packet = binding['packet']
    require(packet.get('execution') == contract.NAME and packet.get('job') == contract.JOB
            and packet.get('evidence_phase') == 'BEFORE_GUARD_AND_CONSUMER'
            and packet.get('field_differences') == {'environment': [], 'compute': []}
            and packet.get('failure') is None
            and packet.get('failed_v1_values_reconstructed') is False,
            'Runtime gate phase/identity/differences mismatch')
    pipe._check_runtime_binding({
        'runtime_gate': binding, 'reviewed_execution_sources': sources,
        'source_root': str(contract.SOURCE),
        'execution_directory_identity': owner['names'][-1][1]})


def worker(review_path, expected_review_sha256, *, device='cuda'):
    """Fixed full production composition; no caller roots/data/runtime callbacks."""
    require(device != 'cpu' and str(device).startswith('cuda'),
            'Production worker requires CUDA; CPU cannot masquerade as cloud')
    if not torch.cuda.is_available(): raise RuntimeError('Production CUDA required')
    owner = _open_owner(OWN)
    failure, pending, complete_record, artifact_snapshot = None, None, None, None
    try:
        assert_fresh_own_root(OWN)
        review_record = bind_review(review_path, expected_review_sha256)
        review = review_record['json']
        sources = _verify_sources(review)
        prior = contract.check_prior(ROOT)
        ledger_record = read_ledger()
        reservation = sole_open_reservation(ledger_record['json'])
        mounts = data.verified_roots()
        _verify_owner(owner)
        gate._verify_bindings(review_record['bindings'] + ledger_record['bindings'])
        _owned_json(owner, STARTED_NAME, {
            'execution': contract.NAME, 'job': contract.JOB,
            'review_sha256': expected_review_sha256, 'status': 'worker_started',
            'source_files_sha256': p.json_sha(sources),
            'launch_approval': False, 'supervisor_acceptance': False,
            'network': {'worker_module_opens_sockets': False,
                        'default_production_sink_may_network': True}})
        # Fixed deterministic setup; the ONLY measurement/consumer is the pipeline gate.
        apply_deterministic_runtime()
        env.require_pinned_remote_cpu()
        _verify_owner(owner)
        gate._verify_bindings(owner['records'] + review_record['bindings']
                              + ledger_record['bindings'])
        refuse_post_pipeline_failure_markers(OWN)
        started = time.perf_counter()
        returned = pipe.run_production_pipeline(
            STUDY, reviewed_execution_sources=sources, source_root=contract.SOURCE,
            sink_factory=None, device=device)
        elapsed = time.perf_counter() - started
        require(math.isfinite(elapsed) and elapsed > 0, 'Finite worker elapsed required')
        _verify_owner(owner)
        gate._verify_bindings(owner['records'])
        complete_record = packaging.read_bound(STUDY / pipe.COMPLETE_NAME, parse_json=True)
        complete = complete_record['json']
        assert_pipeline_complete(complete, returned)
        _runtime_complete(complete, sources, owner)

        def rebind():
            _verify_owner(owner)
            gate._verify_bindings(owner['records'])
            gate._verify_bindings(review_record['bindings'] + ledger_record['bindings']
                                  + complete_record['bindings'])
            require(bind_review(FIXED_REVIEW, expected_review_sha256)['raw'] == review_record['raw'],
                    'Review bytes changed during train/audit')
            require(_verify_sources(review) == sources, 'Source map changed during train/audit')
            require(contract.check_prior(ROOT) == prior, 'Prior evidence changed during train/audit')
            after = read_ledger()
            require(sole_open_reservation(after['json']) == reservation,
                    'Sole open reservation content changed during train/audit')
            require(after['raw'] == ledger_record['raw'] and after['json'] == ledger_record['json'],
                    'Entire ledger changed during train/audit')
            require(data.verified_roots() == mounts, 'Mount roots drifted during train/audit')
            require(packaging.read_bound(STUDY / pipe.COMPLETE_NAME,
                    expected_sha256=complete_record['sha256'], parse_json=True)['json'] == complete,
                    'Pipeline complete parsed bytes changed')
            _runtime_complete(complete, sources, owner)
            refuse_post_pipeline_failure_markers(OWN)
            if artifact_snapshot is not None:
                _verify_inventory(artifact_snapshot, owner)
            gate._verify_bindings(review_record['bindings'] + ledger_record['bindings']
                                  + complete_record['bindings'])
            _verify_owner(owner)

        rebind()
        artifact_snapshot = inventory_snapshot(OWN)
        inventory = artifact_snapshot['rows']
        require(type(inventory) is dict and inventory, 'Artifact inventory required')
        peak_rss = peak_rss_bytes()
        require(type(peak_rss) is int and peak_rss > 0, 'Finite peak RSS required')
        pending = {
            'status': 'ordinary_dropout_v2_production_complete_pending_supervisor',
            'execution': contract.NAME, 'job': contract.JOB,
            'study_relative': contract.OUTPUT_RELATIVE + '/study',
            'study_root': str(STUDY), 'results_root': str(RESULTS),
            'review_sha256': expected_review_sha256,
            'source_files_sha256': p.json_sha(sources),
            'packaging_source_files': sources,
            'training_source_sha256': parent.SOURCE,
            'pipeline_complete_sha256': complete_record['sha256'],
            'artifact_inventory': inventory,
            'artifact_inventory_sha256': p.json_sha({k:v['sha256'] for k,v in inventory.items()}),
            'prior_evidence': prior, 'pipeline': complete,
            'open_reservation': reservation, 'ledger_sha256': ledger_record['sha256'],
            'worker_elapsed_seconds': elapsed, 'process_peak_rss_bytes': peak_rss,
            'peak_ram_mib': peak_rss / 1024**2,
            'test_pixels_loaded': 0, 'smoke_weights_reused': False,
            'acceptance_marker_written': False, 'launch_approval': False,
            'supervisor_acceptance': False, 'ledger_writes': False,
            'network': {'worker_module_opens_sockets': False,
                        'default_production_sink_may_network': True,
                        'pipeline_network': complete['network']},
            'writes': True,
            'note': ('Candidate alone is never completion: require successful worker exit, '
                     'no failure/invalidation records, and independent supervisor artifact acceptance. '
                     'Retained candidates can be invalidated by later FAILED records.'),
        }
        rebind()
        _owned_json(owner, COMPLETE_NAME, pending)
        rebind()
    except BaseException as exc:
        failure = exc
    failure = gate._close_all(owner['fds'], failure)
    try:
        _verify_owner(owner)
        if failure is None:
            gate._verify_bindings(owner['records'])
            # All evidence rechecked after close as well as before the marker.
            rebind()
    except BaseException as exc:
        if failure is None: failure = exc
        else: failure.add_note('Secondary final worker binding error: ' + repr(exc)[:2000])
    if failure is not None:
        raise _preserve_failure(owner, failure)
    return pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', required=True)
    parser.add_argument('--expected-review-sha256', required=True)
    args = parser.parse_args(argv)
    worker(args.review, args.expected_review_sha256)


if __name__ == '__main__':
    main()

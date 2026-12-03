"""Fixed v2 wrapper. Declaration is not launch approval; no local spawn CLI.

Tests inject an inert SDK before import. The fixed paid entry has only immutable
review bytes/hash, never caller roots, data, model, runtime or skip switches.
Ledger commits are one-shot. Lost acknowledgements mean UNKNOWN, not rollback.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import queue
import stat
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import modal

from campaigns.elva_20261127 import budget_v4 as budget
from campaigns.elva_20261127 import dropout_packaging_contract_v2 as pkg
from campaigns.elva_20261127 import dropout_production_contract_v2 as c
from campaigns.elva_20261127 import dropout_production_worker_v2 as worker
from campaigns.elva_20261127 import dropout_pipeline_v2 as pipe
from campaigns.elva_20261127 import dropout_runtime_gate_v2 as gate
from campaigns.elva_20261127 import dropout_production_data as data
from campaigns.elva_20261127 import dropout_wandb_v2 as wandb_cfg
from campaigns.elva_20261127.mean_teacher_mount_contract import verify_reviewed_mount_roots
from fibroid import paired_continuation as p

REPO = Path(__file__).resolve().parents[2]
SOURCE = c.SOURCE
ROOT = c.CANONICAL_RUNS / c.CAMPAIGN
OWN = ROOT / c.NAME
LEDGER = c.CANONICAL_RUNS / worker.LEDGER_RELATIVE
JOURNAL = LEDGER.parent / (c.JOB + '_ledger_journal')
RESOURCE_EVIDENCE_DIR = SOURCE / 'resource-evidence'
LOCAL_EVIDENCE_DIR = REPO / 'campaigns/elva_20261127/run_outputs/dropout_v2_resource_evidence'
EVIDENCE = {
    'smoke_supervisor.json': (c.SMOKE_SUPERVISOR_REL, c.SMOKE_SUPERVISOR_SHA),
    'smoke_complete.json': (c.SMOKE_COMPLETE_REL, c.SMOKE_COMPLETE_SHA),
    'failed_v1.json': (c.FAILED_V1_REL, c.FAILED_V1_SHA),
    'probe_observation.json': (c.PROBE_OBSERVATION_REL, c.PROBE_OBSERVATION_SHA),
    'probe_acceptance.json': (c.PROBE_ACCEPTANCE_REL, c.PROBE_ACCEPTANCE_SHA),
}
WORKER_MODULE = 'campaigns.elva_20261127.dropout_production_worker_v2'
COMPLETE_NAME = worker.COMPLETE_NAME
STARTED_NAME = 'WRAPPER_STARTED.json'
POLL_SECONDS, COMMIT_EVERY_SECONDS = 5, 60
TERMINATE_GRACE_SECONDS, KILL_WAIT_SECONDS = 20, 15
DEADLINE_MARGIN_SECONDS, COMMIT_TIMEOUT_SECONDS = 120, 60
WRAPPER_REL = 'campaigns/elva_20261127/modal_dropout_v2.py'


def require(ok, message):
    if not ok: raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def secondary(primary, label, error):
    note = label + ': ' + repr(error)[:3000]
    primary.add_note(note)
    notes = list(getattr(primary, 'wrapper_secondary_failures', []))
    primary.wrapper_secondary_failures = notes + [note]
    if getattr(error, 'ledger_uncertain', False): primary.ledger_uncertain = True
    return primary


class BoundDirectory:
    """Held descriptor namespace; exclusive writes never follow replacement paths."""
    def __init__(self, path):
        self.path, self.fds, self.names, self.records = Path(path), [], [], []
        try:
            gate._open_chain(self.path, self.fds)
            self.names = [(Path(*self.path.parts[:i+1]), gate._identity(fd), None)
                          for i, fd in enumerate(self.fds)]
            self.verify()
        except BaseException as exc:
            raise gate._close_all(self.fds, exc)

    def verify(self):
        gate._verify_bindings(self.names + self.records)

    def close(self, primary=None):
        failure = gate._close_all(self.fds, primary)
        try: self.verify()
        except BaseException as exc:
            failure = exc if failure is None else secondary(failure, 'directory cleanup', exc)
        return failure

    def mkdir(self, relative):
        parts = Path(relative).parts
        require(parts and not Path(relative).is_absolute()
                and all(x not in ('..', '.') for x in parts), 'Safe relative directory required')
        current = self
        opened = []
        failure, result = None, None
        try:
            for name in parts:
                current.verify()
                os.mkdir(name, 0o700, dir_fd=current.fds[-1])
                child = BoundDirectory(current.path / name)
                opened.append(child)
                # Bind the created directory BEFORE a durability callback can
                # replace its pathname. Keep every ancestor for later writes.
                self.records.extend(child.names)
                os.fsync(current.fds[-1])
                child.verify(); self.verify()
                current.verify()
                current = child
            result = opened.pop()
        except BaseException as exc: failure = exc
        for item in reversed(opened): failure = item.close(failure)
        if failure is not None:
            if result is not None: failure = result.close(failure)
            raise failure
        return result

    def write_new(self, name, raw):
        require(Path(name).name == name and name not in ('', '.', '..'), 'Owned basename required')
        require(type(raw) is bytes and len(raw) <= pkg.MAX_BOUND_BYTES, 'Bounded raw bytes required')
        self.verify()
        fd, failure, tokens = None, None, []
        try:
            fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=self.fds[-1])
            at = 0
            while at < len(raw):
                n = os.write(fd, raw[at:]); require(n > 0, 'Short exclusive write')
                at += n
            os.fsync(fd); os.fsync(self.fds[-1])
            item = os.fstat(fd)
            tokens = [(self.path / name, gate._identity(fd),
                       (item.st_size, item.st_mtime_ns, item.st_ctime_ns))]
            os.lseek(fd, 0, os.SEEK_SET)
            got = bytearray()
            while len(got) <= len(raw):
                block = os.read(fd, min(65536, len(raw) + 1 - len(got)))
                if not block: break
                got.extend(block)
            require(bytes(got) == raw, 'Exclusive write readback mismatch')
            self.verify(); gate._verify_bindings(tokens)
        except BaseException as exc: failure = exc
        failure = gate._close_all([] if fd is None else [fd], failure)
        try: self.verify(); gate._verify_bindings(tokens)
        except BaseException as exc:
            failure = exc if failure is None else secondary(failure, 'write cleanup', exc)
        if failure is not None: raise failure
        self.records.extend(tokens)
        return {'path': str(self.path / name), 'sha256': digest(raw),
                'bytes': len(raw), 'bindings': tokens}


def _child_directory(parent, relative):
    """Create only missing ordinary directories, binding each existing component."""
    parts = Path(relative).parts
    require(parts and not Path(relative).is_absolute() and '..' not in parts,
            'Safe child directory required')
    current, opened, failure = parent, [], None
    try:
        for name in parts:
            current.verify()
            path = current.path / name
            created = not path.exists() and not path.is_symlink()
            if created: os.mkdir(name, 0o700, dir_fd=current.fds[-1])
            child = BoundDirectory(path)
            opened.append(child)
            parent.records.extend(child.names)
            if created: os.fsync(current.fds[-1])
            child.verify(); parent.verify(); current.verify(); current = child
        result = opened.pop()
    except BaseException as exc: failure = exc; result = None
    for item in reversed(opened): failure = item.close(failure)
    if failure is not None:
        if result is not None: failure = result.close(failure)
        raise failure
    return result


def _write_relative(parent, relative, raw, *, existing_same=False):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Safe relative file required')
    directory = parent if rel.parent == Path('.') else _child_directory(parent, rel.parent)
    failure, record = None, None
    try:
        directory.verify()
        path = directory.path / rel.name
        if existing_same and (path.exists() or path.is_symlink()):
            record = pkg.read_bound(path, expected_sha256=digest(raw))
            require(record['raw'] == raw, 'Existing evidence differs; never overwrite')
        else:
            record = directory.write_new(rel.name, raw)
        parent.records.extend(directory.names + record['bindings'])
        directory.verify(); parent.verify()
    except BaseException as exc: failure = exc
    if directory is not parent: failure = directory.close(failure)
    try: parent.verify(); gate._verify_bindings(record['bindings'] if record else [])
    except BaseException as exc:
        failure = exc if failure is None else secondary(failure, 'child write cleanup', exc)
    if failure is not None: raise failure
    return record


def building_local_modal_image():
    fn = getattr(modal, 'is_local', None)
    return True if fn is None else bool(fn())


def stage_image(img):
    """Exact declarations. Local absence refuses; remote never reads run_outputs."""
    local = building_local_modal_image()
    bindings = []
    for rel in pkg.packaging_candidate_rels():
        path = REPO / rel
        if local:
            record = pkg.read_bound(path)
            bindings.extend(record['bindings'])
            if rel in c.FROZEN_FILES:
                require(record['sha256'] == c.FROZEN_FILES[rel], 'Frozen image source differs')
            if rel == pkg.LAUNCHER_REL: pkg.refuse_diagnostic_launcher(path, record['raw'])
        img = img.add_local_file(path, str(SOURCE / rel))
    if local: pkg.staged_fibroid_digest(REPO)
    for path in sorted((REPO / 'fibroid').glob('*.py')):
        if local: bindings.extend(pkg.read_bound(path)['bindings'])
        img = img.add_local_file(path, str(SOURCE / 'fibroid' / path.name))
    for name, (_, expected) in EVIDENCE.items():
        if local:
            record = pkg.read_bound(LOCAL_EVIDENCE_DIR / name, expected_sha256=expected)
            bindings.extend(record['bindings'])
            img = img.add_local_file(LOCAL_EVIDENCE_DIR / name, str(RESOURCE_EVIDENCE_DIR / name))
    gate._verify_bindings(bindings)
    return img


app = modal.App('umd-fibroid-elva-ordinary-dropout-v2', include_source=False)
data_volume = modal.Volume.from_name('umd-fibroid')
output_volume = modal.Volume.from_name('umd-fibroid-elva-runs')
image = stage_image(modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch==2.5.1', 'numpy==2.1.3', 'scipy==1.14.1',
    'wandb==0.19.8', 'tqdm==4.67.1', 'pillow==11.0.0').env({
        'ATEN_CPU_CAPABILITY': 'default', 'OMP_NUM_THREADS': '4',
        'MKL_NUM_THREADS': '4', 'PYTHONPATH': '/opt/elva',
        'PYTHONDONTWRITEBYTECODE': '1'}))


def verify_mounts():
    proof = verify_reviewed_mount_roots(requested_root=data.LOGICAL_RUNS,
        reviewed_logical_root=data.LOGICAL_RUNS, approved_canonical_root=c.CANONICAL_RUNS)
    require(ROOT == c.CANONICAL_RUNS / c.CAMPAIGN and OWN == ROOT / c.NAME
            and worker.OWN == OWN and worker.STUDY == OWN / 'study'
            and worker.RESULTS == OWN / 'results' and worker.FIXED_REVIEW == OWN / 'review.json'
            and gate.EVIDENCE_ROOT == OWN / 'runtime_gate'
            and LEDGER == c.CANONICAL_RUNS / worker.LEDGER_RELATIVE
            and JOURNAL == LEDGER.parent / (c.JOB + '_ledger_journal'), 'Fixed canonical layout required')
    return proof, data.verified_roots()


def verify_sources(review, *, copied=None):
    root = SOURCE if copied is None else Path(copied)
    full = pkg.verify_packaging_source_files(root, review['source_files'],
        review['packaging_source_files'], packaging_helper_sha256=review['packaging_helper_sha256'])
    if copied is None:
        pkg.verify_loaded_modules(SOURCE, full,
            [sys.modules[__name__], c, pkg, worker, pipe, gate, wandb_cfg, budget])
        require(p.source_digest() == c.parent.SOURCE, 'Loaded fibroid source changed')
    return full


def verify_evidence():
    return {name: pkg.read_bound(RESOURCE_EVIDENCE_DIR / name, expected_sha256=sha)
            for name, (_, sha) in EVIDENCE.items()}


def install_evidence(root, records):
    for name, (rel, _) in EVIDENCE.items():
        record = records[name]
        gate._verify_bindings(record['bindings'])
        _write_relative(root, rel, record['raw'], existing_same=True)
        gate._verify_bindings(record['bindings'])
    root.verify()


def parse_review(raw, expected):
    require(type(raw) is str and len(raw.encode()) <= pkg.MAX_BOUND_BYTES
            and c.valid_hash(expected) and digest(raw.encode()) == expected,
            'Exact bounded immutable review bytes/hash required')
    review = json.loads(raw)
    c.check_review(review, review['source_files'], tests=review['tests_passed'],
        junit_sha=review['test_report_sha256'], archive_sha=review['immutable_archive_sha256'],
        source_review_sha=review['independent_source_review_sha256'])
    pkg.check_packaging_source_files(review['source_files'], review['packaging_source_files'],
        packaging_helper_sha256=review['packaging_helper_sha256'])
    require(wandb_cfg.ENTITY == 'elvayu-stanford-university'
            and wandb_cfg.PROJECT == 'umd-fibroid'
            and wandb_cfg.BASE == 'https://api.forge.coreweave.com', 'Fixed private W&B identity required')
    return review


def preflight_ledger():
    record = pkg.read_bound(LEDGER, expected_sha256=c.BASELINE_RAW_SHA, parse_json=True)
    value = record['json']
    c.check_ledger_bytes(record['raw'], value)
    require((budget.TOTAL, budget.CAP, budget.BUFFER) == (200., 190., 10.), 'Current200 authority required')
    c.check_budget_capacity(value, output_exists=OWN.exists() or OWN.is_symlink())
    require(not any(x.get('open') for x in value['reservations'])
            and not any(x.get('job') == c.JOB for x in value['entries'] + value['reservations']),
            'No existing/open job allowed')
    return record


def reserved_bytes(before, owner, review_sha):
    value = copy.deepcopy(before)
    value['reservations'].append({'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
        'timeout_s': c.TIMEOUT + c.STARTUP, 'created_unix': time.time(),
        'owner': owner, 'review_sha256': review_sha,
        'purpose': 'fixed_v2_pair_full_audit_private_bounded_logging_pending_supervisor'})
    budget.refresh(value); c.check_open_reservation(value)
    return json_bytes(value)


def settled_bytes(acquired, status, elapsed):
    value = json.loads(acquired)
    c.check_open_reservation(value)
    value['reservations'][-1].update(open=False, status=status, closed_unix=time.time())
    value['entries'].append({'job': c.JOB, 'estimated_usd': c.RESERVE,
        'reserved_usd': c.RESERVE, 'elapsed_s': elapsed, 'status': status,
        'gpu': 'A10G', 'note': 'Conservative full reservation allocation; NOT provider invoice'})
    budget.refresh(value)
    require(value['entries'][:-1] == json.loads(acquired)['entries']
            and value['reservations'][:-1] == json.loads(acquired)['reservations'][:-1],
            'Settlement history changed')
    return json_bytes(value)


def bounded_commit(volume, seconds):
    """Timeout is uncertainty: a daemon RPC may finish; caller must not retry."""
    require(0 < seconds <= COMMIT_TIMEOUT_SECONDS, 'Bounded commit deadline required')
    result = queue.Queue(maxsize=1)
    def invoke():
        try: volume.commit(); result.put((True, None))
        except BaseException as exc: result.put((False, exc))
    thread = threading.Thread(target=invoke, daemon=True)
    thread.start(); thread.join(seconds)
    if thread.is_alive():
        error = TimeoutError('Volume commit outcome UNKNOWN; no retry')
        error.ledger_uncertain = True
        raise error
    ok, exc = result.get_nowait()
    if not ok:
        exc.ledger_uncertain = True
        raise exc


def transition_output_guard(phase, owner, candidate, failure_receipts):
    """Fixed phase-specific output authority; never an injected callback/skip."""
    require(phase in ('reserve', 'settlement', 'failed_settlement'), 'Fixed ledger phase required')
    if phase == 'reserve':
        require(owner is None and candidate is None and failure_receipts is None,
                'Reservation cannot carry settlement output authority')
        return
    require(type(owner) is BoundDirectory and owner.path == OWN,
            'Actual held owned execution directory required for settlement')
    owner.verify()
    if phase == 'settlement':
        require(type(candidate) is dict and failure_receipts is None,
                'Success settlement requires only the retained candidate snapshot')
        refuse_failure_records(); rebind_inventory(candidate)
    else:
        require(candidate is None, 'Failure settlement cannot carry success candidate')
        verify_failure_receipts(owner, failure_receipts)
    owner.verify()


def replace_ledger(journal, phase, expected, replacement, volume, seconds, *,
                   owner=None, candidate=None, failure_receipts=None):
    """One-shot exact-byte transition. No rollback/reopen after ambiguous IO.

    The exclusive durable journal serializes this campaign identity. Name checks
    detect drift; they are not an OS compare-and-swap against hostile writers.
    Any error after replacement is attempted is uncertain, even if readback saw
    new bytes. Separate read-only reconciliation must determine actual state.
    """
    transition_output_guard(phase, owner, candidate, failure_receipts)
    journal.verify()
    old = pkg.read_bound(LEDGER, expected_sha256=digest(expected))
    require(old['raw'] == expected, 'Entire ledger changed before transaction')
    journal.write_new(phase + '_before.json', expected)
    journal.write_new(phase + '_after.json', replacement)
    journal.write_new(phase + '_intent.json', json_bytes({
        'execution': c.NAME, 'job': c.JOB, 'phase': phase,
        'before_sha256': digest(expected), 'after_sha256': digest(replacement),
        'status': 'intent_not_confirmation', 'automatic_retry': False}))
    parent = BoundDirectory(LEDGER.parent)
    token = phase + '_' + uuid.uuid4().hex + '.tmp'
    attempted, primary = False, None
    moved_identity, ledger_bindings = None, []
    def verify_destination():
        if attempted:
            current = os.stat(LEDGER, follow_symlinks=False)
            require(stat.S_ISREG(current.st_mode)
                    and [current.st_dev, current.st_ino] == moved_identity,
                    'Created ledger inode replaced at destination')
        gate._verify_bindings(ledger_bindings)
    try:
        item = parent.write_new(token, replacement)
        moved_identity = item['bindings'][0][1]
        journal.verify(); parent.verify(); gate._verify_bindings(old['bindings'])
        last_old = pkg.read_bound(LEDGER, expected_sha256=digest(expected))
        require(last_old['raw'] == expected,
                'Entire ledger changed during transaction preparation')
        # The final read has callbacks/cleanup too: neither a same-byte foreign
        # temp nor a replaced ledger may be adopted after it returns.
        journal.verify(); parent.verify()
        transition_output_guard(phase, owner, candidate, failure_receipts)
        gate._verify_bindings(old['bindings'] + last_old['bindings'] + item['bindings'])
        # Drop the temp NAME token only: it is about to be moved by this owner.
        parent.records = [x for x in parent.records if x not in item['bindings']]
        attempted = True
        os.replace(token, LEDGER.name, src_dir_fd=parent.fds[-1], dst_dir_fd=parent.fds[-1])
        # Rename may legitimately change ctime, but never the created inode.
        # Bind postrename signatures only AFTER that original identity matches.
        verify_destination()
        os.fsync(parent.fds[-1])
        parent.verify(); journal.verify()
        saved = pkg.read_bound(LEDGER, expected_sha256=digest(replacement))
        ledger_bindings.extend(saved['bindings'])
        verify_destination()
        require(saved['raw'] == replacement, 'Ledger transition readback mismatch')
        transition_output_guard(phase, owner, candidate, failure_receipts)
        gate._verify_bindings(saved['bindings']); parent.verify(); journal.verify()
        bounded_commit(volume, seconds)
        parent.verify(); journal.verify(); gate._verify_bindings(saved['bindings'])
        after = pkg.read_bound(LEDGER, expected_sha256=digest(replacement))
        ledger_bindings.extend(after['bindings'])
        verify_destination()
        require(after['raw'] == replacement,
                'Ledger postcommit readback mismatch')
        transition_output_guard(phase, owner, candidate, failure_receipts)
        gate._verify_bindings(saved['bindings'] + after['bindings'])
        journal.write_new(phase + '_confirmed.json', json_bytes({
            'status': 'committed_and_read_back', 'sha256': digest(replacement)}))
        transition_output_guard(phase, owner, candidate, failure_receipts)
        gate._verify_bindings(saved['bindings'] + after['bindings'])
    except BaseException as exc: primary = exc
    primary = parent.close(primary)
    try:
        verify_destination()
        journal.verify()
        transition_output_guard(phase, owner, candidate, failure_receipts)
        # Cleanup and the last output check are observable callbacks too.
        # Retain the original destination and both actual readback bindings.
        verify_destination()
    except BaseException as exc:
        primary = exc if primary is None else secondary(primary, 'transaction journal cleanup', exc)
    if primary is not None:
        if attempted: primary.ledger_uncertain = True
        raise primary


def refuse_failure_records():
    worker.refuse_post_pipeline_failure_markers(OWN)
    for path in OWN.rglob('*'):
        require(path.name not in ('WRAPPER_FAILED.json', 'AUDIT_PASSED.json', 'PILOT_COMPLETE.json',
                                  'DROPOUT_AUDIT.json')
                and not path.name.startswith(('WRAPPER_FAILED_attempt_', 'WRAPPER_INVALIDATED_')),
                'Wrapper failure/acceptance marker refused: ' + str(path))


def snapshot_candidate(owner, review, expected, acquired):
    """Independent byte binding of the actual worker candidate, never marker-only."""
    owner.verify(); refuse_failure_records()
    record = pkg.read_bound(OWN / COMPLETE_NAME, parse_json=True)
    value = record['json']
    require(value.get('status') == 'ordinary_dropout_v2_production_complete_pending_supervisor'
            and value.get('execution') == c.NAME and value.get('job') == c.JOB
            and value.get('review_sha256') == expected
            and value.get('launch_approval') is False and value.get('supervisor_acceptance') is False
            and value.get('acceptance_marker_written') is False and value.get('ledger_writes') is False
            and value.get('smoke_weights_reused') is False and value.get('test_pixels_loaded') == 0,
            'Pending-supervisor identity/flags mismatch')
    full = review['packaging_source_files']
    require(value.get('source_files_sha256') == p.json_sha(full)
            and value.get('packaging_source_files') == full
            and value.get('training_source_sha256') == c.parent.SOURCE
            and value.get('study_relative') == c.OUTPUT_RELATIVE + '/study'
            and value.get('study_root') == str(OWN / 'study')
            and value.get('results_root') == str(OWN / 'results'), 'Pending source/layout mismatch')
    complete = pkg.read_bound(OWN / 'study' / pipe.COMPLETE_NAME,
                            expected_sha256=value.get('pipeline_complete_sha256'), parse_json=True)
    worker.assert_pipeline_complete(complete['json'], value.get('pipeline'))
    worker._runtime_complete(complete['json'], full, {'names': owner.names})
    require(value.get('ledger_sha256') == digest(acquired)
            and value.get('open_reservation') == worker.sole_open_reservation(json.loads(acquired)),
            'Pending full ledger/reservation binding mismatch')
    require(value.get('prior_evidence') == c.check_prior(ROOT), 'Pending prior evidence mismatch')
    inventory = worker.inventory_snapshot(OWN)
    rows = {k: v for k, v in inventory['rows'].items() if k != COMPLETE_NAME}
    require(COMPLETE_NAME in inventory['rows'] and rows == value.get('artifact_inventory')
            and value.get('artifact_inventory_sha256') == p.json_sha({k: v['sha256'] for k,v in rows.items()}),
            'Actual pending artifact inventory changed')
    require(value.get('network') == {'worker_module_opens_sockets': False,
        'default_production_sink_may_network': True, 'pipeline_network': complete['json']['network']},
        'Private bounded network truth mismatch')
    owner.verify(); refuse_failure_records()
    gate._verify_bindings(record['bindings'] + complete['bindings'] + inventory['bindings'])
    source_inventory = worker.inventory_snapshot(SOURCE)
    return {'record': record, 'complete': complete, 'inventory': inventory,
            'source_inventory': source_inventory}


def rebind_inventory(snapshot):
    for root, key in ((OWN, 'inventory'), (SOURCE, 'source_inventory')):
        value = snapshot[key]
        require(pkg.tree_namespace(root, ignore_pycache=False) == value['namespace'],
                'Final artifact/source namespace changed after callbacks')
        gate._verify_bindings(value['bindings'])
    gate._verify_bindings(snapshot['record']['bindings'] + snapshot['complete']['bindings'])


def rebind_candidate(owner, snapshot, review, expected, ledger_raw, acquired):
    owner.verify(); refuse_failure_records()
    gate._verify_bindings(snapshot['record']['bindings'] + snapshot['complete']['bindings']
                          + snapshot['inventory']['bindings'])
    require(pkg.tree_namespace(OWN, ignore_pycache=False) == snapshot['inventory']['namespace'],
            'Artifact namespace changed after candidate verification')
    require(pkg.read_bound(OWN / COMPLETE_NAME, expected_sha256=snapshot['record']['sha256'],
                          parse_json=True)['json'] == snapshot['record']['json'], 'Candidate bytes changed')
    worker._runtime_complete(snapshot['complete']['json'], review['packaging_source_files'],
                             {'names': owner.names})
    reviewed = pkg.read_bound(OWN / 'review.json', expected_sha256=expected, parse_json=True)
    require(reviewed['json'] == review, 'Bound review changed')
    ledger = pkg.read_bound(LEDGER, expected_sha256=digest(ledger_raw))
    require(ledger['raw'] == ledger_raw,
            'Entire ledger changed during final binding')
    verify_sources(review); verify_sources(review, copied=OWN / 'source')
    verify_mounts(); c.check_prior(ROOT)
    owner.verify(); refuse_failure_records()
    # The last callbacks and their cleanup must not mutate an artifact after
    # its entry check, including in the final post-close verification pass.
    rebind_inventory(snapshot)
    gate._verify_bindings(reviewed['bindings'] + ledger['bindings'])
    owner.verify()


def write_failure(owner, primary, candidate=None):
    """Record-based invalidation. Never move/delete a candidate pathname."""
    require(not getattr(primary, 'ledger_uncertain', False),
            'No volume writes after UNKNOWN outcome; preserve exception observations')
    owner.verify()
    known = None if candidate is None else {
        'sha256': candidate['record']['sha256'],
        'bindings': [(str(a), b, z) for a,b,z in candidate['record']['bindings']],
        'ownership': 'verified_worker_candidate_not_wrapper_written',
        'candidate_authoritative': False, 'candidate_moved_or_deleted': False}
    record = {'execution': c.NAME, 'job': c.JOB, 'error': repr(primary)[:4000],
        'secondary_errors': list(getattr(primary, '__notes__', [])),
        'ledger_state': 'UNKNOWN' if getattr(primary, 'ledger_uncertain', False) else 'requires_readback',
        'candidate_invalidation': known, 'successful_wrapper_return': False,
        'launch_approval': False, 'supervisor_acceptance': False}
    raw = json_bytes(record)
    receipts = [owner.write_new('WRAPPER_FAILED_attempt_' + uuid.uuid4().hex + '.json', raw)]
    for name in ('WRAPPER_FAILED.json', 'FAILED.json'):
        if not (OWN / name).exists() and not (OWN / name).is_symlink():
            receipts.append(owner.write_new(name, raw))
    verify_failure_receipts(owner, receipts)
    return receipts


def verify_failure_receipts(owner, receipts):
    require(type(receipts) is list and receipts
            and Path(receipts[0]['path']).name.startswith('WRAPPER_FAILED_attempt_'),
            'Successfully persisted owned failure receipt required')
    owner.verify()
    bindings = []
    for item in receipts:
        require(Path(item['path']).parent == OWN, 'Failure receipt outside owned namespace')
        gate._verify_bindings(item['bindings'])
        read = pkg.read_bound(item['path'], expected_sha256=item['sha256'], parse_json=True)
        require(len(read['raw']) == item['bytes']
                and read['json'].get('execution') == c.NAME and read['json'].get('job') == c.JOB
                and read['json'].get('successful_wrapper_return') is False,
                'Failure receipt bytes/identity changed')
        bindings.extend(item['bindings'] + read['bindings'])
    owner.verify(); gate._verify_bindings(bindings)


def stop_child(process):
    errors, alive = [], True
    if process is None: return False, errors
    try: alive = process.poll() is None
    except BaseException as exc: errors.append(exc)
    if alive:
        errors.append(RuntimeError('Child required teardown; not a successful stopped-worker result'))
        try: process.terminate(); process.wait(timeout=TERMINATE_GRACE_SECONDS)
        except BaseException as exc: errors.append(exc)
        try: alive = process.poll() is None
        except BaseException as exc: errors.append(exc); alive = True
        if alive:
            try: process.kill(); process.wait(timeout=KILL_WAIT_SECONDS)
            except BaseException as exc: errors.append(exc)
        try: alive = process.poll() is None
        except BaseException as exc: errors.append(exc); alive = True
    return alive, errors


def experiment_body(review_json, expected_review_sha256, *, volume=None,
                    popen=None, monotonic=None, sleep=None):
    """Fixed real path; explicitly injected inert IO/clock doubles only in tests."""
    volume = output_volume if volume is None else volume
    popen = subprocess.Popen if popen is None else popen
    monotonic = time.monotonic if monotonic is None else monotonic
    sleep = time.sleep if sleep is None else sleep
    started = monotonic()
    def remaining():
        value = c.TIMEOUT - DEADLINE_MARGIN_SECONDS - (monotonic() - started)
        if value <= 0: raise TimeoutError('Bounded production deadline; no automatic retry')
        return min(float(COMMIT_TIMEOUT_SECONDS), value)
    root = owner = journal = ledger_parent = process = snapshot = None
    acquired = settled = failure_receipts = None
    primary, uncertain, reservation_owned, success, final_output_started = None, False, False, False, False
    try:
        review = parse_review(review_json, expected_review_sha256)
        verify_mounts(); verify_sources(review); evidence = verify_evidence()
        worker.refuse_path(OWN, 'duplicate execution'); worker.refuse_path(JOURNAL, 'duplicate ledger attempt')
        before = preflight_ledger()
        root = BoundDirectory(ROOT)
        install_evidence(root, evidence); prior = c.check_prior(ROOT)
        gate._verify_bindings(before['bindings']); root.verify(); remaining()
        # Journal and its parent are durable before any ledger/provider activity.
        ledger_parent = BoundDirectory(LEDGER.parent)
        journal = ledger_parent.mkdir(JOURNAL.name)
        attempt = uuid.uuid4().hex
        journal.write_new('CLAIM.json', json_bytes({'owner': attempt, 'job': c.JOB,
            'execution': c.NAME, 'review_sha256': expected_review_sha256}))
        acquired = reserved_bytes(before['json'], attempt, expected_review_sha256)
        replace_ledger(journal, 'reserve', before['raw'], acquired, volume, remaining())
        reservation_owned = True
        owner = root.mkdir(c.NAME)
        owner.write_new(STARTED_NAME, json_bytes({'owner': attempt, 'execution': c.NAME,
            'job': c.JOB, 'review_sha256': expected_review_sha256, 'status': 'wrapper_started',
            'reservation_sha256': digest(acquired), 'supervisor_acceptance': False}))
        owner.write_new('review.json', review_json.encode())
        for rel, sha in review['packaging_source_files'].items():
            record = pkg.read_bound(SOURCE / rel, expected_sha256=sha)
            _write_relative(owner, Path('source') / rel, record['raw'])
            gate._verify_bindings(record['bindings'])
        for path in sorted((SOURCE / 'fibroid').glob('*.py')):
            record = pkg.read_bound(path)
            _write_relative(owner, Path('source/fibroid') / path.name, record['raw'])
            gate._verify_bindings(record['bindings'])
        verify_sources(review); verify_sources(review, copied=OWN / 'source')
        bounded_commit(volume, remaining())
        owner.verify(); root.verify(); journal.verify(); verify_mounts(); refuse_failure_records()
        require(pkg.read_bound(LEDGER, expected_sha256=digest(acquired))['raw'] == acquired,
                'Acquired ledger changed before worker')
        require(pkg.read_bound(OWN / 'review.json', expected_sha256=expected_review_sha256)['raw']
                == review_json.encode(), 'Review changed before worker')
        require(c.check_prior(ROOT) == prior, 'Prior evidence changed before worker')
        verify_sources(review); verify_sources(review, copied=OWN / 'source'); owner.verify()
        process = popen(['python', '-B', '-m', WORKER_MODULE, '--review', str(OWN / 'review.json'),
                        '--expected-review-sha256', expected_review_sha256], env=dict(os.environ,
            PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE='1', ATEN_CPU_CAPABILITY='default',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', WANDB_BASE_URL=wandb_cfg.BASE,
            WANDB_ENTITY=wandb_cfg.ENTITY, WANDB_PROJECT=wandb_cfg.PROJECT))
        last = monotonic()
        while process.poll() is None:
            remaining(); sleep(POLL_SECONDS)
            if monotonic() - last >= COMMIT_EVERY_SECONDS:
                owner.verify(); journal.verify()
                require(pkg.read_bound(LEDGER, expected_sha256=digest(acquired))['raw'] == acquired,
                        'Ledger changed before periodic commit')
                bounded_commit(volume, remaining()); last = monotonic()
        require(process.returncode == 0, 'Production worker exit must be zero')
        snapshot = snapshot_candidate(owner, review, expected_review_sha256, acquired)
        rebind_candidate(owner, snapshot, review, expected_review_sha256, acquired, acquired)
        final_output_started = True
        bounded_commit(volume, remaining())
        rebind_candidate(owner, snapshot, review, expected_review_sha256, acquired, acquired)
        settled = settled_bytes(acquired, 'complete_pending_supervisor', monotonic() - started)
        replace_ledger(journal, 'settlement', acquired, settled, volume, remaining(),
                       owner=owner, candidate=snapshot)
        rebind_candidate(owner, snapshot, review, expected_review_sha256, settled, acquired)
        success = True
    except BaseException as exc:
        primary = exc; uncertain = getattr(exc, 'ledger_uncertain', False)
    # No return before child teardown and all owned descriptor cleanup.
    alive, errors = stop_child(process)
    if errors or alive:
        if primary is None: primary = RuntimeError('Child teardown uncertain; no successful return')
        for exc in errors: secondary(primary, 'child teardown', exc)
    if primary is not None and owner is not None and not uncertain:
        try: failure_receipts = write_failure(owner, primary, snapshot)
        except BaseException as exc: secondary(primary, 'failure record', exc)
    if (primary is not None and reservation_owned and not uncertain and settled is None
            and not final_output_started and not alive and owner is not None
            and failure_receipts is not None):
        try:
            owner.verify(); journal.verify()
            require(pkg.read_bound(LEDGER, expected_sha256=digest(acquired))['raw'] == acquired,
                    'Changed acquired ledger; no failed settlement')
            verify_failure_receipts(owner, failure_receipts)
            bounded_commit(volume, remaining())
            verify_failure_receipts(owner, failure_receipts)
            failed = settled_bytes(acquired, 'failed', monotonic() - started)
            replace_ledger(journal, 'failed_settlement', acquired, failed, volume, remaining(),
                           owner=owner, failure_receipts=failure_receipts)
            settled = failed
            verify_failure_receipts(owner, failure_receipts)
        except BaseException as exc:
            uncertain = uncertain or getattr(exc, 'ledger_uncertain', False)
            secondary(primary, 'failed settlement', exc)
    for bound in (owner, journal, ledger_parent, root):
        if bound is not None: primary = bound.close(primary)
    if primary is None and success:
        try:
            rebind_candidate(owner, snapshot, review, expected_review_sha256, settled, acquired)
            journal.verify(); ledger_parent.verify(); root.verify()
        except BaseException as exc: primary = exc
    if primary is not None:
        primary.ledger_uncertain = uncertain or getattr(primary, 'ledger_uncertain', False)
        # After cleanup use a newly opened handle only if its identities match.
        if owner is not None and not primary.ledger_uncertain:
            recovery = None
            try:
                owner.verify(); recovery = BoundDirectory(OWN)
                require(recovery.names == owner.names, 'Failure recovery owner replaced')
                write_failure(recovery, primary, snapshot)
            except BaseException as exc: secondary(primary, 'final failure record', exc)
            finally:
                if recovery is not None: primary = recovery.close(primary)
        raise primary
    require(success, 'No successful wrapper execution')
    return {'status': 'complete_pending_supervisor', 'execution': c.NAME, 'job': c.JOB,
            'output': str(OWN), 'review_sha256': expected_review_sha256,
            'candidate_sha256': snapshot['record']['sha256'], 'settled_ledger_sha256': digest(settled),
            'launch_approval': False, 'supervisor_acceptance': False}


@app.function(image=image, gpu='A10G', timeout=c.TIMEOUT, startup_timeout=c.STARTUP,
              cpu=(4, 4), memory=(16384, 16384), retries=0, max_containers=1,
              scaledown_window=2, include_source=False,
              secrets=[modal.Secret.from_name('wandb')],
              volumes={'/data': data_volume.with_mount_options(read_only=True), '/runs': output_volume})
def experiment(review_json: str, expected_review_sha256: str):
    return experiment_body(review_json, expected_review_sha256)

# Intentionally no local_entrypoint or spawn. A separately reviewed host must
# enforce live authority/freshness/closures and durably record actual IDs.

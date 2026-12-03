"""New metadata-only worker; no provider submission, training or ledger writes.

Not launch-approved. The future wrapper must reserve/commit first and provide
the exact review, source archive and durable ownership claim. All paths and the
new identity are fixed. Scientific imports occur only after byte validation.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import gzip
import hashlib
import importlib
import importlib.abc
import io
import json
import math
import os
from pathlib import Path
import sys
import tarfile

NAME = 'dropout_runtime_probe_v1'
JOB = '20261202_' + NAME
SOURCE_ROOT = Path('/opt/elva')
RUNS = Path('/__modal/volumes/vo-8YwJhQf3TIVnwSXuB37IAH')
OWN = RUNS / 'elva_campaign_20261127' / NAME
LEDGER = RUNS / 'elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
WORKER_REL = 'campaigns/elva_20261127/dropout_runtime_probe_worker.py'
PACKAGE_REL = 'campaigns/elva_20261127/dropout_runtime_probe_package.py'
FIXED_EXTRA = {
    PACKAGE_REL: '1ed0da426d4e1a74cc33258ffe50ff6b0952b91ce5dcf9f0b88db15b0ed545be',
    'campaigns/elva_20261127/budget_v2.py': '63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2',
    'campaigns/elva_20261127/budget_v3.py': '09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77',
    'campaigns/elva_20261127/budget_v4.py': '6b197eadb5054b836d1d2e8edce26249093b9a861b5807372940f0884541cb77',
}
RESOURCES = dict(gpu='A10G', cpu_max=4, ram_max_mib=16384, retries=0,
                 timeout_seconds=600, startup_seconds=300, max_containers=1)
RESERVE = 1.0  # (600+300)/3600 *2 +0.5 conservative allocation, NOT invoice
MAX_BYTES = 4 * 1024 ** 2
BASELINE_LEDGER_SHA = 'b0e8bb3b1db496f23a3b6500193730c23bffc29a4769fa75419318a8a1f9c428'
BASELINE_ENTRIES_SHA = 'd131efa2384b3dd85333c2aeeee44217aa169ac8d97061b5dca69a1efe5323cf'
BASELINE_RESERVATIONS_SHA = 'c2ff59287fa78671fd6303ed1aa4dbafaab36291b0b5ff56f23d0bda7fe8e6de'
FAILED_RECORD_SHA = '15743023dd357df7187b86cfd52bebbda97098e52c3e8ca54a96e89343c5f75c'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode()


def valid_sha(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def canonical(path):
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts and not path.is_symlink()
            and path.resolve(strict=True) == path, 'Canonical non-aliased path required')
    return path


def read(path, limit=MAX_BYTES):
    path = canonical(path)
    require(path.is_file() and path.stat().st_size <= limit, 'Bounded regular file required')
    raw = path.read_bytes()
    require(len(raw) <= limit, 'Read exceeded byte bound')
    return raw


def verify_review(raw, expected_sha):
    require(valid_sha(expected_sha) and sha(raw) == expected_sha, 'Exact external review SHA required')
    review = json.loads(raw)
    required = dict(schema='dropout_metadata_probe_review_v1', execution=NAME, job=JOB,
                    resources=RESOURCES, reservation_max_usd=RESERVE,
                    baseline_ledger_sha256=BASELINE_LEDGER_SHA,
                    failed_v1_record_sha256=FAILED_RECORD_SHA,
                    scope='new_runtime_metadata_only_no_v1_reconstruction')
    require(canonical_bytes({k: review.get(k) for k in required}) == canonical_bytes(required),
            'Fixed diagnostic identity/resources/scope drift')
    keys = set(required) | {'source_files', 'source_archive_sha256', 'full_test_report_sha256',
                           'tests_passed', 'source_review_sha256'}
    require(set(review) == keys, 'Exact diagnostic review fields required')
    for k in ('source_archive_sha256', 'full_test_report_sha256', 'source_review_sha256'):
        require(valid_sha(review.get(k)), 'Missing external evidence: ' + k)
    require(type(review.get('tests_passed')) is int and review['tests_passed'] > 0,
            'Actual passing full test count required')
    return review


def verify_sources(review):
    root = canonical(SOURCE_ROOT)
    require(Path(__file__).absolute() == root / WORKER_REL, 'Worker module must originate in reviewed stage')
    raw = read(root / PACKAGE_REL)
    require(sha(raw) == FIXED_EXTRA[PACKAGE_REL], 'Frozen package helper changed')
    assignments = [n for n in ast.parse(raw).body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'FILES' for t in n.targets)]
    require(len(assignments) == 1, 'Exact frozen scientific map required')
    base = ast.literal_eval(assignments[0].value)
    require(type(base) is dict and len(base) == 44, 'Exact 44 scientific files required')
    expected = {**base, **FIXED_EXTRA, WORKER_REL: sha(read(root / WORKER_REL))}
    require(review.get('source_files') == expected and len(expected) == 49,
            'Exact reviewed 49-file worker closure required')
    directories = {str(parent) for name in expected for parent in Path(name).parents
                   if str(parent) != '.'}
    found = []
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Source symlink refused')
        relative = path.relative_to(root).as_posix()
        if path.is_file():
            found.append(relative)
        else:
            require(path.is_dir() and relative in directories, 'Unexpected source directory/type')
    require(set(found) == set(expected), 'Extra or missing staged source')
    values = {name: read(root / name) for name in expected}
    require(sum(map(len, values.values())) <= MAX_BYTES, 'Source byte bound exceeded')
    require(all(sha(values[n]) == digest for n, digest in expected.items()), 'Source byte mismatch')
    return values


def verify_archive(raw, review, values):
    require(sha(raw) == review['source_archive_sha256'], 'Source archive SHA mismatch')
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
        plain = compressed.read(2 * MAX_BYTES + 1)
    require(len(plain) <= 2 * MAX_BYTES, 'Expanded archive exceeds bound')
    seen = []
    with tarfile.open(fileobj=io.BytesIO(plain), mode='r:') as tar:
        for member in tar:
            require(len(seen) < 49 and member.name not in seen and member.name in values,
                    'Unexpected or duplicate archive member')
            require(member.isfile() and member.size == len(values[member.name]), 'Archive member type/size')
            require(tar.extractfile(member).read() == values[member.name], 'Archive bytes differ from source')
            seen.append(member.name)
    require(set(seen) == set(values), 'Incomplete worker archive')


class NoProvider(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == 'modal' or fullname.startswith('modal.')
                or fullname == 'wandb' or fullname.startswith('wandb.')
                or fullname.startswith('fibroid.modal_')):
            raise RuntimeError('Provider/publication import prohibited in metadata worker')


@contextmanager
def scientific_only():
    guard = NoProvider()
    require(not any(n == 'modal' or n.startswith('modal.') or n == 'wandb'
                    or n.startswith('wandb.') or n.startswith('fibroid.modal_')
                    for n in sys.modules), 'Provider SDK already loaded; isolated process required')
    sys.meta_path.insert(0, guard)
    try:
        yield
    finally:
        sys.meta_path.remove(guard)


def verify_loaded_origins(values):
    for name, module in tuple(sys.modules.items()):
        if (name.startswith('campaigns.elva_20261127.') or name == 'fibroid'
                or name.startswith('fibroid.')):
            origin = getattr(module, '__file__', None)
            require(origin is not None, 'Missing scientific module origin')
            path = Path(origin).absolute()
            require(path.is_relative_to(SOURCE_ROOT), 'Scientific import escaped reviewed stage')
            relative = path.relative_to(SOURCE_ROOT).as_posix()
            require(relative in values and read(path) == values[relative], 'Unbound scientific import')


def verify_reservation(raw, expected_sha, attempt_id, review_sha, budget):
    require(valid_sha(expected_sha) and sha(raw) == expected_sha, 'Exact acquired ledger SHA required')
    ledger = json.loads(raw)
    budget.validate_authority(ledger)
    require(len(ledger['entries']) == 17 and sha(canonical_bytes(ledger['entries'])) == BASELINE_ENTRIES_SHA,
            'Settled failed-history prefix changed')
    reservations = ledger['reservations']
    require(len(reservations) == 17 and sha(canonical_bytes(reservations[:16])) == BASELINE_RESERVATIONS_SHA,
            'Closed reservation history changed')
    opened = [r for r in reservations if r['open']]
    require(len(opened) == 1 and opened[0] is reservations[-1], 'Sole new reservation required')
    row = opened[0]
    require(set(row) == {'job', 'open', 'reserved_usd', 'timeout_s', 'created_unix',
                         'purpose', 'attempt_id', 'review_sha256'}, 'Reservation fields changed')
    require(row['job'] == JOB and row['attempt_id'] == attempt_id and row['review_sha256'] == review_sha
            and type(row['timeout_s']) is int and row['timeout_s'] == 900
            and type(row['reserved_usd']) in (int, float) and row['reserved_usd'] == RESERVE
            and row['purpose'] == 'metadata_only_no_pixels_no_training', 'Owned bounded reservation required')
    require(type(row['created_unix']) in (int, float) and math.isfinite(row['created_unix'])
            and row['created_unix'] > 0, 'Reservation time invalid')
    spent, reserved = budget.totals(ledger)
    require(abs(ledger['estimated_spent_usd'] - spent) < 1e-9
            and abs(ledger['reserved_usd'] - reserved) < 1e-9
            and abs(ledger['remaining_operating_usd'] - (budget.CAP-spent-reserved)) < 1e-9,
            'Ledger summaries differ from actual history')
    return ledger


def write_new(path, value):
    canonical(path.parent)
    require(not path.exists() and not path.is_symlink(), 'Existing worker receipt refused')
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    require(len(raw) <= 65536, 'Worker receipt too large')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    require(read(path, 65536) == raw, 'Worker receipt readback mismatch')


def run_probe(expected_review_sha, acquired_ledger_sha, attempt_id):
    """Fixed local worker entry; NOT a host submission API or ledger writer."""
    require(type(attempt_id) is str and len(attempt_id) == 32
            and all(c in '0123456789abcdef' for c in attempt_id), 'Exact wrapper attempt required')
    sys.dont_write_bytecode = True
    canonical(OWN)
    require({p.name for p in OWN.iterdir()} == {'review.json', 'CLAIM.json', 'source.tar.gz'},
            'Fresh wrapper-owned root required; never resume worker')
    review_raw = read(OWN / 'review.json', 65536)
    review = verify_review(review_raw, expected_review_sha)
    values = verify_sources(review)
    verify_archive(read(OWN / 'source.tar.gz'), review, values)
    claim = json.loads(read(OWN / 'CLAIM.json', 65536))
    require(claim == dict(schema='metadata_probe_owned_claim_v1', execution=NAME, job=JOB,
                         attempt_id=attempt_id, review_sha256=expected_review_sha,
                         acquired_ledger_sha256=acquired_ledger_sha), 'Owned claim mismatch')
    ledger_raw = read(LEDGER)
    with scientific_only():
        budget = importlib.import_module('campaigns.elva_20261127.budget_v4')
        verify_loaded_origins(values)
        verify_reservation(ledger_raw, acquired_ledger_sha, attempt_id, expected_review_sha, budget)
        helper = importlib.import_module('campaigns.elva_20261127.dropout_runtime_evidence')
        verify_loaded_origins(values)
        # Exact reviewed volume aliases/stat only; original helper rechecks them.
        helper.data.verified_roots()
        write_new(OWN / 'WORKER_STARTED.json', dict(execution=NAME, job=JOB, attempt_id=attempt_id,
            review_sha256=expected_review_sha, acquired_ledger_sha256=acquired_ledger_sha,
            status='metadata_worker_started', training=False, pixels_read=0, launch_approval=False))
        try:
            receipt = helper.record_runtime_observation(OWN / 'observation')
            require(read(LEDGER) == ledger_raw, 'Acquired ledger changed during metadata worker')
            require(read(OWN / 'review.json', 65536) == review_raw, 'Review changed during worker')
            require(verify_sources(review) == values, 'Source changed during worker')
            verify_loaded_origins(values)
            result = dict(execution=NAME, job=JOB, status='new_runtime_metadata_pending_supervisor',
                observation_sha256=receipt['sha256'], original_guard_passed=True,
                failed_v1_values_reconstructed=False, supervisor_acceptance=False,
                training=False, pixels_read=0, optimizer_updates=0, launch_approval=False)
            write_new(OWN / 'PROBE_RESULT_PENDING_REVIEW.json', result)
            return result
        except BaseException as original:
            try:
                write_new(OWN / 'WORKER_FAILED.json', dict(execution=NAME, job=JOB,
                    type=type(original).__name__, error=str(original)[:2000],
                    status='metadata_worker_failed_no_training', launch_approval=False,
                    failed_v1_values_reconstructed=False, supervisor_acceptance=False))
            except BaseException as secondary:
                original.add_note('Secondary worker failure-record error: ' + type(secondary).__name__
                                  + ': ' + str(secondary)[:2000])
                raise original from secondary
            raise


def main():
    parser = argparse.ArgumentParser(description='Metadata worker only; does not submit any job')
    parser.add_argument('--review-sha256', required=True)
    parser.add_argument('--acquired-ledger-sha256', required=True)
    parser.add_argument('--attempt-id', required=True)
    args = parser.parse_args()
    run_probe(args.review_sha256, args.acquired_ledger_sha256, args.attempt_id)


if __name__ == '__main__':
    main()

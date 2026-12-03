"""One-shot $200 amendment IO lifecycle; not a paid job or training launcher.

No CLI/default provider import. The explicit volume/observer adapters must be
separately reviewed before real use. Unit tests inject inert adapters only.
Preserves the old ledger and raw recovery bytes, never retries ambiguous writes.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import shutil
import time

from campaigns.elva_20261127 import budget_v4 as b

REPO = Path('/Users/elvayu/cs230-fibroid-elva')
OUT = REPO / 'campaigns/elva_20261127/run_outputs'
LEDGER = '/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
PREFIX = '/elva_campaign_20261127/' + b.AUTH_ID
DIRECTORY = b.AUTH_ID + '_amendment'
LIMIT = 1024 * 1024
FLOOR = 5 * 1024**3


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode()


def root_path(value):
    path = Path(value)
    b.require(path.is_absolute() and path == path.resolve(), 'Canonical absolute output root required')
    b.require(not any(p.is_symlink() for p in [path, *path.parents]), 'Symlink output root refused')
    b.require(path.is_dir(), 'Existing output directory required')
    b.require(shutil.disk_usage(path).free - 8*LIMIT >= FLOOR, 'Retain at least5GiB')
    return path


def save(directory_fd, name, raw):
    b.require(name in ('attempt.json', 'before.json', 'candidate.json', 'receipt.json', 'failure.json'),
              'Fixed receipt filename required')
    b.require(type(raw) is bytes and 0 < len(raw) <= LIMIT, 'Bounded nonempty receipt bytes required')
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600, dir_fd=directory_fd)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(fd)
    finally:
        os.close(fd)
    os.fsync(directory_fd)


def read(volume, path):
    b.require(path in (LEDGER, PREFIX+'_ledger_before.json', PREFIX+'_ledger_after.json'),
              'Fixed own-ledger/evidence target required')
    pieces, size = [], 0
    for block in volume.read_file(path):
        b.require(type(block) is bytes, 'Actual remote bytes required')
        size += len(block)
        b.require(size <= LIMIT, 'Remote ledger/evidence exceeds1MiB')
        pieces.append(block)
    raw = b''.join(pieces)
    b.require(raw, 'Empty remote evidence refused')
    return raw


def idle(value, now):
    b.require(type(value) is dict and value.get('profile') == 'elvayu20'
              and value.get('environment') == 'main'
              and value.get('workspace') == 'elvayu20'
              and value.get('identity_method') == 'WorkspaceNameLookup+AppList:same_client',
              'Authenticated own workspace/profile/main required')
    b.require(value.get('command_succeeded') is True, 'Failed observation refused')
    stamp = value.get('observed_unix')
    b.require(type(stamp) in (int, float) and math.isfinite(stamp)
              and 0 <= now-stamp <= 30, 'Fresh bounded observation required')
    raw = value.get('raw_apps_utf8')
    b.require(type(raw) is str and raw.strip() and len(raw.encode()) <= LIMIT,
              'Actual bounded raw apps required')
    b.require(b.digest(raw.encode()) == value.get('raw_apps_sha256'), 'App raw hash mismatch')
    apps = json.loads(raw)
    b.require(type(apps) is list and apps == value.get('apps'), 'Actual apps array required')
    seen = set()
    for app in apps:
        b.require(type(app) is dict, 'Actual app row required')
        identity = app.get('app_id')
        b.require(type(identity) is str and identity.startswith('ap-')
                  and 8 < len(identity) <= 100 and identity not in seen
                  and all(c.isascii() and (c.isalnum() or c == '-') for c in identity),
                  'Unique bounded app identity required')
        seen.add(identity)
        b.require(type(app.get('state')) is str and app['state'].lower() == 'stopped'
                  and type(app.get('tasks')) in (str, int) and str(app['tasks']) == '0',
                  'Active/unknown app refused')
    return value


def apply_once(*, volume, observe, auth_bytes, output_root=OUT):
    """Execute exact history-preserving IO once; adapters own bounded transport.

    All provider activity is explicit through injected objects. A failed or
    interrupted attempt is retained and must be reconciled, never re-entered.
    Host never reserves/settles any job; this only changes authorized caps.
    """
    root = root_path(output_root)
    b.require(type(auth_bytes) is bytes and b.digest(auth_bytes) == b.TRUSTED_AUTHORIZATION_SHA256,
              'Exact saved authorization required')
    first = idle(observe(), time.time())
    before = read(volume, LEDGER)
    amended = b.amendment(before, auth_bytes)
    candidate = encoded(amended)
    b.require(len(candidate) <= LIMIT, 'Candidate exceeds bound')
    # Directory claim is atomic and never removed, even if first receipt fails.
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    directory_fd = None
    write_attempted = False
    ledger_verified = False
    try:
        os.mkdir(DIRECTORY, mode=0o700, dir_fd=root_fd)
        os.fsync(root_fd)
        directory_fd = os.open(DIRECTORY, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                               dir_fd=root_fd)
        save(directory_fd, 'attempt.json', encoded(dict(
            status='one_shot_amendment_attempt_no_retry', authority=b.AUTH_ID,
            before_sha256=b.digest(before), candidate_sha256=b.digest(candidate),
            authorization_sha256=b.digest(auth_bytes), first_idle=first,
            created_unix=time.time(), paid_function_calls=0)))
        save(directory_fd, 'before.json', before)
        save(directory_fd, 'candidate.json', candidate)
        b.require(read(volume, LEDGER) == before, 'Ledger drift before recovery backups')
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(before), PREFIX+'_ledger_before.json')
            batch.put_file(io.BytesIO(candidate), PREFIX+'_ledger_after.json')
        b.require(read(volume, PREFIX+'_ledger_before.json') == before,
                  'Remote before backup readback mismatch')
        b.require(read(volume, PREFIX+'_ledger_after.json') == candidate,
                  'Remote candidate backup readback mismatch')
        second = idle(observe(), time.time())
        b.require(read(volume, LEDGER) == before, 'Ledger drift immediately before overwrite')
        idle(second, time.time())  # The remote read must not consume the freshness window.
        write_attempted = True
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(candidate), LEDGER)
        actual = read(volume, LEDGER)
        b.require(actual == candidate, 'Amendment readback mismatch; reconcile without retry')
        b.validate_authority(json.loads(actual))
        ledger_verified = True
        receipt = dict(status='same_ledger_amendment_readback_verified', authority=b.AUTH_ID,
            before_sha256=b.digest(before), after_sha256=b.digest(actual),
            authorization_sha256=b.digest(auth_bytes), second_idle=second,
            total=200, operating_cap=190, buffer=10, settled=amended['estimated_spent_usd'],
            reserved=0, remaining_operating=amended['remaining_operating_usd'],
            entries=17, reservations=16, authorization_amendments=3,
            verified_unix=time.time(), paid_function_calls=0, production_launched=False,
            conservative_allocations_not_invoice=True)
        save(directory_fd, 'receipt.json', encoded(receipt))
        return receipt
    except BaseException as original:
        if directory_fd is not None:
            try:
                save(directory_fd, 'failure.json', encoded(dict(
                    status='amendment_failure_reconcile_no_retry', authority=b.AUTH_ID,
                    ledger_write_attempted=write_attempted,
                    ledger_readback_verified=ledger_verified,
                    ledger_outcome_unknown=write_attempted and not ledger_verified,
                    before_sha256=b.digest(before), candidate_sha256=b.digest(candidate),
                    type=type(original).__name__, error=str(original)[:1500],
                    paid_function_calls=0, production_launched=False)))
            except BaseException as secondary:
                original.add_note('Secondary failure receipt error: '+type(secondary).__name__)
        raise
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
        os.close(root_fd)

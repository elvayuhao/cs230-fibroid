"""One-time, explicitly authorized $150 same-ledger amendment; no paid function.

The pure budget_v3 adapter is independently accepted. This bounded IO layer
preserves raw before/after evidence and an exclusive no-retry local attempt.
Only --apply invokes the real read-only CLI/Volume API and single ledger write.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from campaigns.elva_20261127 import budget_v3

REPO = Path('/Users/elvayu/cs230-fibroid-elva')
OUT = REPO / 'campaigns/elva_20261127/run_outputs'
LEDGER = '/elva_campaign_20261116/BUDGET_LEDGER_runtime.json'
PREFIX = '/elva_campaign_20261127/' + budget_v3.AUTH_ID
AUTH = OUT / 'budget_authorization_150_20261202.json'
LIMIT = 1024 * 1024
FLOOR = 5 * 1024 ** 3


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def nonsymlink(path):
    path = Path(path)
    require(path.is_absolute(), 'absolute local path required')
    require(not any(p.is_symlink() for p in [path, *path.parents]),
            'local symlink refused')
    return path


def exclusive(path, raw):
    path = nonsymlink(path)
    require(type(raw) is bytes and len(raw) <= LIMIT, 'bounded bytes required')
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()


def read(volume, path):
    pieces, count = [], 0
    for block in volume.read_file(path):
        require(type(block) is bytes, 'volume read returned nonbytes')
        count += len(block)
        require(count <= LIMIT, 'ledger/evidence exceeds1MiB')
        pieces.append(block)
    raw = b''.join(pieces)
    require(raw, 'empty remote ledger/evidence')
    return raw


def require_idle(observation):
    require(type(observation) is dict and observation.get('profile') == 'elvayu20',
            'own profile required')
    require(observation.get('environment') == 'main', 'main environment required')
    require(type(observation.get('apps')) is list, 'actual apps list required')
    require(observation.get('command_succeeded') is True, 'apps command failed')
    now = time.time()
    observed = observation.get('observed_unix')
    require(type(observed) in (int, float) and 0 <= now - observed <= 30,
            'fresh successful app observation required')
    for app in observation['apps']:
        require(type(app) is dict, 'malformed app row')
        # CLI may return stopped historical rows; unknown schemas fail closed.
        state = app.get('State', app.get('state'))
        tasks = app.get('Tasks', app.get('tasks'))
        require(type(state) is str and state.lower() == 'stopped'
                and type(tasks) in (str, int) and str(tasks) == '0',
                'active/unknown app or task state refused')
    return observation


def apply_once(*, volume, observe, auth_bytes, output_root=OUT):
    root = nonsymlink(output_root)
    require(root.is_dir(), 'existing output root required')
    require(shutil.disk_usage(root).free - 8 * LIMIT >= FLOOR, 'retain5GiB')
    require(digest(auth_bytes) == budget_v3.TRUSTED_AUTHORIZATION_SHA256,
            'authorization bytes changed')
    first = require_idle(observe())
    before = read(volume, LEDGER)
    amended = budget_v3.amendment(before, auth_bytes)
    payload = encoded(amended)
    old = json.loads(before)
    require(amended['entries'] == old['entries']
            and amended['reservations'] == old['reservations']
            and amended['authorization_amendments'][:-1]
            == old['authorization_amendments'], 'history changed')
    require(budget_v3.totals(amended) == (85.66666666666666, 0),
            'unexpected historical totals')
    paths = {name: root / (budget_v3.AUTH_ID + suffix) for name, suffix in {
        'attempt': '_amendment_attempt.json', 'before': '_ledger_before.json',
        'after': '_ledger_after.json', 'receipt': '_amendment_receipt.json',
        'failure': '_amendment_failure.json'}.items()}
    for path in paths.values():
        nonsymlink(path)
        require(not path.exists(), 'existing amendment identity; reconcile, never retry')
    attempt = {'status': 'amendment_attempt_no_retry', 'authority': budget_v3.AUTH_ID,
               'prior_sha256': digest(before), 'candidate_sha256': digest(payload),
               'authorization_sha256': digest(auth_bytes), 'first_idle': first,
               'created_unix': time.time(), 'paid_function_calls': 0}
    exclusive(paths['attempt'], encoded(attempt))
    write_attempted = False
    try:
        exclusive(paths['before'], before)
        exclusive(paths['after'], payload)
        require(read(volume, LEDGER) == before, 'ledger changed before backup')
        # Own-volume immutable recovery evidence, never the shared input volume.
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(before), PREFIX + '_ledger_before.json')
            batch.put_file(io.BytesIO(payload), PREFIX + '_ledger_after.json')
        require(read(volume, PREFIX + '_ledger_before.json') == before,
                'remote before backup readback mismatch')
        require(read(volume, PREFIX + '_ledger_after.json') == payload,
                'remote after backup readback mismatch')
        second = require_idle(observe())
        require(read(volume, LEDGER) == before, 'ledger changed before amendment')
        write_attempted = True
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(payload), LEDGER)
        actual = read(volume, LEDGER)
        require(actual == payload, 'amendment readback mismatch; reconcile without retry')
        budget_v3.validate_authority(json.loads(actual))
        receipt = {
            'status': 'amended_readback_verified', 'authority': budget_v3.AUTH_ID,
            'prior_sha256': digest(before), 'new_sha256': digest(actual),
            'authorization_sha256': digest(auth_bytes), 'second_idle': second,
            'total': 150, 'operating_cap': 140, 'buffer': 10,
            'settled': amended['estimated_spent_usd'], 'reserved': 0,
            'remaining_operating': amended['remaining_operating_usd'],
            'entries': len(amended['entries']),
            'reservations': len(amended['reservations']),
            'authorization_amendments': len(amended['authorization_amendments']),
            'verified_unix': time.time(), 'paid_function_calls': 0,
            'production_launched': False, 'conservative_allocations_not_invoice': True}
        exclusive(paths['receipt'], encoded(receipt))
        return receipt
    except BaseException as exc:
        # Write failure after dispatch is ambiguous, not proof the ledger is old.
        note = {'status': 'amendment_failed_reconcile_no_retry',
                'ledger_write_attempted': write_attempted,
                'ledger_outcome_unknown': write_attempted,
                'prior_sha256': digest(before), 'candidate_sha256': digest(payload),
                'error_type': type(exc).__name__, 'error': str(exc)[:500],
                'paid_function_calls': 0}
        try:
            exclusive(paths['failure'], encoded(note))
        except BaseException as secondary:
            exc.add_note('Failure receipt persistence failed: ' + type(secondary).__name__)
        raise


def observe_live():
    cli = str(REPO / '.conda-env/bin/modal')
    profile = subprocess.run([cli, 'profile', 'current'], check=True,
                             capture_output=True, text=True, timeout=30).stdout.strip()
    require(profile == 'elvayu20', 'wrong Modal profile')
    result = subprocess.run([cli, 'app', 'list', '--env', 'main', '--json'],
                            check=True, capture_output=True, timeout=30)
    require(len(result.stdout) <= LIMIT and len(result.stderr) <= LIMIT,
            'app observation exceeds bound')
    apps = json.loads(result.stdout)
    return {'profile': profile, 'environment': 'main', 'apps': apps,
            'command_succeeded': True, 'raw_apps_sha256': digest(result.stdout),
            'raw_apps_utf8': result.stdout.decode(), 'observed_unix': time.time()}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    require(args.apply, 'Explicit --apply required; nothing changed')
    require(Path(__file__).resolve() == REPO / 'campaigns/elva_20261127/amend_budget_20261202.py',
            'wrong checkout/source location')
    branch = subprocess.run(['git', 'branch', '--show-current'], cwd=REPO,
                            check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    require(branch == 'elva/cs230-uterine-fibroid', 'wrong branch')
    auth = nonsymlink(AUTH).read_bytes()
    require(digest(auth) == budget_v3.TRUSTED_AUTHORIZATION_SHA256, 'wrong authorization')
    require_idle(observe_live())
    import modal
    volume = modal.Volume.from_name('umd-fibroid-elva-runs', environment_name='main')
    print(json.dumps(apply_once(volume=volume, observe=observe_live, auth_bytes=auth)))


if __name__ == '__main__':
    main()

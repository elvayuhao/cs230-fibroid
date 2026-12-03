"""Pinned, read-only presentation of the stopped ordinary_dropout_v1 failure.

No provider, training, publication, or budget mutation. Historical evidence is
not a live balance or permission to retry. All raw receipts remain separate.
"""
import hashlib
import json
import math
from pathlib import Path

LAUNCH_NAME = 'ordinary_dropout_v1_launch.json'
READBACK_NAME = 'ordinary_dropout_v1_cloud_failure_readback_20261202.json'
LAUNCH_SHA = '7bd9f2a421694bd392ad73c806b6d0667e9d30af537d62e8202ddcc936d9678c'
READBACK_SHA = 'b744680b052a037eb2270f606634ebba24b171f5ff564bff406a52173a478326'
LEDGER_SHA = '050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485'
FAILURE_SHA = '15743023dd357df7187b86cfd52bebbda97098e52c3e8ca54a96e89343c5f75c'
APP_ID = 'ap-hPmvhbEuZNWEYxjhPXZQ4L'
CALL_ID = 'fc-01M8W9EY57AEK58G3WKNEVCFNN'
JOB = '20261201_ordinary_dropout_v1'
MAX_BYTES = 1024 * 1024


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_file(path, digest):
    path = Path(path)
    _require(not any(p.is_symlink() for p in (path, *path.parents)), 'Aliased evidence')
    _require(path.is_file() and path.stat().st_size <= MAX_BYTES, 'Missing/large evidence')
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == digest, 'Evidence hash mismatch')
    return json.loads(raw)


def _raw_packet(packet, digest):
    raw = packet['raw']
    _require(isinstance(raw, str) and len(raw.encode()) <= MAX_BYTES, 'Invalid raw packet')
    _require(packet['sha256'] == digest == hashlib.sha256(raw.encode()).hexdigest(),
             'Raw packet hash mismatch')
    value = json.loads(raw)
    if 'json' in packet:
        _require(value == packet['json'], 'Decoded packet mismatch')
    return value


def build_dropout_failure(out):
    """Never turn missing/altered failure evidence into a completed experiment."""
    out = Path(out)
    result = dict(verified_failure=False, training_complete=False, efficacy_claim=False,
                  audit_passed=False, retry_authorized=False, ledger=None,
                  recorded_attempt=any((out / n).exists() or (out / n).is_symlink()
                                       for n in (LAUNCH_NAME, READBACK_NAME)),
                  status='Production attempt evidence unavailable or unverified',
                  note='No efficacy or completion claim. Inspect preserved launch/failure receipts before any new identity.')
    try:
        launch = _json_file(out / LAUNCH_NAME, LAUNCH_SHA)
        readback = _json_file(out / READBACK_NAME, READBACK_SHA)
        _require(launch['execution'] == 'ordinary_dropout_v1' and launch['job'] == JOB
                 and launch['app_id'] == APP_ID and launch['function_call_id'] == CALL_ID,
                 'Wrong failed identity')
        _require(launch['status'] == 'production_preflight_failed_before_training'
                 and launch['app_state'] == 'stopped' and launch['tasks'] == 0
                 and launch['training_started'] is False and launch['completion'] is False
                 and launch['audit_passed'] is False and launch['no_retry'] is True,
                 'Failure/stop disposition mismatch')
        failure = _raw_packet(readback['failure']['FAILED.json'], FAILURE_SHA)
        _require(failure['job'] == JOB and failure['execution'] == 'ordinary_dropout_v1'
                 and failure['error'] == 'ValueError: Archived compute mismatch'
                 and failure['stage'] == 'production_worker'
                 and failure['acceptance_marker'] is False, 'Wrong worker failure')
        _require(readback['failure']['FAILED.json'] == launch['actual_worker_failure'],
                 'Launch/failure disagreement')
        ledger = _raw_packet(readback['ledger'], LEDGER_SHA)
        _require(launch['settled_ledger_sha256'] == LEDGER_SHA, 'Settlement binding')
        entries = [e for e in ledger['entries'] if e['job'] == JOB]
        reservations = [r for r in ledger['reservations'] if r['job'] == JOB]
        _require(len(entries) == len(reservations) == 1
                 and entries[0]['status'] == reservations[0]['status'] == 'failed'
                 and reservations[0]['open'] is False
                 and not any(r['open'] for r in ledger['reservations']), 'Settlement state')
        _require(ledger['authorized_total_usd'] == 150
                 and ledger['operating_cap_usd'] == 140 and ledger['buffer_usd'] == 10
                 and ledger['reserved_usd'] == 0
                 and math.isclose(ledger['estimated_spent_usd'], 130.63333333333333)
                 and math.isclose(ledger['remaining_operating_usd'], 9.366666666666674),
                 'Wrong settled snapshot')
        return {**result, 'recorded_attempt': True, 'verified_failure': True,
                'status': 'FAILED before training · stopped and settled · no retry',
                'note': ('Archived compute mismatch before data decode/optimizer; the differing field was not saved. '
                         'No epochs, model results or efficacy comparison. New repair identity and review required. '
                         'Settled allocation $44.97 for this failed attempt is a conservative ceiling, NOT a provider invoice. '
                         'Authorized cumulative cap $150; next full pair needs $44.97 reserve, above the $9.37 operating balance. '
                         'Proposed $200 cap is not yet authorization.'),
                'app_id': APP_ID, 'function_call_id': CALL_ID,
                'prelaunch_local_tests': launch['tests'],
                'test_report_sha256': launch['full_test_report_sha256'],
                'url': 'https://modal.com/apps/elvayu20/main/' + APP_ID,
                'stopped_at': launch['stopped_at'],
                'launch_sha256': LAUNCH_SHA, 'readback_sha256': READBACK_SHA,
                'failure_sha256': FAILURE_SHA, 'ledger_sha256': LEDGER_SHA,
                'snapshot': '2026-12-02 failure readback; historical snapshot, not live account balance',
                'ledger': ledger}
    except (OSError, ValueError, KeyError, TypeError):
        return result


def prefer_settled_snapshot(current, failure):
    """Do not overwrite a later cap/spend/open-reservation snapshot."""
    settled = failure.get('ledger') if failure.get('verified_failure') else None
    if not settled:
        return current
    try:
        spent, cap, reserved = (current.get(k, 0) for k in
                               ('estimated_spent_usd', 'authorized_total_usd', 'reserved_usd'))
        if (all(type(v) in (int, float) and math.isfinite(v) for v in (spent, cap, reserved))
                and 0 <= spent <= settled['estimated_spent_usd']
                and 0 <= cap <= settled['authorized_total_usd'] and reserved == 0):
            return settled
    except (TypeError, ValueError):
        pass
    return current

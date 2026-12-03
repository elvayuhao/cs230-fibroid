"""History-preserving $150 budget adapter (local pure functions only).

Does NOT edit budget_v2, mutate the remote ledger, spend the buffer, or launch.
Trusted prior ledger SHA and authorization JSON SHA are fixed byte bindings.
Runtime import into production wrappers is a later reviewed integration.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

from campaigns.elva_20261127 import budget_v2 as v2

# Fixed new authority (user-approved 2026-12-02).
AUTH_ID = '20261202_user_total_150'
AUTH_QUOTE = '批准累计$150，按审查流程继续'
AUTH_SCHEMA = 'elva_campaign_explicit_budget_authorization_v1'
TOTAL = 150.0
CAP = 140.0
BUFFER = 10.0
ADDITIONAL_USD = 50.0
PRIOR_TOTAL = 100.0  # must match unchanged v2 authority on trusted prior

TRUSTED_PRIOR_LEDGER_SHA256 = (
    '3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3')
TRUSTED_AUTHORIZATION_SHA256 = (
    '09ace13759e48af8d7b856dc3bc264fd320ea9cf095394630aca9d95a7723f2a')

# Immutable historical prefixes from the trusted baseline ledger bytes.
BASELINE_ENTRY_COUNT = 16
BASELINE_RESERVATION_COUNT = 15
BASELINE_AMENDMENT_COUNT = 1
TRUSTED_ENTRIES_PREFIX_SHA256 = (
    '4a81142fffc17d24256de48e2401a47b8d4b42ad556b13fe451a8e58c79b3f98')
TRUSTED_RESERVATIONS_PREFIX_SHA256 = (
    '7c2bc8ddcf97cbc37346a4ee59ebf91add5fd872f94a262583757c7611460a7a')
TRUSTED_FIRST_EVENT_SHA256 = (
    'c95c0932187c069c2ed1e2dc988c5a3bb5c7550e8fc7ee1241b5a96a859653b6')
BASELINE_SETTLED_USD = 85.66666666666666


def _canonical_bytes(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def _sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def require_money(value, label):
    """Finite nonnegative numeric; reject bool/NaN/inf/str/non-numeric."""
    require(type(value) is not bool, f'{label} must not be bool')
    require(type(value) in (int, float), f'{label} must be int or float numeric')
    amount = float(value)
    require(math.isfinite(amount) and amount >= 0, f'Invalid budget amount: {label}')
    return amount


def require_summary_money(value, label):
    """Ledger summary fields: same money rules; never coerce strings/bools."""
    return require_money(value, label)


def totals(ledger):
    """Sum settled entry costs and open reservation amounts (v2-compatible)."""
    require(isinstance(ledger, dict), 'Existing ledger required; never initialize')
    entries = ledger.get('entries')
    reservations = ledger.get('reservations')
    require(isinstance(entries, list) and isinstance(reservations, list),
            'Existing ledger required; never initialize')
    costs = [require_money(e.get('estimated_usd'), 'entry.estimated_usd')
             for e in entries]
    reserves = []
    for reservation in reservations:
        require(type(reservation.get('open')) is bool,
                'reservation.open must be bool')
        amount = require_money(reservation.get('reserved_usd'),
                               'reservation.reserved_usd')
        if reservation.get('open'):
            reserves.append(amount)
        else:
            # Closed reservations must still carry valid nonnegative amounts.
            require_money(amount, 'closed.reservation.reserved_usd')
    return sum(costs), sum(reserves)


def _job_identities(items, label):
    jobs = []
    for item in items:
        require(isinstance(item, dict), f'{label} items must be objects')
        job = item.get('job')
        require(type(job) is str and job, f'{label} job identity required')
        jobs.append(job)
    require(len(jobs) == len(set(jobs)),
            f'duplicate job identities within {label}')
    return jobs


def _require_trusted_history_prefix(ledger):
    entries = ledger.get('entries')
    reservations = ledger.get('reservations')
    events = ledger.get('authorization_amendments')
    require(isinstance(entries, list) and len(entries) >= BASELINE_ENTRY_COUNT,
            'ledger entries shorter than trusted baseline prefix')
    require(isinstance(reservations, list)
            and len(reservations) >= BASELINE_RESERVATION_COUNT,
            'ledger reservations shorter than trusted baseline prefix')
    require(isinstance(events, list) and len(events) >= 1,
            'authorization history missing trusted first event')
    require(_sha256_hex(_canonical_bytes(entries[:BASELINE_ENTRY_COUNT]))
            == TRUSTED_ENTRIES_PREFIX_SHA256,
            'trusted historical entries prefix mutated')
    require(_sha256_hex(_canonical_bytes(reservations[:BASELINE_RESERVATION_COUNT]))
            == TRUSTED_RESERVATIONS_PREFIX_SHA256,
            'trusted historical reservations prefix mutated')
    require(_sha256_hex(_canonical_bytes(events[0]))
            == TRUSTED_FIRST_EVENT_SHA256,
            'trusted first authorization event mutated')
    first = events[0]
    require(first.get('id') == v2.AUTH_ID
            and first.get('user_quote') == v2.AUTH_QUOTE
            and first.get('additional_usd') == 50
            and first.get('prior_authorized_total_usd') == 50
            and first.get('new_authorized_total_usd') == v2.TOTAL,
            'trusted first authorization event fields mismatch')


def _require_v2_prior_authority(ledger):
    """Trusted prior must still be unchanged v2 100/90/10 with one event."""
    require(ledger.get('authorized_total_usd') == v2.TOTAL
            and ledger.get('operating_cap_usd') == v2.CAP
            and ledger.get('buffer_usd') == v2.BUFFER,
            'prior ledger must retain unchanged v2 authority')
    events = ledger.get('authorization_amendments')
    require(isinstance(events, list) and len(events) == BASELINE_AMENDMENT_COUNT,
            'prior ledger must have exactly the original v2 amendment')
    require(len(ledger.get('entries') or []) == BASELINE_ENTRY_COUNT
            and len(ledger.get('reservations') or []) == BASELINE_RESERVATION_COUNT,
            'prior ledger entry/reservation counts must match trusted baseline')
    open_flags = [r.get('open') for r in ledger['reservations']]
    require(all(flag is False for flag in open_flags),
            'Budget amendment requires idle ledger (no open reservation)')
    spent, reserved = totals(ledger)
    require(reserved == 0, 'Budget amendment requires zero reserved')
    require(abs(spent - BASELINE_SETTLED_USD) <= 1e-9,
            'prior settled total mismatch vs trusted baseline')
    require(abs(float(ledger.get('estimated_spent_usd', -1)) - spent) <= 1e-9,
            'prior estimated_spent_usd summary mismatch')
    require(abs(float(ledger.get('reserved_usd', -1)) - 0) <= 1e-9,
            'prior reserved_usd summary mismatch')
    require(abs(float(ledger.get('remaining_operating_usd', -1))
                - (v2.CAP - spent)) <= 1e-9,
            'prior remaining_operating_usd summary mismatch')


def _parse_authorization(authorization_bytes):
    try:
        auth = json.loads(authorization_bytes.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'authorization JSON unreadable: {exc}') from exc
    require(isinstance(auth, dict), 'authorization must be an object')
    require(auth.get('schema') == AUTH_SCHEMA, 'authorization schema mismatch')
    require(auth.get('authorization_id') == AUTH_ID, 'authorization_id mismatch')
    require(auth.get('user_quote') == AUTH_QUOTE, 'authorization user_quote mismatch')
    require(auth.get('prior_authorized_total_usd') == 100
            or auth.get('prior_authorized_total_usd') == 100.0,
            'authorization prior_authorized_total_usd mismatch')
    require(auth.get('additional_usd') == 50
            or auth.get('additional_usd') == 50.0,
            'authorization additional_usd mismatch')
    require(auth.get('authorized_total_usd') == 150
            or auth.get('authorized_total_usd') == 150.0,
            'authorization authorized_total_usd mismatch')
    require(auth.get('operating_cap_usd') == 140
            or auth.get('operating_cap_usd') == 140.0,
            'authorization operating_cap_usd mismatch')
    require(auth.get('buffer_usd') == 10
            or auth.get('buffer_usd') == 10.0,
            'authorization buffer_usd mismatch')
    require(auth.get('client_date') == '2026-12-02',
            'authorization client_date mismatch')
    require(isinstance(auth.get('constraints'), list)
            and len(auth.get('constraints')) >= 1,
            'authorization constraints missing')
    return auth


def amendment(prior_bytes, authorization_bytes):
    """Pure history-preserving amendment. No IO. Returns a fresh ledger dict."""
    require(type(prior_bytes) is bytes and type(authorization_bytes) is bytes,
            'amendment requires raw prior_bytes and authorization_bytes')
    prior_sha = _sha256_hex(prior_bytes)
    auth_sha = _sha256_hex(authorization_bytes)
    require(prior_sha == TRUSTED_PRIOR_LEDGER_SHA256,
            'Trusted prior ledger hash mismatch; refuse stale/foreign bytes')
    require(auth_sha == TRUSTED_AUTHORIZATION_SHA256,
            'Authorization bytes hash mismatch; refuse untrusted approval payload')
    auth = _parse_authorization(authorization_bytes)
    try:
        ledger = json.loads(prior_bytes.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'prior ledger JSON unreadable: {exc}') from exc
    require(isinstance(ledger, dict), 'prior ledger must be an object')
    _require_trusted_history_prefix(ledger)
    _require_v2_prior_authority(ledger)
    _job_identities(ledger['entries'], 'entries')
    _job_identities(ledger['reservations'], 'reservations')

    spent, reserved = totals(ledger)
    require(reserved == 0, 'amendment requires idle reserved==0')
    new = copy.deepcopy(ledger)
    # Change only authority / summaries / amendment list; preserve all else.
    new['authorized_total_usd'] = TOTAL
    new['operating_cap_usd'] = CAP
    new['buffer_usd'] = BUFFER
    new['estimated_spent_usd'] = spent
    new['reserved_usd'] = 0
    new['remaining_operating_usd'] = CAP - spent
    event = {
        'id': AUTH_ID,
        'user_quote': AUTH_QUOTE,
        'prior_authorized_total_usd': PRIOR_TOTAL,
        'additional_usd': ADDITIONAL_USD,
        'new_authorized_total_usd': TOTAL,
        'operating_cap_usd': CAP,
        'buffer_usd': BUFFER,
        'prior_ledger_sha256': prior_sha,
        'authorization_json_sha256': auth_sha,
        'authorization_schema': auth['schema'],
        'note': ('Same cumulative campaign; history-preserving adapter only. '
                 'No charge/reset/rewrite; remote ledger not mutated by this pure function. '
                 'Conservative allocations are not provider invoices.'),
    }
    events = list(new.get('authorization_amendments') or [])
    require(len(events) == 1, 'refuse duplicate/stale amendment history')
    events.append(event)
    new['authorization_amendments'] = events
    validate_authority(new)
    return new


def validate_authority(ledger):
    """Require exact v3 150/140/10 authority and trusted two-event history."""
    require(isinstance(ledger, dict), 'Existing ledger required; never initialize')
    _require_trusted_history_prefix(ledger)
    events = ledger.get('authorization_amendments')
    require(isinstance(events, list) and len(events) == 2,
            'Explicit v3 budget authorization missing or duplicated')
    second = events[1]
    require(second.get('id') == AUTH_ID
            and second.get('user_quote') == AUTH_QUOTE
            and second.get('additional_usd') == ADDITIONAL_USD
            and second.get('prior_authorized_total_usd') == PRIOR_TOTAL
            and second.get('new_authorized_total_usd') == TOTAL
            and second.get('operating_cap_usd') == CAP
            and second.get('buffer_usd') == BUFFER
            and second.get('prior_ledger_sha256') == TRUSTED_PRIOR_LEDGER_SHA256
            and second.get('authorization_json_sha256')
            == TRUSTED_AUTHORIZATION_SHA256
            and second.get('authorization_schema') == AUTH_SCHEMA,
            'Explicit budget authorization missing or changed')
    require(ledger.get('authorized_total_usd') == TOTAL
            and ledger.get('operating_cap_usd') == CAP
            and ledger.get('buffer_usd') == BUFFER,
            'ledger authority fields must equal fixed 150/140/10')
    # Authority caps themselves must be exact money types (not str/bool/NaN).
    require_summary_money(ledger.get('authorized_total_usd'), 'authorized_total_usd')
    require_summary_money(ledger.get('operating_cap_usd'), 'operating_cap_usd')
    require_summary_money(ledger.get('buffer_usd'), 'buffer_usd')
    _job_identities(ledger.get('entries') or [], 'entries')
    _job_identities(ledger.get('reservations') or [], 'reservations')
    # Validate all money fields and open flags; open reservation allowed here.
    # Summary *types* must already be valid money; stale-but-typed values may be
    # recomputed by refresh after normal append/reserve/settle. Malformed summary
    # types/nonfinite/negatives are refused and never laundered.
    require_summary_money(ledger.get('estimated_spent_usd'), 'estimated_spent_usd')
    require_summary_money(ledger.get('reserved_usd'), 'reserved_usd')
    require_summary_money(ledger.get('remaining_operating_usd'),
                          'remaining_operating_usd')
    spent, reserved = totals(ledger)
    remain = CAP - spent - reserved
    require(remain >= -1e-9, 'negative remaining operating under v3 authority')
    require(spent + reserved <= CAP + 1e-8, 'operating cap overflow')
    return True


def refresh(ledger):
    """Validate authority then update money summaries in place (intentional).

    Recalculates summaries that are type-legal but stale after append/reserve/
    settle. Refuses malformed summary types/nonfinite/negatives before any write
    (does not launder False/NaN/inf/str into valid values).
    """
    validate_authority(ledger)
    spent, reserved = totals(ledger)
    ledger.update(
        estimated_spent_usd=spent,
        reserved_usd=reserved,
        remaining_operating_usd=CAP - spent - reserved,
        authorized_total_usd=TOTAL,
        operating_cap_usd=CAP,
        buffer_usd=BUFFER,
    )
    return ledger


def preflight(ledger, job, reserve, output_exists=False):
    """v2-compatible preflight against CAP=140. Never spends BUFFER."""
    validate_authority(ledger)
    spent, reserved = totals(ledger)
    require(type(job) is str and job, 'job identity required')
    require(type(output_exists) is bool, 'output_exists must be bool')
    require(type(reserve) is not bool and type(reserve) in (int, float),
            'reserve must be finite positive non-bool numeric')
    require(math.isfinite(float(reserve)) and float(reserve) > 0,
            'reserve must be finite positive')
    reserve = float(reserve)
    if output_exists or any(
            item.get('job') == job
            for item in list(ledger.get('entries') or [])
            + list(ledger.get('reservations') or [])):
        raise RuntimeError('Existing job/output; no duplicate')
    if any(r.get('open') for r in ledger.get('reservations') or []):
        raise RuntimeError('Open reservation; audit before new launch')
    # Compare typed summaries without float()-coercing strings into money.
    summary_spent = require_summary_money(
        ledger.get('estimated_spent_usd'), 'estimated_spent_usd')
    summary_reserved = require_summary_money(
        ledger.get('reserved_usd'), 'reserved_usd')
    summary_remaining = require_summary_money(
        ledger.get('remaining_operating_usd'), 'remaining_operating_usd')
    require(abs(summary_spent - spent) <= 1e-9
            and abs(summary_reserved - reserved) <= 1e-9
            and abs(summary_remaining - (CAP - spent - reserved)) <= 1e-9,
            'Budget cap or summary mismatch')
    require(spent + reserve <= CAP + 1e-8, 'Budget cap or summary mismatch')
    return CAP - spent - reserve

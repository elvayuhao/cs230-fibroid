"""Explicit $200 authority, preserving the complete settled $150 history.

Pure local functions only. No IO, provider, remote mutation or launch. The v3
adapter is used on the actual prior $150 ledger only, never a projected ledger.
Completed v2/v3 and failed execution sources remain unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json

from campaigns.elva_20261127 import budget_v3 as v3

AUTH_ID = '20261202_user_total_200'
AUTH_QUOTE = '批准累计 $200，修复并审查后继续'
AUTH_SCHEMA = 'elva_campaign_explicit_budget_authorization_v1'
TOTAL, CAP, BUFFER, PRIOR_TOTAL, ADDITIONAL_USD = 200.0, 190.0, 10.0, 150.0, 50.0
TRUSTED_PRIOR_LEDGER_SHA256 = '050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485'
TRUSTED_AUTHORIZATION_SHA256 = '46b55ff141fa0f9e05515e61f513b09e5ef5c86f9838e6b4afb9691106847e9e'
BASELINE_ENTRY_COUNT, BASELINE_RESERVATION_COUNT = 17, 16
BASELINE_SETTLED_USD = 130.63333333333333
ENTRIES_SHA = 'd131efa2384b3dd85333c2aeeee44217aa169ac8d97061b5dca69a1efe5323cf'
# Exact canonical digest of all 16 historical reservations, including failed v1.
RESERVATIONS_SHA = 'c2ff59287fa78671fd6303ed1aa4dbafaab36291b0b5ff56f23d0bda7fe8e6de'
EVENTS_SHA = '2adbbd9adb31d48b002f1fb38a8d570a2a23d6edf4ca14e7ddf3a523d18a79b8'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode()


def totals(ledger):
    return v3.totals(ledger)


def _money(value, name):
    return v3.require_money(value, name)


def authorization_event():
    return dict(id=AUTH_ID, user_quote=AUTH_QUOTE,
        prior_authorized_total_usd=PRIOR_TOTAL, additional_usd=ADDITIONAL_USD,
        new_authorized_total_usd=TOTAL, operating_cap_usd=CAP, buffer_usd=BUFFER,
        prior_ledger_sha256=TRUSTED_PRIOR_LEDGER_SHA256,
        authorization_json_sha256=TRUSTED_AUTHORIZATION_SHA256,
        authorization_schema=AUTH_SCHEMA,
        note='Same cumulative campaign; all prior entries, reservations and authorizations retained. '
             'Conservative allocations are not provider invoices. No automatic buffer use.')


def _history(ledger):
    require(type(ledger) is dict, 'Existing ledger object required; never initialize')
    for key, count, expected in (
        ('entries', BASELINE_ENTRY_COUNT, ENTRIES_SHA),
        ('reservations', BASELINE_RESERVATION_COUNT, RESERVATIONS_SHA),
        ('authorization_amendments', 2, EVENTS_SHA),
    ):
        rows = ledger.get(key)
        require(type(rows) is list and len(rows) >= count, 'Missing trusted history: '+key)
        require(digest(canonical(rows[:count])) == expected, 'Historical prefix changed: '+key)
    for key in ('entries', 'reservations'):
        rows = ledger[key]
        require(all(type(r) is dict and type(r.get('job')) is str and r['job'] for r in rows),
                'Valid job identities required: '+key)
        require(len({r['job'] for r in rows}) == len(rows), 'Duplicate job identities: '+key)


def _summary_types(ledger):
    for key in ('estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'):
        _money(ledger.get(key), key)


def validate_authority(ledger):
    """Exact 200/190/10 plus full immutable old history and exact third event."""
    _history(ledger)
    require(len(ledger['authorization_amendments']) == 3
            and canonical(ledger['authorization_amendments'][2]) == canonical(authorization_event()),
            'Explicit v4 authorization missing, changed or duplicated')
    for key, expected in (('authorized_total_usd', TOTAL), ('operating_cap_usd', CAP),
                          ('buffer_usd', BUFFER)):
        require(_money(ledger.get(key), key) == expected, 'Exact 200/190/10 authority required')
    _summary_types(ledger)
    spent, reserved = totals(ledger)
    require(spent >= BASELINE_SETTLED_USD - 1e-9, 'Historical settlement cannot be reclaimed')
    require(spent + reserved <= CAP + 1e-8, 'Operating cap overflow; buffer is not spendable')
    return True


def amendment(prior_bytes, authorization_bytes):
    """Pure one-time transition from the exact settled v3 baseline."""
    require(type(prior_bytes) is bytes and type(authorization_bytes) is bytes,
            'Exact raw prior and authorization bytes required')
    require(digest(prior_bytes) == TRUSTED_PRIOR_LEDGER_SHA256, 'Trusted prior ledger hash mismatch')
    require(digest(authorization_bytes) == TRUSTED_AUTHORIZATION_SHA256, 'Authorization byte hash mismatch')
    auth = json.loads(authorization_bytes)
    for key, expected in (
        ('schema', AUTH_SCHEMA), ('authorization_id', AUTH_ID), ('user_quote', AUTH_QUOTE),
        ('client_date', '2026-12-02'), ('client_timezone', 'America/Los_Angeles'),
        ('prior_authorized_total_usd', PRIOR_TOTAL), ('additional_usd', ADDITIONAL_USD),
        ('authorized_total_usd', TOTAL), ('operating_cap_usd', CAP), ('buffer_usd', BUFFER),
    ):
        require(auth.get(key) == expected, 'Authorization field mismatch: '+key)
    prior = json.loads(prior_bytes)
    v3.validate_authority(prior)  # actual unchanged $150 data, no projection
    _history(prior)
    require(len(prior['entries']) == BASELINE_ENTRY_COUNT
            and len(prior['reservations']) == BASELINE_RESERVATION_COUNT
            and len(prior['authorization_amendments']) == 2, 'Exact baseline counts required')
    require(all(r['open'] is False for r in prior['reservations']), 'Amendment requires no open reservations')
    spent, reserved = totals(prior)
    require(abs(spent - BASELINE_SETTLED_USD) <= 1e-9 and reserved == 0, 'Baseline totals mismatch')
    require(abs(prior['estimated_spent_usd'] - spent) <= 1e-9
            and prior['reserved_usd'] == 0
            and abs(prior['remaining_operating_usd'] - (v3.CAP - spent)) <= 1e-9,
            'Baseline summaries mismatch')
    result = copy.deepcopy(prior)
    result.update(authorized_total_usd=TOTAL, operating_cap_usd=CAP, buffer_usd=BUFFER,
                  estimated_spent_usd=spent, reserved_usd=0, remaining_operating_usd=CAP-spent)
    result['authorization_amendments'].append(authorization_event())
    validate_authority(result)
    return result


def refresh(ledger):
    """Recompute typed stale summaries after normal append/settle, in memory."""
    validate_authority(ledger)
    spent, reserved = totals(ledger)
    ledger.update(estimated_spent_usd=spent, reserved_usd=reserved,
                  remaining_operating_usd=CAP-spent-reserved)
    return ledger


def preflight(ledger, job, reserve, output_exists=False):
    validate_authority(ledger)
    require(type(job) is str and job, 'Job identity required')
    require(type(output_exists) is bool, 'Boolean output identity required')
    reserve = _money(reserve, 'reserve')
    require(reserve > 0, 'Positive bounded reserve required')
    require(not output_exists and not any(x['job'] == job for key in ('entries', 'reservations')
                                        for x in ledger[key]), 'Existing job/output; no duplicate')
    require(not any(r['open'] for r in ledger['reservations']), 'Open reservation; reconcile first')
    spent, reserved = totals(ledger)
    require(abs(ledger['estimated_spent_usd']-spent) <= 1e-9
            and abs(ledger['reserved_usd']-reserved) <= 1e-9
            and abs(ledger['remaining_operating_usd']-(CAP-spent-reserved)) <= 1e-9,
            'Budget summary mismatch')
    require(spent+reserve <= CAP+1e-8, 'Insufficient operating budget; buffer is not spendable')
    return CAP-spent-reserve

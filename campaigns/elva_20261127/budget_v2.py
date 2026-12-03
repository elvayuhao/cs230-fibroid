"""Explicit Nov30 budget amendment; historical charges remain immutable."""
import copy
import math

AUTH_ID = '20261130_user_additional_50'
AUTH_QUOTE = '再增加 $50（总授权变为 $100）'
TOTAL = 100.0
CAP = 90.0
BUFFER = 10.0


def totals(ledger):
    if not isinstance(ledger.get('entries'), list) or not isinstance(ledger.get('reservations'), list):
        raise RuntimeError('Existing ledger required; never initialize')
    costs = [float(e['estimated_usd']) for e in ledger['entries']]
    reserves = [float(r['reserved_usd']) for r in ledger['reservations'] if r.get('open')]
    if not all(math.isfinite(x) and x >= 0 for x in costs + reserves):
        raise RuntimeError('Invalid budget amount')
    return sum(costs), sum(reserves)


def amendment(ledger, previous_sha):
    spent, reserved = totals(ledger)
    if (reserved or any(r.get('open') for r in ledger['reservations'])
            or ledger.get('authorization_amendments') or ledger.get('authorized_total_usd') not in (None, 50)
            or abs(ledger.get('estimated_spent_usd', -1)-spent)>1e-6
            or abs(ledger.get('remaining_operating_usd', -1)-(40-spent))>1e-6
            or len(previous_sha)!=64):
        raise RuntimeError('Budget amendment requires idle, unchanged original ledger')
    new = copy.deepcopy(ledger)
    new.update(authorized_total_usd=TOTAL, operating_cap_usd=CAP, buffer_usd=BUFFER,
               remaining_operating_usd=CAP-spent, reserved_usd=0)
    new['authorization_amendments'] = [{'id':AUTH_ID, 'user_quote':AUTH_QUOTE,
        'prior_authorized_total_usd':50.0, 'additional_usd':50.0,
        'new_authorized_total_usd':TOTAL, 'prior_ledger_sha256':previous_sha,
        'note':'Same cumulative campaign; no charge or reservation reset. Conservative ledger, not invoice.'}]
    return new


def validate_authority(ledger):
    events = ledger.get('authorization_amendments', [])
    if (len(events)!=1 or events[0].get('id')!=AUTH_ID or events[0].get('user_quote')!=AUTH_QUOTE
            or events[0].get('additional_usd')!=50 or events[0].get('prior_authorized_total_usd')!=50
            or events[0].get('new_authorized_total_usd')!=TOTAL
            or ledger.get('authorized_total_usd')!=TOTAL or ledger.get('operating_cap_usd')!=CAP
            or ledger.get('buffer_usd')!=BUFFER):
        raise RuntimeError('Explicit budget authorization missing or changed')


def refresh(ledger):
    validate_authority(ledger)
    spent, reserved = totals(ledger)
    ledger.update(estimated_spent_usd=spent, reserved_usd=reserved,
                  remaining_operating_usd=CAP-spent-reserved)
    return ledger


def preflight(ledger, job, reserve, output_exists=False):
    validate_authority(ledger)
    spent, reserved = totals(ledger)
    if output_exists or any(e.get('job')==job for e in ledger['entries']+ledger['reservations']):
        raise RuntimeError('Existing job/output; no duplicate')
    if any(r.get('open') for r in ledger['reservations']):
        raise RuntimeError('Open reservation; audit before new launch')
    if (not math.isfinite(reserve) or reserve<=0 or spent+reserve>CAP+1e-8
            or abs(ledger.get('estimated_spent_usd', -1)-spent)>1e-6
            or abs(ledger.get('reserved_usd', -1)-reserved)>1e-6
            or abs(ledger.get('remaining_operating_usd', -1)-(CAP-spent-reserved))>1e-6):
        raise RuntimeError('Budget cap or summary mismatch')
    return CAP-spent-reserve

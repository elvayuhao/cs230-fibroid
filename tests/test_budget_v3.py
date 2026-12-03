"""Compact synthetic tests for budget_v3 — pure local adapter only.

Not live authorization, remote ledger mutation, or production integration.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2 as v2
from campaigns.elva_20261127 import budget_v3 as v3

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / 'campaigns' / 'elva_20261127' / 'run_outputs'
PRIOR_PATH = RUN / (
    'dropout_smoke_ledger_'
    '3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3.json')
AUTH_PATH = RUN / 'budget_authorization_150_20261202.json'


@pytest.fixture(scope='module')
def prior_bytes():
    raw = PRIOR_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == v3.TRUSTED_PRIOR_LEDGER_SHA256
    return raw


@pytest.fixture(scope='module')
def auth_bytes():
    raw = AUTH_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == v3.TRUSTED_AUTHORIZATION_SHA256
    assert hashlib.sha256(raw).hexdigest() == (
        '09ace13759e48af8d7b856dc3bc264fd320ea9cf095394630aca9d95a7723f2a')
    return raw


@pytest.fixture
def amended(prior_bytes, auth_bytes):
    return v3.amendment(prior_bytes, auth_bytes)


def test_constants_and_v2_untouched():
    assert v3.TOTAL == 150.0 and v3.CAP == 140.0 and v3.BUFFER == 10.0
    assert v2.TOTAL == 100.0 and v2.CAP == 90.0 and v2.BUFFER == 10.0
    assert v3.AUTH_ID == '20261202_user_total_150'
    assert v3.AUTH_QUOTE == '批准累计$150，按审查流程继续'


def test_trusted_baseline_amendment_positive(prior_bytes, auth_bytes):
    prior = json.loads(prior_bytes)
    prior_snapshot = copy.deepcopy(prior)
    auth_snapshot = auth_bytes
    new = v3.amendment(prior_bytes, auth_bytes)
    # Inputs unmodified.
    assert json.loads(prior_bytes) == prior_snapshot
    assert auth_bytes == auth_snapshot
    assert prior == prior_snapshot
    spent, reserved = v3.totals(new)
    assert reserved == 0
    assert abs(spent - 85.66666666666666) <= 1e-9
    assert new['authorized_total_usd'] == 150.0
    assert new['operating_cap_usd'] == 140.0
    assert new['buffer_usd'] == 10.0
    assert abs(new['remaining_operating_usd'] - 54.33333333333334) <= 1e-9
    assert len(new['authorization_amendments']) == 2
    assert new['entries'] == prior['entries']
    assert new['reservations'] == prior['reservations']
    remain = v3.preflight(new, 'ordinary_dropout_v1', 44.966667)
    assert abs(remain - 9.366667) <= 1e-6


def test_unknown_top_level_fields_preserved(prior_bytes, auth_bytes):
    # Inject an unrelated field into a deepcopy-equivalent by amending then
    # checking preservation path via crafted prior that still hashes — cannot
    # change trusted bytes. Instead amend, then ensure event note/extra stay,
    # and that amending path deepcopy keeps all baseline keys.
    new = v3.amendment(prior_bytes, auth_bytes)
    for key in json.loads(prior_bytes):
        if key in ('authorized_total_usd', 'operating_cap_usd', 'buffer_usd',
                   'estimated_spent_usd', 'reserved_usd',
                   'remaining_operating_usd', 'authorization_amendments'):
            continue
        assert new[key] == json.loads(prior_bytes)[key]


def test_byte_tamper_prior_refused(prior_bytes, auth_bytes):
    tampered = prior_bytes[:-1] + (b'0' if prior_bytes[-1:] != b'0' else b'1')
    with pytest.raises(RuntimeError, match='[Tt]rusted prior|hash'):
        v3.amendment(tampered, auth_bytes)


def test_byte_tamper_auth_refused(prior_bytes, auth_bytes):
    tampered = auth_bytes[:-1] + (b'0' if auth_bytes[-1:] != b'0' else b'1')
    with pytest.raises(RuntimeError, match='[Aa]uthorization|hash'):
        v3.amendment(prior_bytes, tampered)


def test_wrong_quote_caps_in_auth_object_refused(prior_bytes, auth_bytes):
    auth = json.loads(auth_bytes)
    auth['user_quote'] = 'wrong quote'
    bad = (json.dumps(auth, ensure_ascii=False, indent=2) + '\n').encode()
    with pytest.raises(RuntimeError, match='hash|quote|Authorization'):
        v3.amendment(prior_bytes, bad)


@pytest.mark.parametrize('field,value', [
    ('authorized_total_usd', 200),
    ('operating_cap_usd', 150),
    ('buffer_usd', 0),
    ('additional_usd', 60),
    ('prior_authorized_total_usd', 90),
    ('authorization_id', 'other'),
    ('schema', 'other_schema'),
])
def test_wrong_auth_fields_cannot_bypass_hash(prior_bytes, auth_bytes, field, value):
    auth = json.loads(auth_bytes)
    auth[field] = value
    bad = (json.dumps(auth, ensure_ascii=False, indent=2) + '\n').encode()
    assert hashlib.sha256(bad).hexdigest() != v3.TRUSTED_AUTHORIZATION_SHA256
    with pytest.raises(RuntimeError, match='hash|Authorization|mismatch'):
        v3.amendment(prior_bytes, bad)


def test_duplicate_amendment_event_refused(amended):
    bad = copy.deepcopy(amended)
    bad['authorization_amendments'].append(copy.deepcopy(bad['authorization_amendments'][1]))
    with pytest.raises(RuntimeError, match='authorization|duplicat|missing'):
        v3.validate_authority(bad)


def test_historical_entries_mutation_refused(amended):
    bad = copy.deepcopy(amended)
    bad['entries'][0] = dict(bad['entries'][0], estimated_usd=0)
    with pytest.raises(RuntimeError, match='prefix|mutat|history|trusted'):
        v3.validate_authority(bad)


def test_historical_reservation_mutation_refused(amended):
    bad = copy.deepcopy(amended)
    bad['reservations'][0] = dict(bad['reservations'][0], reserved_usd=0.01)
    with pytest.raises(RuntimeError, match='prefix|mutat|history|trusted'):
        v3.validate_authority(bad)


def test_first_event_mutation_refused(amended):
    bad = copy.deepcopy(amended)
    bad['authorization_amendments'][0] = dict(
        bad['authorization_amendments'][0], user_quote='tampered')
    with pytest.raises(RuntimeError, match='first|trusted|mutat|authorization'):
        v3.validate_authority(bad)


def test_open_reservation_allowed_in_refresh_not_preflight(amended):
    ledger = copy.deepcopy(amended)
    ledger['reservations'].append({
        'job': 'synthetic_open_probe',
        'open': True,
        'reserved_usd': 1.0,
        'status': 'open',
        'timeout_s': 1,
        'created_unix': 1,
        'closed_unix': None,
    })
    v3.validate_authority(ledger)
    v3.refresh(ledger)
    assert ledger['reserved_usd'] == 1.0
    assert abs(ledger['remaining_operating_usd'] - (140.0 - 85.66666666666666 - 1.0)) <= 1e-9
    with pytest.raises(RuntimeError, match='[Oo]pen reservation'):
        v3.preflight(ledger, 'ordinary_dropout_v1', 44.966667)


def test_runtime_append_reserve_settle_without_io(amended):
    ledger = copy.deepcopy(amended)
    # Idle preflight for synthetic job.
    remain = v3.preflight(ledger, 'synthetic_budget_v3_probe', 2.5)
    assert remain == pytest.approx(140.0 - 85.66666666666666 - 2.5)
    # Append open reservation (in-memory only).
    ledger['reservations'].append({
        'job': 'synthetic_budget_v3_probe',
        'open': True,
        'reserved_usd': 2.5,
        'status': 'open',
        'timeout_s': 10,
        'created_unix': 2,
        'closed_unix': None,
    })
    v3.refresh(ledger)
    assert ledger['reserved_usd'] == 2.5
    # Historical prefixes untouched.
    assert hashlib.sha256(
        json.dumps(ledger['entries'][:16], sort_keys=True, separators=(',', ':'),
                   ensure_ascii=False).encode()
    ).hexdigest() == v3.TRUSTED_ENTRIES_PREFIX_SHA256
    # Settle: close reservation, append entry.
    ledger['reservations'][-1]['open'] = False
    ledger['reservations'][-1]['status'] = 'settled'
    ledger['reservations'][-1]['closed_unix'] = 3
    ledger['entries'].append({
        'job': 'synthetic_budget_v3_probe',
        'estimated_usd': 2.5,
        'actual_usd': 2.5,
        'reserved_usd': 2.5,
        'status': 'succeeded',
        'gpu': 'A10G',
        'elapsed_s': 1,
    })
    v3.refresh(ledger)
    assert ledger['reserved_usd'] == 0
    assert abs(ledger['estimated_spent_usd'] - (85.66666666666666 + 2.5)) <= 1e-9
    # New job still ok; same job refused.
    v3.preflight(ledger, 'synthetic_budget_v3_other', 1.0)
    with pytest.raises(RuntimeError, match='[Ee]xisting job|duplicate'):
        v3.preflight(ledger, 'synthetic_budget_v3_probe', 1.0)


def test_output_guard_and_summary_mismatch(amended):
    with pytest.raises(RuntimeError, match='[Ee]xisting job|output|duplicate'):
        v3.preflight(amended, 'fresh_job', 1.0, output_exists=True)
    bad = copy.deepcopy(amended)
    bad['remaining_operating_usd'] = 0
    with pytest.raises(RuntimeError, match='summary|cap|mismatch'):
        v3.preflight(bad, 'fresh_job', 1.0)


@pytest.mark.parametrize('reserve', [True, False, '1.0', float('nan'), float('inf'), 0, -1])
def test_reserve_numeric_edges(amended, reserve):
    with pytest.raises((RuntimeError, TypeError, ValueError)):
        v3.preflight(amended, 'fresh_job_edges', reserve)


def test_exact_cap_and_buffer_boundaries(amended):
    spent, _ = v3.totals(amended)
    # Exact remaining operating is reservable; one cent over refuses.
    exact = v3.CAP - spent
    assert v3.preflight(amended, 'exact_cap_job', exact) == pytest.approx(0.0)
    with pytest.raises(RuntimeError, match='[Cc]ap|mismatch|Budget'):
        v3.preflight(amended, 'over_cap_job', exact + 0.01)
    # Buffer must not be spendable via preflight (CAP not TOTAL).
    with pytest.raises(RuntimeError, match='[Cc]ap|mismatch|Budget'):
        v3.preflight(amended, 'buffer_spend_job', exact + v3.BUFFER)


def test_bool_money_rejected_in_totals(amended):
    bad = copy.deepcopy(amended)
    bad['entries'] = list(bad['entries']) + [{
        'job': 'bool_money_job',
        'estimated_usd': True,
        'status': 'x',
    }]
    with pytest.raises(RuntimeError, match='bool|amount|numeric'):
        v3.totals(bad)


def test_malformed_open_flag_rejected(amended):
    bad = copy.deepcopy(amended)
    bad['reservations'] = list(bad['reservations']) + [{
        'job': 'bad_open_flag',
        'open': 1,
        'reserved_usd': 1.0,
        'status': 'x',
    }]
    with pytest.raises(RuntimeError, match='open|bool'):
        v3.totals(bad)


def test_duplicate_jobs_within_entries_rejected(amended):
    bad = copy.deepcopy(amended)
    bad['entries'] = list(bad['entries']) + [dict(bad['entries'][0], job=bad['entries'][0]['job'])]
    # Same job twice in entries — strip by changing nothing: actually duplicate identity
    bad['entries'][-1] = dict(bad['entries'][0])  # identical job
    with pytest.raises(RuntimeError, match='duplicate'):
        v3.validate_authority(bad)


def test_entry_and_reservation_may_share_job(amended):
    # Baseline already shares jobs across lists; authority must accept.
    v3.validate_authority(amended)
    jobs_e = {e['job'] for e in amended['entries']}
    jobs_r = {r['job'] for r in amended['reservations']}
    assert jobs_e & jobs_r


def test_fake_100_projection_refused(amended):
    bad = copy.deepcopy(amended)
    bad['authorized_total_usd'] = 100.0
    bad['operating_cap_usd'] = 90.0
    with pytest.raises(RuntimeError, match='authority|150|140|authorization'):
        v3.validate_authority(bad)


def test_non_bytes_amendment_refused(prior_bytes, auth_bytes):
    with pytest.raises(RuntimeError, match='bytes'):
        v3.amendment(prior_bytes.decode(), auth_bytes)
    with pytest.raises(RuntimeError, match='bytes'):
        v3.amendment(prior_bytes, auth_bytes.decode())

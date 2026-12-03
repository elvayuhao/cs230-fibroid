"""Independent checks: real saved baseline, no network or live ledger writes."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v3 as b

ROOT = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'
BASE = ROOT / 'dropout_smoke_ledger_3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3.json'
AUTH = ROOT / 'budget_authorization_150_20261202.json'
RESERVE = (79740 + 300) / 3600 * 2 + .5


def ledger():
    raw, auth = BASE.read_bytes(), AUTH.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '3323fc47bd74390229a4406bcf53e20c72b85cf90d6d0ab78fece0dbff009ca3'
    assert hashlib.sha256(auth).hexdigest() == '09ace13759e48af8d7b856dc3bc264fd320ea9cf095394630aca9d95a7723f2a'
    return b.amendment(raw, auth)


def test_actual_amendment_preserves_every_history_field_and_buffer():
    old = json.loads(BASE.read_bytes())
    new = ledger()
    allowed = {'authorization_amendments', 'authorized_total_usd', 'operating_cap_usd',
               'buffer_usd', 'estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'}
    assert {k:v for k,v in old.items() if k not in allowed} == {k:v for k,v in new.items() if k not in allowed}
    assert new['authorization_amendments'][:-1] == old['authorization_amendments']
    assert len(new['authorization_amendments']) == 2
    assert (new['authorized_total_usd'], new['operating_cap_usd'], new['buffer_usd']) == (150, 140, 10)
    assert new['estimated_spent_usd'] == pytest.approx(85.66666666666666)
    before = copy.deepcopy(new)
    assert b.preflight(new, '20261201_ordinary_dropout_v1', RESERVE) == pytest.approx(9.366666666666674)
    assert new == before


@pytest.mark.parametrize('which', ['baseline', 'authorization'])
def test_raw_byte_tamper_fails(which):
    raw, auth = BASE.read_bytes(), AUTH.read_bytes()
    with pytest.raises((RuntimeError, ValueError)):
        b.amendment(raw + (b' ' if which == 'baseline' else b''),
                    auth + (b' ' if which == 'authorization' else b''))


@pytest.mark.parametrize('field', ['entries', 'reservations', 'authorization_amendments'])
def test_historical_prefix_mutation_fails(field):
    d = ledger()
    d[field][0]['supervisor_injected_field'] = 'not in trusted baseline'
    with pytest.raises((RuntimeError, ValueError)):
        b.validate_authority(d)


@pytest.mark.parametrize('value', [True, False, float('nan'), float('inf'), -1, '1'])
def test_reserve_types_and_nonfinite_fail_without_mutation(value):
    d = ledger()
    before = copy.deepcopy(d)
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        b.preflight(d, 'future_job', value)
    assert d == before


@pytest.mark.parametrize('field', ['authorized_total_usd', 'operating_cap_usd', 'buffer_usd',
                                  'estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'])
def test_nonfinite_summaries_never_admit_launch(field):
    d = ledger()
    d[field] = float('nan')
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        b.preflight(d, 'future_job', RESERVE)


def test_operating_boundary_never_spends_buffer():
    d = ledger()
    remaining = 140 - d['estimated_spent_usd']
    assert b.preflight(d, 'future_job', remaining) == pytest.approx(0)
    with pytest.raises((RuntimeError, ValueError)):
        b.preflight(d, 'future_job', remaining + .001)
    with pytest.raises((RuntimeError, ValueError)):
        b.preflight(d, 'future_job', RESERVE, output_exists=True)


def test_append_reserve_settle_and_duplicate_protection():
    d = ledger()
    old = copy.deepcopy(d)
    job = '20261201_ordinary_dropout_v1'
    d['reservations'].append({'job': job, 'reserved_usd': RESERVE, 'open': True})
    b.refresh(d)
    b.validate_authority(d)
    assert d['remaining_operating_usd'] == pytest.approx(9.366666666666674)
    with pytest.raises((RuntimeError, ValueError)):
        b.preflight(d, 'other_job', 1)
    d['reservations'][-1]['open'] = False
    d['entries'].append({'job': job, 'estimated_usd': RESERVE, 'status': 'pending_supervisor'})
    b.refresh(d)
    b.validate_authority(d)
    assert d['reserved_usd'] == 0
    assert d['entries'][:-1] == old['entries']
    assert d['reservations'][:-1] == old['reservations']
    assert d['authorization_amendments'] == old['authorization_amendments']
    with pytest.raises((RuntimeError, ValueError)):
        b.preflight(d, job, 1)
    d['entries'].append(copy.deepcopy(d['entries'][-1]))
    with pytest.raises((RuntimeError, ValueError)):
        b.refresh(d)


@pytest.mark.parametrize('open_value', [1, 'false', None])
def test_nonboolean_open_flags_fail(open_value):
    d = ledger()
    d['reservations'].append({'job': 'future_job', 'reserved_usd': 1, 'open': open_value})
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        b.refresh(d)


def test_closed_reservation_nonfinite_still_fails():
    d = ledger()
    d['reservations'].append({'job': 'future_job', 'reserved_usd': float('nan'), 'open': False})
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        b.refresh(d)


def test_duplicate_amendment_rejected():
    d = ledger()
    with pytest.raises((RuntimeError, ValueError)):
        b.amendment(json.dumps(d).encode(), AUTH.read_bytes())


@pytest.mark.parametrize('field', ['estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'])
def test_numeric_strings_are_not_valid_summaries(field):
    d = ledger()
    d[field] = str(d[field])
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        b.preflight(d, 'future_job', RESERVE)


@pytest.mark.parametrize('value', [False, float('nan'), float('inf'), '0'])
def test_refresh_does_not_launder_invalid_summary_types(value):
    d = ledger()
    d['reserved_usd'] = value
    before = json.dumps(d, sort_keys=True)
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        b.refresh(d)
    assert json.dumps(d, sort_keys=True) == before


def test_authorization_schema_bound_at_runtime():
    d = ledger()
    d['authorization_amendments'][1]['authorization_schema'] = 'unrelated_schema'
    with pytest.raises((RuntimeError, ValueError)):
        b.validate_authority(d)

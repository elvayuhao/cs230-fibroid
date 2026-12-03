"""Actual saved-byte authority plus pure synthetic lifecycle; never remote IO."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v3 as v3, budget_v4 as b

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'campaigns/elva_20261127/run_outputs'
PAIR = 44.96666666666667


@pytest.fixture(scope='module')
def prior():
    packet = json.loads((RUN / 'ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_bytes())
    raw = packet['ledger']['raw'].encode()
    assert b.digest(raw) == '050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485'
    return raw


@pytest.fixture(scope='module')
def auth():
    raw = (RUN / 'budget_authorization_200_20261202.json').read_bytes()
    assert b.digest(raw) == '46b55ff141fa0f9e05515e61f513b09e5ef5c86f9838e6b4afb9691106847e9e'
    return raw


@pytest.fixture
def amended(prior, auth):
    return b.amendment(prior, auth)


def test_exact_transition_keeps_every_other_field(prior, auth, amended):
    old = json.loads(prior)
    changed = {'authorized_total_usd', 'operating_cap_usd', 'buffer_usd',
               'estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd',
               'authorization_amendments'}
    assert set(amended) == set(old)
    for key in set(old) - changed:
        assert b.canonical(amended[key]) == b.canonical(old[key])
    assert len(amended['entries']) == 17 and len(amended['reservations']) == 16
    assert amended['authorization_amendments'][:2] == old['authorization_amendments']
    assert len(amended['authorization_amendments']) == 3
    assert b.totals(amended) == pytest.approx((130.63333333333333, 0))
    assert amended['remaining_operating_usd'] == pytest.approx(59.36666666666667)
    assert b.preflight(amended, 'new_reviewed_identity', PAIR) == pytest.approx(14.4)
    assert amended['buffer_usd'] == 10
    assert b.digest(prior) == b.TRUSTED_PRIOR_LEDGER_SHA256
    assert b.digest(auth) == b.TRUSTED_AUTHORIZATION_SHA256


def test_no_projection_old_adapter_rejects_new_authority(amended, prior):
    assert v3.validate_authority(json.loads(prior))
    with pytest.raises(RuntimeError):
        v3.validate_authority(amended)
    with pytest.raises(RuntimeError):
        b.preflight(json.loads(prior), 'new_identity', 1)


@pytest.mark.parametrize('which', ['prior', 'auth', 'repeat', 'prior_type', 'auth_type'])
def test_exact_raw_bytes_and_single_transition(prior, auth, amended, which):
    p, a = prior, auth
    if which == 'prior': p += b' '
    if which == 'auth': a += b' '
    if which == 'repeat': p = b.canonical(amended)
    if which == 'prior_type': p = p.decode()
    if which == 'auth_type': a = a.decode()
    with pytest.raises(RuntimeError):
        b.amendment(p, a)


@pytest.mark.parametrize('key,index', [('entries', 0), ('entries', 16),
    ('reservations', 0), ('reservations', 15), ('authorization_amendments', 0),
    ('authorization_amendments', 1), ('authorization_amendments', 2)])
def test_every_historical_boundary_and_new_event_immutable(amended, key, index):
    amended[key][index]['unreviewed_change'] = 1
    with pytest.raises(RuntimeError):
        b.validate_authority(amended)


@pytest.mark.parametrize('key', ['entries', 'reservations', 'authorization_amendments'])
@pytest.mark.parametrize('change', ['missing', 'short', 'duplicate', 'none'])
def test_missing_short_duplicate_history_refused(amended, key, change):
    if change == 'missing': del amended[key]
    if change == 'short': amended[key].pop()
    if change == 'duplicate': amended[key].append(copy.deepcopy(amended[key][-1]))
    if change == 'none': amended[key] = None
    with pytest.raises(RuntimeError):
        b.validate_authority(amended)


@pytest.mark.parametrize('key', ['authorized_total_usd', 'operating_cap_usd', 'buffer_usd',
    'estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'])
@pytest.mark.parametrize('value', [True, '200', float('nan'), float('inf'), -1, None])
def test_invalid_money_types_cannot_be_refreshed(amended, key, value):
    amended[key] = value
    with pytest.raises(RuntimeError):
        b.refresh(amended)


@pytest.mark.parametrize('key,value', [('authorized_total_usd', 201),
    ('operating_cap_usd', 200), ('buffer_usd', 0)])
def test_numeric_authority_changes_refused(amended, key, value):
    amended[key] = value
    with pytest.raises(RuntimeError):
        b.validate_authority(amended)


@pytest.mark.parametrize('value', [True, '1', float('nan'), float('inf'), -1, None, 0, 60])
def test_invalid_or_over_cap_reserve_refused(amended, value):
    with pytest.raises(RuntimeError):
        b.preflight(amended, 'new', value)


@pytest.mark.parametrize('job,exists', [('', False), (None, False), ('new', True),
    ('new', 'false'), ('20261201_ordinary_dropout_v1', False)])
def test_identity_and_existing_failed_job_guard(amended, job, exists):
    with pytest.raises(RuntimeError):
        b.preflight(amended, job, 1, output_exists=exists)


@pytest.mark.parametrize('key', ['estimated_spent_usd', 'reserved_usd', 'remaining_operating_usd'])
def test_stale_summaries_refuse_preflight_but_refresh_is_explicit(amended, key):
    amended[key] += 1
    with pytest.raises(RuntimeError, match='summary'):
        b.preflight(amended, 'new', PAIR)
    b.refresh(amended)
    assert b.preflight(amended, 'new', PAIR) == pytest.approx(14.4)


def reserve_and_settle(ledger, job, amount):
    b.preflight(ledger, job, amount)
    ledger['reservations'].append(dict(job=job, open=True, reserved_usd=amount))
    b.refresh(ledger)
    assert ledger['reserved_usd'] == amount
    with pytest.raises(RuntimeError, match='Open reservation'):
        b.preflight(ledger, job+'_other', 1)
    ledger['reservations'][-1]['open'] = False
    ledger['entries'].append(dict(job=job, estimated_usd=amount))
    b.refresh(ledger)


def test_real_shaped_pair_and_diagnostic_lifecycle(amended, prior):
    reserve_and_settle(amended, 'synthetic_reviewed_pair', PAIR)
    assert b.totals(amended) == pytest.approx((175.6, 0))
    assert amended['remaining_operating_usd'] == pytest.approx(14.4)
    reserve_and_settle(amended, 'synthetic_metadata_probe', 1)
    assert amended['remaining_operating_usd'] == pytest.approx(13.4)
    assert amended['entries'][:17] == json.loads(prior)['entries']
    assert amended['reservations'][:16] == json.loads(prior)['reservations']
    assert amended['buffer_usd'] == 10


@pytest.mark.parametrize('key,row', [
    ('entries', {'job': 'new', 'estimated_usd': True}),
    ('entries', {'job': 'new', 'estimated_usd': 60}),
    ('entries', {'job': '', 'estimated_usd': 1}),
    ('entries', None),
    ('reservations', {'job': 'new', 'reserved_usd': 1, 'open': 'false'}),
    ('reservations', {'job': 'new', 'reserved_usd': -1, 'open': False}),
    ('reservations', {'job': 'new', 'reserved_usd': 60, 'open': True}),
])
def test_invalid_appended_rows_and_overflow(amended, key, row):
    amended[key].append(row)
    with pytest.raises(RuntimeError):
        b.refresh(amended)


def test_fresh_import_is_provider_free_and_frozen_adapters_unchanged():
    script = '''
import sys, importlib.abc
class NoProvider(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('modal','wandb','torch'):
            raise AssertionError('Provider/model import: '+fullname)
sys.meta_path.insert(0,NoProvider())
from campaigns.elva_20261127 import budget_v4
assert budget_v4.CAP == 190
assert not any(k.split('.')[0] in ('modal','wandb','torch') for k in sys.modules)
'''
    result = subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    for name, expected in {
        'budget_v2.py': '63ee29f57577be974b9440e8721793c71222e9d4a755c452c03044ab23597fe2',
        'budget_v3.py': '09f7f214a016e40c065c9bdb38cba80f7f0034b1bae983e6369b8ea876a3bc77',
    }.items():
        assert hashlib.sha256((ROOT / 'campaigns/elva_20261127' / name).read_bytes()).hexdigest() == expected

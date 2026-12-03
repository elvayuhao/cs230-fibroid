"""Compact local budget_v3 integration across unlaunched Dropout layers.

Inert only: no live SDK, remote ledger write, MRI, or paid spawn.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tests.dropout_import_isolation import offline_dropout_imports

pytestmark = pytest.mark.usefixtures('offline_dropout_imports')

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_dispatch_integration as disp
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import launch_dropout as launch
from tests.test_dropout_dispatch_integration import _dispatch_kwargs
from tests.test_dropout_provider_transport import InertStagedWrapperLoader
from tests.test_launch_dropout import (
    PRIOR_LEDGER_PATH,
    current_ledger,
    fitting_ledger,
    unamended_v2_ledger,
)


def test_maps_are_base19_packaging21_with_budget_v3():
    assert len(c.FILES) == 19
    assert 'campaigns/elva_20261127/budget_v3.py' in c.FILES
    assert 'campaigns/elva_20261127/budget_v2.py' in c.FILES
    assert len(pkg.packaging_candidate_rels()) == 21
    assert budget_v3.TOTAL == 150.0 and budget_v3.CAP == 140.0
    assert budget_v2.TOTAL == 100.0 and budget_v2.CAP == 90.0
    assert sub.FIXED_PROVIDER_SURFACE['packaging_candidate_count'] == 21
    assert sub.FIXED_PROVIDER_SURFACE['base_source_file_count'] == 19
    assert tr.FIXED_TRANSPORT['packaging_candidate_count'] == 21
    assert tr.FIXED_TRANSPORT['base_source_file_count'] == 19


def test_fitting_history_accepts_exact_reserve_and_settlement_math():
    ledger = fitting_ledger()
    spent, reserved = budget_v3.totals(ledger)
    assert reserved == 0
    assert spent == pytest.approx(85.66666666666666)
    remain = budget_v3.preflight(ledger, c.JOB, c.RESERVE)
    assert remain == pytest.approx(9.366666666666674)
    # Synthetic reserve → settle path preserves historical prefixes.
    before_entries = copy.deepcopy(ledger['entries'])
    before_res = copy.deepcopy(ledger['reservations'])
    before_auth = copy.deepcopy(ledger['authorization_amendments'])
    ledger['reservations'].append({
        'job': c.JOB, 'open': True, 'reserved_usd': c.RESERVE,
        'timeout_s': c.TIMEOUT + c.STARTUP,
    })
    budget_v3.refresh(ledger)
    assert ledger['remaining_operating_usd'] == pytest.approx(9.366666666666674)
    ledger['reservations'][-1]['open'] = False
    ledger['entries'].append({
        'job': c.JOB, 'estimated_usd': c.RESERVE, 'status': 'synthetic_settled'})
    budget_v3.refresh(ledger)
    assert ledger['estimated_spent_usd'] == pytest.approx(130.63333333333333)
    assert ledger['reserved_usd'] == 0
    assert ledger['remaining_operating_usd'] == pytest.approx(9.366666666666674)
    assert ledger['buffer_usd'] == 10.0
    assert ledger['entries'][:-1] == before_entries
    assert ledger['reservations'][:-1] == before_res
    assert ledger['authorization_amendments'] == before_auth


def test_unamended_100_ledger_refused_by_contract_and_dispatch(tmp_path):
    raw = unamended_v2_ledger()
    assert raw['authorized_total_usd'] == 100.0
    with pytest.raises((RuntimeError, ValueError)):
        c.check_budget_capacity(raw, output_exists=False)
    loader = InertStagedWrapperLoader(tmp_path / 'unused')
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=raw, loader=loader)
    with pytest.raises((RuntimeError, ValueError)):
        disp.run_durable_host_dispatch(**kw)
    assert loader.calls == []
    assert not (out / sub.ATTEMPT_NAME).exists()


def test_current_insufficient_post_history_charge_refuses_before_attempt(tmp_path):
    loader = InertStagedWrapperLoader(tmp_path / 'unused')
    kw, _, _, out = _dispatch_kwargs(
        tmp_path, ledger=current_ledger(), loader=loader)
    with pytest.raises((RuntimeError, ValueError), match='cannot fit|reserve|operating|Budget|capacity'):
        disp.run_durable_host_dispatch(**kw)
    assert loader.calls == []
    assert not (out / sub.ATTEMPT_NAME).exists()


def test_dispatch_positive_with_trusted_amended_ledger(tmp_path):
    loader = InertStagedWrapperLoader(tmp_path / 'unused')
    kw, _, _, out = _dispatch_kwargs(
        tmp_path, ledger=fitting_ledger(), loader=loader)
    result = disp.run_durable_host_dispatch(**kw)
    assert result['synthetic'] is True
    assert result['paid_submission'] is False
    assert (out / sub.ATTEMPT_NAME).is_file()
    assert loader.calls


def test_trusted_prior_bytes_still_match_constants():
    digest = hashlib.sha256(PRIOR_LEDGER_PATH.read_bytes()).hexdigest()
    assert digest == budget_v3.TRUSTED_PRIOR_LEDGER_SHA256
    assert launch.assert_free_space  # module remains importable

"""Local actual receipt checks and corrupted-copy negatives; no MRI or network."""
import json
import shutil
from pathlib import Path

import pytest

from campaigns.elva_20261127 import build_dashboard as builder
from campaigns.elva_20261127 import dropout_failure_dashboard as d

OUT = Path(__file__).resolve().parents[1] / 'campaigns/elva_20261127/run_outputs'


@pytest.fixture
def receipts(tmp_path):
    for name in (d.LAUNCH_NAME, d.READBACK_NAME):
        shutil.copyfile(OUT / name, tmp_path / name)
    return tmp_path


def test_actual_failure_is_not_efficacy(receipts):
    x = d.build_dropout_failure(receipts)
    assert x['verified_failure'] and x['recorded_attempt']
    assert not any(x[k] for k in ('training_complete', 'efficacy_claim', 'audit_passed', 'retry_authorized'))
    assert x['app_id'] == d.APP_ID and x['function_call_id'] == d.CALL_ID
    assert x['ledger']['estimated_spent_usd'] == pytest.approx(130.63333333333333)
    assert 'NOT a provider invoice' in x['note'] and 'not yet authorization' in x['note']


@pytest.mark.parametrize('name', [d.LAUNCH_NAME, d.READBACK_NAME])
@pytest.mark.parametrize('mutation', ['missing', 'altered', 'symlink', 'oversized'])
def test_mutated_receipts_cannot_claim_acceptance(receipts, name, mutation):
    path = receipts / name
    if mutation == 'missing':
        path.unlink()
    elif mutation == 'altered':
        path.write_text('{}')
    elif mutation == 'oversized':
        path.write_bytes(b' ' * (d.MAX_BYTES + 1))
    else:
        target = receipts / 'aliased.json'
        path.rename(target)
        path.symlink_to(target)
    result = d.build_dropout_failure(receipts)
    assert not result['verified_failure'] and result['ledger'] is None
    assert result['recorded_attempt'] and not result['training_complete']


def test_ancestor_alias_is_not_verified(receipts, tmp_path):
    alias = tmp_path / 'alias'
    alias.symlink_to(receipts, target_is_directory=True)
    assert not d.build_dropout_failure(alias)['verified_failure']


@pytest.mark.parametrize('field,value', [('estimated_spent_usd', 140),
    ('authorized_total_usd', 200), ('reserved_usd', 1), ('estimated_spent_usd', float('nan'))])
def test_newer_or_uncertain_ledger_is_not_regressed(receipts, field, value):
    current = dict(estimated_spent_usd=84, authorized_total_usd=100, reserved_usd=0)
    current[field] = value
    assert d.prefer_settled_snapshot(current, d.build_dropout_failure(receipts)) is current


def test_absent_attempt_retains_historical_resource(tmp_path):
    x = d.build_dropout_failure(tmp_path)
    assert not x['recorded_attempt'] and not x['verified_failure']


def test_builder_shows_failure_and_preserves_resource_separation(receipts, monkeypatch):
    monkeypatch.setattr(builder, 'OUT', receipts)
    monkeypatch.setattr(builder, 'DIST', receipts / 'dashboard/dist')
    builder.main()
    value = json.loads((builder.DIST / 'data.js').read_text().removeprefix('window.CAMPAIGN=').removesuffix(';\n'))
    assert value['budget']['total'] == 150
    assert value['budget']['operating_cap'] == 140
    assert value['budget']['remaining'] == pytest.approx(9.366666666666674)
    assert value['budget']['reserved'] == 0
    assert value['dropout_production']['verified_failure']
    assert value['tests'] == 2144  # passing local tests do not erase cloud failure
    assert 'ledger' not in value['dropout_production']
    assert value['queue'][0]['id'] == 'ordinarydropout'
    assert 'FAILED before training' in value['queue'][0]['status']
    assert 'Archived compute mismatch' in value['research_steps'][1]['evidence']
    assert value['research_steps'][3]['status'] == 'Not trained · validity-gated'

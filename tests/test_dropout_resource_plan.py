"""Synthetic arithmetic fixtures only; no claim of a measured real-data smoke."""
import copy

import pytest

from campaigns.elva_20261127 import budget_v2 as b
from campaigns.elva_20261127 import dropout_resource_plan as r


@pytest.fixture
def fixtures():
    ledger = dict(entries=[dict(job='historical', estimated_usd=84.)], reservations=[],
                  estimated_spent_usd=84., reserved_usd=0., remaining_operating_usd=6.,
                  authorized_total_usd=100., operating_cap_usd=90., buffer_usd=10.,
                  authorization_amendments=[dict(id=b.AUTH_ID, user_quote=b.AUTH_QUOTE,
                    additional_usd=50., prior_authorized_total_usd=50., new_authorized_total_usd=100.)])
    evidence = dict(kind='reviewed_real_dropout_resource_smoke', source_binding_verified=True,
                    artifact_audit_passed=True, smoke_weights_reused=False,
                    review_sha256='a'*64, smoke_artifact_sha256='b'*64,
                    resources=dict(gpu='A10G', cpu_max=4, ram_max_mib=16384, retries=0),
                    counts=dict(train=204, validation=36, unopened_test=60,
                                validation_slices=824, test_pixels_loaded=0,
                                batch_size=16, input_shape=[1, 256, 256]),
                    peak_ram_mib=4096, projected_output_bytes=1024**3,
                    cloud_free_bytes=20*1024**3)
    evidence.update({key: .1 for key in r.GLOBAL_STAGES})
    evidence['arms'] = {arm: dict(measured_updates=8,
                                 **{key: .1 for key in r.REQUIRED_STAGES}) for arm in r.ARMS}
    return evidence, ledger


def test_pure_estimate_includes_full_audit_and_no_authority(fixtures):
    ev, ledger = fixtures
    before = copy.deepcopy(fixtures)
    result = r.estimate_from_reviewed_smoke(ev, ledger)
    assert fixtures == before
    assert result['components_seconds']['control/update_seconds'] == pytest.approx(349.2)
    assert result['components_seconds']['control/audit_input_and_mask_batch_seconds'] == pytest.approx(349.2)
    assert result['components_seconds']['control/validation_all_36_seconds'] == pytest.approx(1.4)
    assert result['components_seconds']['control/input_preflight_epoch_seconds'] == pytest.approx(3.6)
    assert result['fits_operating_cap'] and result['launch_approval'] is False
    assert result['buffer_used_usd'] == 0 and result['writes'] is False


def test_expensive_plan_reports_shortfall_without_spending_buffer(fixtures):
    ev, ledger = fixtures
    for arm in r.ARMS:
        ev['arms'][arm]['update_seconds'] = 3
    result = r.estimate_from_reviewed_smoke(ev, ledger)
    assert not result['fits_operating_cap'] and result['operating_shortfall_usd'] > 0
    assert ledger['authorized_total_usd'] == 100 and result['buffer_used_usd'] == 0


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), None, True])
def test_bad_timings_rejected(fixtures, value):
    ev, ledger = fixtures
    ev['arms']['control']['update_seconds'] = value
    with pytest.raises(ValueError): r.estimate_from_reviewed_smoke(ev, ledger)


@pytest.mark.parametrize('key,value', [
    ('kind', 'synthetic'), ('source_binding_verified', False),
    ('artifact_audit_passed', False), ('smoke_weights_reused', True),
    ('review_sha256', 'wrong'), ('peak_ram_mib', 16000), ('cloud_free_bytes', 1024),
])
def test_no_synthetic_or_incomplete_evidence(fixtures, key, value):
    ev, ledger = fixtures
    ev[key] = value
    with pytest.raises(ValueError): r.estimate_from_reviewed_smoke(ev, ledger)


def test_open_zero_reservation_is_still_not_idle(fixtures):
    ev, ledger = fixtures
    ledger['reservations'].append(dict(open=True, reserved_usd=0))
    with pytest.raises(ValueError): r.estimate_from_reviewed_smoke(ev, ledger)


def test_ledger_summary_not_silently_repaired(fixtures):
    ev, ledger = fixtures
    ledger['remaining_operating_usd'] = 8
    with pytest.raises(ValueError): r.estimate_from_reviewed_smoke(ev, ledger)


def test_smaller_workload_and_missing_arm_are_rejected(fixtures):
    ev, ledger = fixtures
    ev['counts']['validation_slices'] = 12
    with pytest.raises(ValueError): r.estimate_from_reviewed_smoke(ev, ledger)
    ev['counts']['validation_slices'] = 824
    del ev['arms']['ordinary_dropout']
    with pytest.raises(ValueError): r.estimate_from_reviewed_smoke(ev, ledger)

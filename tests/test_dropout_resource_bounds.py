import copy
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_resource_bounds as b
from campaigns.elva_20261127 import budget_v2


def fixture():
    evidence = {
        'kind': 'reviewed_real_dropout_resource_smoke',
        'source_binding_verified': True, 'artifact_audit_passed': True,
        'smoke_weights_reused': False, 'review_sha256': 'a' * 64,
        'smoke_artifact_sha256': 'b' * 64,
        'resources': {'gpu': 'A10G', 'cpu_max': 4, 'ram_max_mib': 16384, 'retries': 0},
        'counts': {'train': 204, 'validation': 36, 'unopened_test': 60,
                   'validation_slices': 824, 'test_pixels_loaded': 0,
                   'batch_size': 16, 'input_shape': [1, 256, 256]},
        'arms': {arm: {'measured_updates': 8,
                       **{stage: 1. for stage in b.arithmetic.REQUIRED_STAGES}}
                 for arm in b.arithmetic.ARMS},
        **{stage: 1. for stage in b.arithmetic.GLOBAL_STAGES if stage != 'private_logging_seconds'},
        'peak_ram_mib': 5000., 'projected_output_bytes': 1e9, 'cloud_free_bytes': 30e9,
        'private_logging_bound': {
            'kind': 'enforced_unix_wall_deadlines_not_measured_upload_time',
            'source_sha256': b.p.file_sha256(Path(b.limits.__file__)),
            'init_seconds': 180, 'epoch_log_seconds': 30, 'epoch_log_calls_per_arm': 13,
            'finish_seconds': 900, 'failure_cleanup_seconds': 60, 'arms': 2,
            'pair_allowance_seconds': 3060,
        },
    }
    ledger = budget_v2.amendment({'entries': [{'estimated_usd': 30.}],
        'reservations': [], 'estimated_spent_usd': 30., 'reserved_usd': 0.,
        'remaining_operating_usd': 10.}, 'c' * 64)
    return evidence, ledger


def test_honest_network_bound_not_measured_and_no_mutation():
    evidence, ledger = fixture()
    snapshot = copy.deepcopy((evidence, ledger))
    result = b.estimate_with_logging_deadlines(evidence, ledger)
    assert result['private_logging_was_measured'] is False
    assert result['launch_approval'] is False
    assert result['buffer_used_usd'] == 0
    assert 'measured_extrapolation_seconds' not in result
    assert 'private_logging_seconds' not in result['components_seconds']
    assert result['compute_io_plus_network_allowance_seconds'] == (
        result['measured_compute_io_extrapolation_seconds'] + 3060)
    assert (evidence, ledger) == snapshot


@pytest.mark.parametrize('field,value', [
    ('kind', 'measured'), ('source_sha256', '0' * 64),
    ('finish_seconds', 60), ('epoch_log_calls_per_arm', 12),
    ('pair_allowance_seconds', 3000), ('arms', 1),
])
def test_wrong_logging_bound(field, value):
    evidence, ledger = fixture()
    evidence['private_logging_bound'][field] = value
    with pytest.raises(ValueError):
        b.estimate_with_logging_deadlines(evidence, ledger)


def test_no_fake_measured_upload_field():
    evidence, ledger = fixture()
    evidence['private_logging_seconds'] = 1
    with pytest.raises(ValueError, match='mislabel'):
        b.estimate_with_logging_deadlines(evidence, ledger)


def test_synthetic_smoke_still_rejected():
    evidence, ledger = fixture()
    evidence['kind'] = 'dropout_resource_kernels_measured_not_reviewed'
    with pytest.raises(ValueError, match='Real-data'):
        b.estimate_with_logging_deadlines(evidence, ledger)


def test_explicit_shortfall_under_current_budget():
    evidence, ledger = fixture()
    ledger['entries'].append({'estimated_usd': 54.})
    budget_v2.refresh(ledger)
    result = b.estimate_with_logging_deadlines(evidence, ledger)
    assert result['remaining_operating_usd'] == 6
    assert result['fits_operating_cap'] is False
    assert result['operating_shortfall_usd'] > 0
    assert result['buffer_used_usd'] == 0

"""Independent worker orchestration regressions, exclusively synthetic/offline.

The real tiny-loop output is used to check the auditor-to-worker field schema.
Changing an in-memory fixture's counters does NOT provide production evidence.
No production data, cloud call, logger, or ledger mutation occurs here.
"""
import copy
import json
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_production_worker as w
from campaigns.elva_20261127 import dropout_pipeline as pipe
from tests.test_dropout_pipeline_supervisor import fixture
from tests.test_dropout_production_worker import harness, fake_pipeline_return


def schema_packet(study):
    result = fake_pipeline_return(study)
    result['audit']['execution'] = w.runner.EXECUTION
    result['network'] = {'pipeline_module_opens_sockets': False,
                         'injected_sink_may_network': True}
    for row in result['audit']['arm_results'].values():
        for phase in row['phases'].values():
            phase.pop('n_patients', None)
            phase.pop('n_slices', None)
            phase.update(volumes=36, montages=824,
                         dropout_active_during_eval=False)
    return result


def test_real_tiny_auditor_field_schema_is_accepted(fixture, tmp_path, monkeypatch):
    study = tmp_path / 'tiny_study'
    result = pipe.run_dropout_pipeline(study, **fixture)
    assert result['fixture_mode'] == 'synthetic'
    packet = copy.deepcopy(result)
    packet['fixture_mode'] = packet['audit']['fixture_mode'] = 'production'
    packet['network']['injected_sink_may_network'] = True
    for row in packet['audit']['arm_results'].values():
        assert row['streams']['checked_batches'] == 4
        row['streams']['checked_batches'] = 3492
        row['streams']['checked_mask_batches'] = 3492
        for phase in row['phases'].values():
            assert phase['volumes'] == 1 and phase['montages'] == 2
            assert 'n_patients' not in phase and 'n_slices' not in phase
            phase['volumes'], phase['montages'] = 36, 824
    monkeypatch.setattr(w, 'STUDY', study)
    w.assert_pipeline_complete(json.loads(json.dumps(packet)), packet)


@pytest.mark.parametrize('mutation', [
    'one_volume', 'missing_montage', 'extra_volume', 'mask_batches',
    'active_eval_dropout', 'status', 'study_root', 'audit_execution',
])
def test_worker_requires_exact_production_coverage(tmp_path, monkeypatch, mutation):
    study = tmp_path / 'study'
    monkeypatch.setattr(w, 'STUDY', study)
    packet = schema_packet(study)
    row = packet['audit']['arm_results']['control']
    if mutation == 'one_volume':
        row['phases']['best']['volumes'] = 1
    elif mutation == 'missing_montage':
        row['phases']['final']['montages'] = 823
    elif mutation == 'extra_volume':
        row['phases']['best']['volumes'] = 37
    elif mutation == 'mask_batches':
        row['streams']['checked_mask_batches'] = 8
    elif mutation == 'active_eval_dropout':
        row['phases']['final']['dropout_active_during_eval'] = True
    elif mutation == 'status':
        packet['status'] = 'partial'
    elif mutation == 'study_root':
        packet['study_root'] = str(tmp_path / 'other')
    elif mutation == 'audit_execution':
        packet['audit']['execution'] = 'different_experiment'
    with pytest.raises((ValueError, RuntimeError)):
        w.assert_pipeline_complete(json.loads(json.dumps(packet)), packet)


@pytest.mark.parametrize('kind', ['file', 'directory', 'dangling'])
def test_full_inventory_cannot_silently_omit_symlinks(tmp_path, kind):
    root = tmp_path / 'artifacts'; root.mkdir()
    (root / 'ordinary.json').write_text('{}')
    target = tmp_path / 'target'
    if kind == 'file':
        target.write_text('outside artifact')
    elif kind == 'directory':
        target.mkdir(); (target / 'data').write_text('outside artifact')
    (root / 'alias').symlink_to(target, target_is_directory=kind == 'directory')
    with pytest.raises((ValueError, RuntimeError)):
        w.inventory_tree(root)


def test_reservation_identity_cannot_change_during_pipeline(harness, monkeypatch):
    ledger_path = harness['own_vol'] / w.LEDGER_RELATIVE
    def changed(study, **kwargs):
        result = schema_packet(study)
        (Path(study) / pipe.COMPLETE_NAME).write_text(json.dumps(result))
        ledger = json.loads(ledger_path.read_text())
        ledger['reservations'][0]['reservation_identity'] = 'changed-mid-run'
        ledger_path.write_text(json.dumps(ledger))
        return result
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', changed)
    with pytest.raises((ValueError, RuntimeError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert not (harness['own'] / w.COMPLETE_NAME).exists()


def test_worker_network_metadata_describes_default_sink(harness, monkeypatch):
    def result(study, **kwargs):
        packet = schema_packet(study)
        (Path(study) / pipe.COMPLETE_NAME).write_text(json.dumps(packet))
        return packet
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', result)
    pending = w.worker(w.FIXED_REVIEW, harness['expected'])
    assert pending.get('network') is not False, 'Default private sink performs network I/O'
    assert pending['supervisor_acceptance'] is False


def test_dangling_failure_marker_after_pipeline_refused(harness, monkeypatch):
    def result(study, **kwargs):
        packet = schema_packet(study)
        (Path(study) / pipe.COMPLETE_NAME).write_text(json.dumps(packet))
        (harness['own'] / w.FAILED_NAME).symlink_to(harness['own'] / 'missing')
        return packet
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', result)
    with pytest.raises((ValueError, RuntimeError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert not (harness['own'] / w.COMPLETE_NAME).exists()

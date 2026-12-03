"""V2 worker integration, failure and namespace regressions. Synthetic only."""
import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_production_worker_v2 as w
from tests.test_dropout_production_worker_v2 import harness, fake_pipeline_return
from tests.test_dropout_runtime_gate_v2 import fixed
from tests.test_dropout_v2_pipeline_binding import production, source_manifest


def assert_no_authoritative_pending():
    if (w.OWN / w.COMPLETE_NAME).exists():
        failure = json.loads((w.OWN / w.FAILED_NAME).read_text())
        invalid = failure['pending_invalidation']
        assert invalid['pending_invalidated'] is True
        assert invalid['candidate_authoritative'] is False
        assert failure['successful_worker_return'] is False


@pytest.mark.parametrize('hook', ['peak', 'pending_write', 'final_close'])
@pytest.mark.parametrize('mutation', ['change', 'add', 'remove'])
def test_inventory_artifact_drift_cannot_leave_pending(harness, monkeypatch, hook, mutation):
    artifact = w.RESULTS / 'small_synthetic_artifact.json'
    original_pipeline = w.pipe.run_production_pipeline
    def pipeline(*a, **k):
        result = original_pipeline(*a, **k)
        artifact.write_text('{"original": true}')
        return result
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    def mutate():
        if mutation == 'change': artifact.write_text('{"changed": true}')
        elif mutation == 'add': (w.RESULTS / 'unreviewed_late.json').write_text('{}')
        else: artifact.unlink()
    if hook == 'peak':
        def peak():
            mutate()
            return 1024
        monkeypatch.setattr(w, 'peak_rss_bytes', peak)
    elif hook == 'pending_write':
        original = w._owned_json
        def write(owner, name, payload):
            original(owner, name, payload)
            if name == w.COMPLETE_NAME:
                mutate()
        monkeypatch.setattr(w, '_owned_json', write)
    else:
        real_close, fired = w.gate._close_all, []
        def close(fds, primary):
            hit = bool(fds) and primary is None and (w.OWN / w.COMPLETE_NAME).exists()
            if hit:
                hit = os.fstat(fds[-1]).st_ino == w.OWN.stat().st_ino
            result = real_close(fds, primary)
            if hit and not fired:
                fired.append(True)
                mutate()
            return result
        monkeypatch.setattr(w.gate, '_close_all', close)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert_no_authoritative_pending()


@pytest.mark.parametrize('kind', ['started', 'owner'])
def test_setup_namespace_change_refuses_before_pipeline(harness, monkeypatch, kind):
    def changed():
        if kind == 'started':
            path = w.OWN / w.STARTED_NAME
            path.rename(w.OWN / 'old_started.json')
            path.write_text('{"foreign": true}')
        else:
            w.OWN.rename(w.OWN.with_name('old_own'))
            w.OWN.mkdir()
    monkeypatch.setattr(w.env, 'require_pinned_remote_cpu', changed)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert harness['calls']['pipeline'] == 0
    if kind == 'owner':
        assert list(w.OWN.iterdir()) == []


@pytest.mark.parametrize('mutation', [
    'one_volume', 'missing_montage', 'extra_volume', 'mask_batches',
    'active_eval_dropout', 'status', 'study_root', 'audit_execution',
    'results_nested', 'synthetic', 'network', 'optimizer',
])
def test_exact_production_coverage_and_layout(harness, monkeypatch, mutation):
    def pipeline(study, **kwargs):
        packet = fake_pipeline_return(study)
        row = packet['audit']['arm_results']['control']
        if mutation == 'one_volume': row['phases']['best']['volumes'] = 1
        elif mutation == 'missing_montage': row['phases']['final']['montages'] = 823
        elif mutation == 'extra_volume': row['phases']['best']['volumes'] = 37
        elif mutation == 'mask_batches': row['streams']['checked_mask_batches'] = 8
        elif mutation == 'active_eval_dropout': row['phases']['final']['dropout_active_during_eval'] = True
        elif mutation == 'status': packet['status'] = 'partial'
        elif mutation == 'study_root': packet['study_root'] = str(w.OWN / 'other')
        elif mutation == 'audit_execution': packet['audit']['execution'] = 'ordinary_dropout_v1'
        elif mutation == 'results_nested': packet['results_root'] = str(w.STUDY / 'results')
        elif mutation == 'synthetic': packet['fixture_mode'] = 'synthetic'
        elif mutation == 'network': packet['network']['injected_sink_may_network'] = False
        elif mutation == 'optimizer': packet['audit']['optimizer_updates_performed_by_auditor'] = 1
        (w.STUDY / w.pipe.COMPLETE_NAME).write_text(json.dumps(packet))
        return packet
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    with pytest.raises((ValueError, RuntimeError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert not (w.OWN / w.COMPLETE_NAME).exists()


@pytest.mark.parametrize('name', ['runtime_gate', 'results'])
@pytest.mark.parametrize('kind', ['directory', 'file', 'symlink'])
def test_all_sibling_identities_must_be_absent(harness, name, kind):
    path = w.OWN / name
    if kind == 'directory': path.mkdir()
    elif kind == 'file': path.write_text('foreign')
    else: path.symlink_to(w.OWN / 'missing')
    before = sorted(x.name for x in w.OWN.iterdir())
    with pytest.raises(ValueError):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert sorted(x.name for x in w.OWN.iterdir()) == before
    assert harness['calls']['pipeline'] == 0


@pytest.mark.parametrize('field', ['entries', 'reservations', 'authorization_amendments'])
def test_entire_ledger_unchanged_not_only_open_row(harness, monkeypatch, field):
    real = w.pipe.run_production_pipeline
    def pipeline(*a, **k):
        result = real(*a, **k)
        path = harness['own_vol'] / w.LEDGER_RELATIVE
        ledger = json.loads(path.read_text())
        ledger[field][0]['changed'] = True
        path.write_text(json.dumps(ledger))
        return result
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    with pytest.raises((ValueError, RuntimeError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert not (w.OWN / w.COMPLETE_NAME).exists()


@pytest.mark.parametrize('kind', ['file', 'directory', 'dangling'])
def test_inventory_refuses_all_aliases(tmp_path, kind):
    root = tmp_path / 'root'
    root.mkdir()
    target = tmp_path / 'outside'
    if kind == 'file': target.write_text('outside')
    elif kind == 'directory': target.mkdir()
    (root / 'alias').symlink_to(target, target_is_directory=kind == 'directory')
    with pytest.raises((ValueError, OSError)):
        w.inventory_tree(root)


def test_full29_passed_once_and_no_gate_called_separately(harness, monkeypatch):
    def forbidden():
        raise AssertionError('worker must not measure or consume outside pipeline')
    monkeypatch.setattr(w.gate, 'prepare_production_data_v2', forbidden)
    pending = w.worker(w.FIXED_REVIEW, harness['expected'])
    assert harness['calls']['pipeline'] == 1
    assert len(pending['packaging_source_files']) == 29
    assert pending['packaging_source_files'] == harness['review']['packaging_source_files']
    assert pending['ledger_writes'] is False
    assert pending['supervisor_acceptance'] is False
    assert pending['network']['default_production_sink_may_network'] is True


def test_dangling_failure_after_pipeline_refused(harness, monkeypatch):
    real = w.pipe.run_production_pipeline
    def pipeline(*a, **k):
        result = real(*a, **k)
        (w.OWN / w.FAILED_NAME).symlink_to(w.OWN / 'missing')
        return result
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    with pytest.raises(ValueError):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert not (w.OWN / w.COMPLETE_NAME).exists()


def test_owned_pending_cleanup_failure_is_invalidated(harness, monkeypatch):
    real_close = w.gate._close_all
    fired = []
    def close(fds, primary):
        # The held OWN descriptor is the last descriptor at final owner close.
        target = bool(fds) and primary is None and (w.OWN / w.COMPLETE_NAME).exists()
        if target:
            try:
                item = os.fstat(fds[-1])
                target = [item.st_dev, item.st_ino] == list((w.OWN.stat().st_dev, w.OWN.stat().st_ino))
            except OSError: target = False
        result = real_close(fds, primary)
        if target and not fired:
            fired.append(True)
            return OSError('OWNER_CLOSE_FAILURE')
        return result
    monkeypatch.setattr(w.gate, '_close_all', close)
    with pytest.raises(OSError, match='OWNER_CLOSE_FAILURE'):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert fired
    assert_no_authoritative_pending()
    invalid = json.loads((w.OWN / w.FAILED_NAME).read_text())['pending_invalidation']
    raw = (w.OWN / w.COMPLETE_NAME).read_bytes()
    assert invalid['original_owned_write']['write_sha256'] == hashlib.sha256(raw).hexdigest()
    assert invalid['original_owned_write']['bytes_written'] == len(raw)
    assert invalid['original_owned_write']['persisted_readback_verified'] is True


def test_primary_pipeline_and_secondary_cleanup_errors_preserved(harness, monkeypatch):
    real_close = w.gate._close_all
    def close(fds, primary):
        result = real_close(fds, primary)
        if primary is not None:
            primary.add_note('INJECTED_SECONDARY_CLOSE')
        return result
    def pipeline(*a, **k): raise RuntimeError('PRIMARY_PIPELINE')
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    monkeypatch.setattr(w.gate, '_close_all', close)
    with pytest.raises(RuntimeError, match='PRIMARY_PIPELINE') as caught:
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert any('INJECTED_SECONDARY_CLOSE' in n for n in caught.value.__notes__)
    assert (w.OWN / w.FAILED_NAME).is_file()


def test_foreign_pending_inode_never_moved_or_overwritten(harness, monkeypatch):
    owner = w._open_owner(w.OWN)
    try:
        w._owned_json(owner, w.COMPLETE_NAME, {'owned': True})
        path = w.OWN / w.COMPLETE_NAME
        path.rename(w.OWN / 'saved_owned.json')
        path.write_text('foreign')
        def forbidden(*args, **kwargs):
            raise AssertionError('No rename/unlink permitted in failure invalidation')
        monkeypatch.setattr(w.os, 'rename', forbidden)
        monkeypatch.setattr(w.os, 'unlink', forbidden)
        w._write_failure(owner, {'error': 'forced'})
        assert path.read_text() == 'foreign'
        invalid = json.loads((w.OWN / w.FAILED_NAME).read_text())['pending_invalidation']
        saved = w.OWN / 'saved_owned.json'
        assert invalid['original_owned_write']['file_identity'] == [saved.stat().st_dev, saved.stat().st_ino]
        assert invalid['original_owned_write']['write_sha256'] == hashlib.sha256(saved.read_bytes()).hexdigest()
        assert invalid['candidate_moved_or_deleted'] is False
        assert not list(w.OWN.glob('PRODUCTION_COMPLETE_PENDING_SUPERVISOR_rejected_*.json'))
    finally:
        w.gate._close_all(owner['fds'], None)


@pytest.mark.parametrize('phase', ['before', 'pipeline'])
@pytest.mark.parametrize('kind', ['regular', 'dangling'])
@pytest.mark.parametrize('name', ['FAILED_attempt_retained.json', 'PRODUCTION_INVALIDATED_old.json',
                                  'PIPELINE_FAILED_attempt_old.json'])
def test_unique_failure_record_cannot_coexist_with_success(harness, monkeypatch, phase, kind, name):
    path = w.OWN / name
    def plant():
        if kind == 'regular': path.write_text('{"pending_invalidation": true}')
        else: path.symlink_to(w.OWN / 'missing_failure')
    if phase == 'before': plant()
    else:
        original = w.pipe.run_production_pipeline
        def pipeline(*a, **k):
            result = original(*a, **k)
            plant()
            return result
        monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        w.worker(w.FIXED_REVIEW, harness['expected'])
    if phase == 'before': assert harness['calls']['pipeline'] == 0
    assert not (w.OWN / w.COMPLETE_NAME).exists()
    assert path.exists() or path.is_symlink()


@pytest.mark.parametrize('mutation', ['none', 'saved_bytes', 'receipt_hash', 'packet', 'owner'])
def test_actual_saved_gate_to_worker_bridge(production, monkeypatch, mutation):
    # Actual accepted gate, original strict guard and saved typed evidence with
    # inert measurement/consumer fixture. No pixels/model/optimizer/provider.
    monkeypatch.setattr(w, 'OWN', w.pipe.EXECUTION_ROOT)
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(w.contract, 'SOURCE', repo)
    owner = w._open_owner(w.OWN)
    try:
        sources = source_manifest()
        handoff = w.gate.prepare_production_data_v2()
        runtime = w.pipe._validated_gate_binding(handoff, w.gate._sources())
        complete = {'runtime_gate': runtime,
                    'execution_directory_identity': owner['names'][-1][1]}
        if mutation == 'saved_bytes':
            (w.gate.EVIDENCE_ROOT / w.gate.evidence.REPORT).write_text('{}')
        elif mutation == 'receipt_hash': runtime['receipt']['sha256'] = '0' * 64
        elif mutation == 'packet': runtime['packet']['source_sha256']['fibroid'] = '0' * 64
        elif mutation == 'owner': complete['execution_directory_identity'] = [0, 0]
        if mutation == 'none': w._runtime_complete(complete, sources, owner)
        else:
            with pytest.raises((ValueError, RuntimeError, OSError)):
                w._runtime_complete(complete, sources, owner)
        assert production['calls'] == ['measure', 'guard', 'consumer']
    finally:
        w.gate._close_all(owner['fds'], None)


def test_partial_failure_persistence_preserves_candidate_and_uncertainty(harness, monkeypatch):
    original_write = w._owned_json
    original_pipeline = w.pipe.run_production_pipeline
    def pipeline(*a, **k):
        result = original_pipeline(*a, **k)
        (w.RESULTS / 'artifact').write_text('original')
        return result
    def write(owner, name, payload):
        if name == w.FAILED_NAME:
            raise OSError('CANONICAL_FAILURE_RECORD_IO')
        result = original_write(owner, name, payload)
        if name == w.COMPLETE_NAME:
            (w.RESULTS / 'artifact').write_text('mutated')
        return result
    monkeypatch.setattr(w.pipe, 'run_production_pipeline', pipeline)
    monkeypatch.setattr(w, '_owned_json', write)
    with pytest.raises(ValueError) as caught:
        w.worker(w.FIXED_REVIEW, harness['expected'])
    assert 'CANONICAL_FAILURE_RECORD_IO' in caught.value.worker_failure_record_error
    assert not (w.OWN / w.FAILED_NAME).exists()
    attempts = list(w.OWN.glob('FAILED_attempt_*.json'))
    assert len(attempts) == 1
    invalid = json.loads(attempts[0].read_text())['pending_invalidation']
    assert invalid['pending_invalidated'] is True
    assert invalid['original_owned_write']['write_sha256'] == hashlib.sha256(
        (w.OWN / w.COMPLETE_NAME).read_bytes()).hexdigest()


def test_owned_record_is_exclusive_and_readback_checked(harness, monkeypatch):
    owner = w._open_owner(w.OWN)
    path = w.OWN / 'TEST_RECORD.json'
    try:
        w._owned_json(owner, path.name, {'value': 1})
        raw = path.read_bytes()
        with pytest.raises(FileExistsError):
            w._owned_json(owner, path.name, {'value': 2})
        assert path.read_bytes() == raw
        original_read = w.os.read
        def read(fd, count):
            result = original_read(fd, count)
            return b'corrupted' if result else result
        monkeypatch.setattr(w.os, 'read', read)
        with pytest.raises(ValueError, match='readback'):
            w._owned_json(owner, 'BAD_READBACK.json', {'value': 3})
        assert owner['created']['BAD_READBACK.json']['persisted_readback_verified'] is False
    finally:
        w.gate._close_all(owner['fds'], None)

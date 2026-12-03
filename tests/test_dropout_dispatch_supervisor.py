"""Main independent durable-dispatch checks. Synthetic, no live provider/MRI."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_dispatch_integration as d
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from tests.test_dropout_dispatch_integration import _dispatch_kwargs
from tests.test_dropout_provider_transport import InertStagedWrapperLoader
from tests.test_launch_dropout import fitting_ledger


@pytest.fixture(autouse=True)
def restore_modules():
    names = ('modal', tr.WRAPPER_MODULE)
    old = {n: sys.modules.pop(n, None) for n in names}
    yield
    for n in names:
        sys.modules.pop(n, None)
        if old[n] is not None:
            sys.modules[n] = old[n]


def sink_fixture(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    attempt = sub.create_attempt_identity(
        output_dir=out, review_sha256='a' * 64, archive_sha256='b' * 64,
        host_module_digest='c' * 64,
        observation_provenance='synthetic_test_fixture',
        host_evidence={'synthetic': 'fixed-host-evidence'})
    sink = d.FilesystemReceiptSink(
        attempt_path=attempt['attempt_path'], events_path=attempt['events_path'],
        expected_attempt_id=attempt['record']['attempt_id'],
        expected_review_sha256='a' * 64, expected_archive_sha256='b' * 64,
        expected_host_module_sha256='c' * 64)
    return sink, attempt


def app_receipt(sink, app='ap-firstSynthetic'):
    return sink.persist_app_id(attempt_id=sink.expected_attempt_id,
                               app_id=app, record_snapshot={})


def both_receipt(sink, app='ap-firstSynthetic', call='fc-firstSynthetic'):
    return sink.persist_submission_ids(
        attempt_id=sink.expected_attempt_id, app_id=app,
        function_call_id=call, record_snapshot={})


def test_real_composition_disk_order_before_spawn_and_exit(tmp_path):
    observations = []

    class InspectLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            spawn = wrapper.experiment.spawn
            run = wrapper.app.run

            def checked_spawn(*args, **kwargs):
                record = json.loads((out / sub.ATTEMPT_NAME).read_text())
                events = [json.loads(x) for x in (out / sub.ATTEMPT_EVENTS_NAME).read_text().splitlines()]
                assert record['raw_returned_app_id'] == wrapper.app.app_id
                assert any(e['event'] == 'filesystem_app_id_receipt' and e['attempt_id'] == record['attempt_id'] for e in events)
                observations.append('disk_app_before_spawn')
                return spawn(*args, **kwargs)

            @contextmanager
            def checked_run(**kwargs):
                with run(**kwargs) as entered:
                    yield entered
                    record = json.loads((out / sub.ATTEMPT_NAME).read_text())
                    assert record['app_id'] == wrapper.app.app_id
                    assert record['function_call_id']
                    observations.append('disk_both_before_exit')
            wrapper.experiment.spawn = checked_spawn
            wrapper.app.run = checked_run
            return wrapper

    loader = InspectLoader(tmp_path / 'unused')
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger(), loader=loader)
    ledger_before = json.dumps(kw['ledger'], sort_keys=True)
    result = d.run_durable_host_dispatch(**kw)
    assert observations == ['disk_app_before_spawn', 'disk_both_before_exit']
    assert result['synthetic'] and not result['training_claimed']
    assert json.dumps(kw['ledger'], sort_keys=True) == ledger_before


def test_app_receipt_cannot_replace_different_prior_app(tmp_path):
    sink, a = sink_fixture(tmp_path)
    app_receipt(sink)
    prior = Path(a['attempt_path']).read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        app_receipt(sink, 'ap-differentSynthetic')
    assert Path(a['attempt_path']).read_bytes() == prior


def test_call_receipt_requires_existing_matching_app(tmp_path):
    sink, a = sink_fixture(tmp_path)
    prior = Path(a['attempt_path']).read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        both_receipt(sink)
    assert Path(a['attempt_path']).read_bytes() == prior


def test_call_receipt_rejects_conflicting_prior_app(tmp_path):
    sink, a = sink_fixture(tmp_path)
    app_receipt(sink)
    prior = Path(a['attempt_path']).read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        both_receipt(sink, app='ap-differentSynthetic')
    assert Path(a['attempt_path']).read_bytes() == prior


def test_call_receipt_cannot_replace_existing_call(tmp_path):
    sink, a = sink_fixture(tmp_path)
    app_receipt(sink)
    both_receipt(sink)
    prior = Path(a['attempt_path']).read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        both_receipt(sink, call='fc-differentSynthetic')
    assert Path(a['attempt_path']).read_bytes() == prior


def test_sink_cannot_append_to_foreign_event_file(tmp_path):
    sink, a = sink_fixture(tmp_path)
    foreign = tmp_path / 'foreign.jsonl'
    foreign.write_text('{"attempt_id":"foreign-owner","event":"prior"}\n')
    prior = foreign.read_bytes()
    sink.events_path = foreign
    with pytest.raises((ValueError, RuntimeError)):
        app_receipt(sink)
    assert foreign.read_bytes() == prior


def test_sink_rejects_mutated_host_evidence(tmp_path):
    sink, a = sink_fixture(tmp_path)
    p = Path(a['attempt_path'])
    record = json.loads(p.read_text())
    record['host_evidence'] = {'foreign': 'substituted'}
    p.write_text(json.dumps(record))
    prior = p.read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        app_receipt(sink)
    assert p.read_bytes() == prior


def test_readback_refuses_foreign_event_identity(tmp_path):
    sink, a = sink_fixture(tmp_path)
    app_receipt(sink)
    both_receipt(sink)
    events = Path(a['events_path'])
    records = [json.loads(x) for x in events.read_text().splitlines()]
    records[-1]['attempt_id'] = 'foreign-owner'
    events.write_text(''.join(json.dumps(x) + '\n' for x in records))
    with pytest.raises((ValueError, RuntimeError)):
        d.readback_dispatch_receipts(attempt_path=a['attempt_path'],
                                    events_path=events,
                                    expected_attempt_id=sink.expected_attempt_id)


def test_event_failure_keeps_successful_id_write(tmp_path, monkeypatch):
    sink, a = sink_fixture(tmp_path)
    app_receipt(sink)
    def fail_event(*args, **kwargs):
        raise OSError('SYNTHETIC_EVENT_APPEND_FAILED')
    monkeypatch.setattr(sub, 'append_event', fail_event)
    with pytest.raises(OSError, match='SYNTHETIC_EVENT'):
        both_receipt(sink)
    record = json.loads(Path(a['attempt_path']).read_text())
    assert record['app_id'] == 'ap-firstSynthetic'
    assert record['function_call_id'] == 'fc-firstSynthetic'


def test_dispatch_rejects_memory_subclass_before_attempt(tmp_path):
    class PretendDisk(tr.MemoryReceiptSink):
        pass
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger())
    kw['receipt_sink'] = PretendDisk()
    with pytest.raises((ValueError, TypeError), match='[Ff]ilesystem|[Mm]emory|[Rr]eceipt|[Ss]ink'):
        d.run_durable_host_dispatch(**kw)
    assert not (out / sub.ATTEMPT_NAME).exists()
    assert kw['loader'].calls == []


def test_six_file_review_requires_actual_junit_evidence(tmp_path):
    from tests.test_dropout_dispatch_integration import write_host_dispatch_six_evidence
    evidence = write_host_dispatch_six_evidence(tmp_path / 'six')
    note = json.loads(evidence['host_dispatch_review_path'].read_text())
    for key in list(note):
        if 'junit' in key or 'tests_passed' in key or 'test_report' in key:
            del note[key]
    evidence['host_dispatch_review_path'].write_text(json.dumps(note))
    with pytest.raises((ValueError, TypeError)):
        d.verify_host_dispatch_six_file_evidence(**evidence)


@pytest.mark.parametrize('mode', ['spawn_and_exit', 'exit', 'final_readback'])
def test_failure_is_durable_uncertain_with_ids_and_original_cause(tmp_path, monkeypatch, mode):
    loader = InertStagedWrapperLoader(
        tmp_path / 'unused', fail_spawn=(mode == 'spawn_and_exit'),
        fail_exit=(mode in ('spawn_and_exit', 'exit')))
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger(), loader=loader)
    if mode == 'final_readback':
        def fail_readback(**kwargs):
            raise OSError('SYNTHETIC_FINAL_READBACK_FAIL')
        monkeypatch.setattr(d, 'readback_dispatch_receipts', fail_readback)
    with pytest.raises(Exception) as caught:
        d.run_durable_host_dispatch(**kw)
    raw = (out / sub.ATTEMPT_NAME).read_text()
    record = json.loads(raw)
    events_raw = (out / sub.ATTEMPT_EVENTS_NAME).read_text()
    assert record['status'] == 'uncertain_pending_reconciliation'
    assert record['raw_returned_app_id'] == loader.app_id
    if mode != 'spawn_and_exit':
        assert record['raw_returned_function_call_id'] == loader.call_id
    assert 'SYNTHETIC_' in raw + events_raw
    assert getattr(caught.value, 'observed_ids', {}).get('app_id') == loader.app_id
    if mode == 'spawn_and_exit':
        assert 'SYNTHETIC_SPAWN_FAIL' in raw + events_raw
        assert 'SYNTHETIC_CONTEXT_EXIT_FAIL' in raw + events_raw
    count = len(loader.calls)
    sys.modules.pop('modal', None)
    sys.modules.pop(tr.WRAPPER_MODULE, None)
    with pytest.raises((ValueError, FileExistsError)):
        d.run_durable_host_dispatch(**kw)
    assert len(loader.calls) == count


@pytest.mark.parametrize('body,tests,skipped', [
    ('<testcase name="x"><failure>actual failure</failure></testcase>', 1, 0),
    ('<testcase name="x"><skipped/></testcase>', 1, 0),
    ('', 3, 0),
    ('<testcase name="x"/>', 3, 0),
])
def test_host_junit_inspects_actual_cases_not_only_suite_totals(tmp_path, body, tests, skipped):
    report = tmp_path / 'bad.xml'
    report.write_text(f'<testsuites><testsuite tests="{tests}" failures="0" errors="0" skipped="{skipped}">{body}</testsuite></testsuites>')
    with pytest.raises((ValueError, RuntimeError)):
        d.inspect_host_dispatch_junit(report)


def test_sink_rejects_missing_initial_event_file(tmp_path):
    sink, a = sink_fixture(tmp_path)
    events = Path(a['events_path'])
    events.rename(events.with_suffix('.preserved'))
    prior = Path(a['attempt_path']).read_bytes()
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        app_receipt(sink)
    assert Path(a['attempt_path']).read_bytes() == prior


def test_sink_rejects_events_alias_even_when_target_is_same(tmp_path):
    sink, a = sink_fixture(tmp_path)
    alias = tmp_path / 'alias.jsonl'
    alias.symlink_to(a['events_path'])
    sink.events_path = alias
    prior = Path(a['attempt_path']).read_bytes()
    with pytest.raises((ValueError, RuntimeError)):
        app_receipt(sink)
    assert Path(a['attempt_path']).read_bytes() == prior


@pytest.mark.parametrize('field', ['review_sha256', 'immutable_archive_sha256', 'job'])
def test_final_readback_revalidates_immutable_attempt_fields(tmp_path, field):
    class ExitMutatingLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            run = wrapper.app.run
            @contextmanager
            def mutating_run(**kwargs):
                with run(**kwargs) as entered:
                    yield entered
                    path = out / sub.ATTEMPT_NAME
                    record = json.loads(path.read_text())
                    record[field] = 'unreviewed-substitution'
                    path.write_text(json.dumps(record))
            wrapper.app.run = mutating_run
            return wrapper
    loader = ExitMutatingLoader(tmp_path / 'unused')
    kw, _, _, out = _dispatch_kwargs(tmp_path, ledger=fitting_ledger(), loader=loader)
    with pytest.raises((ValueError, RuntimeError)):
        d.run_durable_host_dispatch(**kw)
    assert (out / tr.TRANSPORT_CLAIM_NAME).exists()


def test_readback_reconciles_every_receipt_not_only_first(tmp_path):
    sink, a = sink_fixture(tmp_path)
    app_receipt(sink)
    both_receipt(sink)
    sub.append_event(a['events_path'], {
        'event': 'filesystem_submission_ids_receipt',
        'attempt_id': sink.expected_attempt_id,
        'app_id': 'ap-firstSynthetic', 'function_call_id': 'fc-conflictingLater'})
    with pytest.raises((ValueError, RuntimeError)):
        d.readback_dispatch_receipts(attempt_path=a['attempt_path'],
                                    events_path=a['events_path'],
                                    expected_attempt_id=sink.expected_attempt_id)

"""Independent transport regressions; compact synthetic fixtures only."""
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from tests.test_dropout_provider_transport import _kwargs, InertStagedWrapperLoader
from tests.test_launch_dropout import fitting_ledger

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def restore_fake_modules():
    names = ['modal', tr.WRAPPER_MODULE]
    old = {k: sys.modules.get(k) for k in names}
    for key in names:
        sys.modules.pop(key, None)
    yield
    for key, value in old.items():
        sys.modules.pop(key, None)
        if value is not None:
            sys.modules[key] = value


def prepared(tmp_path, *, loader=None, sink=None):
    loader = loader or InertStagedWrapperLoader(tmp_path / 'stage')
    sink = sink or tr.MemoryReceiptSink()
    kw, attempt, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(), loader=loader, sink=sink)
    # Preserve exact frozen wrapper behavior: local source import requires these
    # two already-accepted metadata files. No MRI or provider traffic.
    for rel in ('campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json',
                'campaigns/elva_20261127/run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json'):
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(REPO / rel, target)
    return kw, attempt, loader, sink


def test_positive_real_wrapper_inert_transport(tmp_path):
    kw, _, loader, sink = prepared(tmp_path)
    result = tr.run_fixed_provider_transport(**kw)
    assert result['synthetic'] is True and result['paid_submission'] is False
    assert len(loader.calls) == 1 and len(sink.submission_receipts) == 1


def test_missing_actual_byte_evidence_never_calls_loader(tmp_path):
    kw, _, loader, _ = prepared(tmp_path)
    # Deliberately retain ONLY the original metadata-only API arguments. Future
    # full prelaunch-evidence parameters must not make this negative vacuous.
    original_keys = {'loader', 'receipt_sink', 'attempt_path', 'expected_attempt_id',
                     'review_json', 'expected_review_sha256', 'ledger', 'campaign_root',
                     'packaging_source_files', 'source_files', 'freshness',
                     'expected_wrapper_source_digest', 'expected_origin_root'}
    kw = {key: value for key, value in kw.items() if key in original_keys}
    with pytest.raises((ValueError, TypeError)):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []


def test_actual_scientific_source_drift_refused_before_loader(tmp_path):
    kw, _, loader, _ = prepared(tmp_path)
    source = Path(kw['expected_origin_root']) / 'campaigns/elva_20261127/dropout_runner.py'
    source.write_bytes(source.read_bytes() + b'\n# SYNTHETIC_LATE_DRIFT\n')
    with pytest.raises(ValueError):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []


def test_loader_root_cannot_substitute_unreviewed_fibroid_tree(tmp_path):
    kw, _, loader, _ = prepared(tmp_path)
    substitute = tmp_path / 'substitute_stage'
    shutil.copytree(kw['expected_origin_root'], substitute)
    source = substitute / 'fibroid' / 'paired_continuation.py'
    source.write_bytes(source.read_bytes() + b'\n# UNREVIEWED_SUBSTITUTE_FIBROID\n')
    kw['expected_origin_root'] = substitute
    with pytest.raises(ValueError):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []


def test_loaded_origin_must_equal_reviewed_wrapper_path(tmp_path):
    class NestedOriginLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            actual = Path(wrapper.__file__)
            copied = actual.parent / 'unreviewed_nested' / actual.name
            copied.parent.mkdir()
            copied.write_bytes(actual.read_bytes())
            wrapper.__file__ = str(copied)
            return wrapper
    loader = NestedOriginLoader(tmp_path / 'stage')
    kw, _, _, _ = prepared(tmp_path, loader=loader)
    with pytest.raises(ValueError):
        tr.run_fixed_provider_transport(**kw)
    assert loader.last_wrapper.app.run_calls == []


@pytest.mark.parametrize('field,value', [
    ('status', 'uncertain_pending_reconciliation'),
    ('raw_returned_app_id', 'ap-previousUnknownAttempt'),
    ('immutable_archive_sha256', '0' * 64),
    ('host_module_sha256', '0' * 64),
])
def test_attempt_history_and_bindings_refused_before_loader(tmp_path, field, value):
    kw, attempt, loader, _ = prepared(tmp_path)
    path = Path(attempt['attempt_path'])
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []


def test_real_second_call_refused_without_manually_editing_claim(tmp_path):
    kw, _, loader, _ = prepared(tmp_path)
    tr.run_fixed_provider_transport(**kw)
    calls = len(loader.calls)
    # Isolate the persistent no-repeat guard, not accepted prelaunch's unrelated
    # refusal of a previously loaded fake Modal module.
    sys.modules.pop('modal', None)
    with pytest.raises(ValueError):
        tr.run_fixed_provider_transport(**kw)
    assert len(loader.calls) == calls


def test_actual_staged_wrapper_resource_declarations(tmp_path):
    kw, _, loader, _ = prepared(tmp_path)
    tr.run_fixed_provider_transport(**kw)
    wrapper = loader.last_wrapper
    cfg = wrapper.experiment.kwargs
    assert wrapper.app.include_source is False
    assert cfg['gpu'] == 'A10G'
    assert cfg['cpu'] == (4, 4) and cfg['memory'] == (16384, 16384)
    assert cfg['timeout'] == 79740 and cfg['startup_timeout'] == 300
    assert cfg['retries'] == 0 and cfg['max_containers'] == 1
    assert cfg['include_source'] is False and cfg['scaledown_window'] == 2
    assert cfg['volumes']['/data'].name == 'umd-fibroid'
    assert cfg['volumes']['/data'].read_only is True
    assert cfg['volumes']['/runs'].name == 'umd-fibroid-elva-runs'
    assert cfg['secrets'] == [{'secret': 'wandb'}]
    assert cfg['image'].packages == ('torch==2.5.1', 'numpy==2.1.3', 'scipy==1.14.1',
                                     'wandb==0.19.8', 'tqdm==4.67.1', 'pillow==11.0.0')
    destinations = [dest for _, dest in cfg['image'].files]
    expected_python = {'/opt/elva/' + rel for rel in kw['packaging_source_files']}
    expected_python |= {'/opt/elva/fibroid/' + p.name for p in (REPO / 'fibroid').glob('*.py')}
    assert {dest for dest in destinations if dest.endswith('.py')} == expected_python
    assert len(destinations) == len(expected_python) + 2  # exact smoke metadata


def test_receipts_are_ordered_before_spawn_and_context_exit(tmp_path):
    order = []
    class OrderedSink(tr.MemoryReceiptSink):
        def persist_app_id(self, **kwargs):
            result = super().persist_app_id(**kwargs)
            order.append('app_receipt')
            return result
        def persist_submission_ids(self, **kwargs):
            result = super().persist_submission_ids(**kwargs)
            order.append('call_receipt')
            return result
    class OrderedLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            old_run, old_spawn = wrapper.app.run, wrapper.experiment.spawn
            @contextmanager
            def run(**context_kwargs):
                with old_run(**context_kwargs) as app:
                    order.append('enter')
                    try:
                        yield app
                    finally:
                        order.append('exit')
            def spawn(*args, **spawn_kwargs):
                order.append('spawn')
                return old_spawn(*args, **spawn_kwargs)
            wrapper.app.run, wrapper.experiment.spawn = run, spawn
            return wrapper
    kw, _, _, _ = prepared(tmp_path, loader=OrderedLoader(tmp_path / 'stage'), sink=OrderedSink())
    tr.run_fixed_provider_transport(**kw)
    assert order == ['enter', 'app_receipt', 'spawn', 'call_receipt', 'exit']


class EnterAssignedThenFailed(InertStagedWrapperLoader):
    def load(self, **kwargs):
        wrapper = super().load(**kwargs)
        @contextmanager
        def run(**context_kwargs):
            wrapper.app._app_id = 'ap-enterPartialIdentity'
            raise RuntimeError('SYNTHETIC_ENTER_AFTER_APP_ASSIGNED')
            yield wrapper.app
        wrapper.app.run = run
        return wrapper


def test_context_entry_partial_app_identity_retained(tmp_path):
    loader = EnterAssignedThenFailed(tmp_path / 'stage')
    kw, _, _, _ = prepared(tmp_path, loader=loader)
    with pytest.raises(RuntimeError, match='SYNTHETIC_ENTER_AFTER_APP_ASSIGNED') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert caught.value.observed_ids['app_id'] == 'ap-enterPartialIdentity'
    assert loader.last_wrapper.experiment.spawn_calls == []


def test_partial_entry_id_is_sent_to_receipt_sink(tmp_path):
    loader = EnterAssignedThenFailed(tmp_path / 'stage')
    sink = tr.MemoryReceiptSink(fail_on='app_id')
    kw, _, _, _ = prepared(tmp_path, loader=loader, sink=sink)
    with pytest.raises(RuntimeError, match='SYNTHETIC_ENTER_AFTER_APP_ASSIGNED') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert caught.value.observed_ids['app_id'] == 'ap-enterPartialIdentity'
    assert any('SYNTHETIC_APP_ID_RECEIPT_FAIL' in item
               for item in caught.value.secondary_failures)


def test_app_id_lookup_cannot_mask_original_entry_error(tmp_path):
    class BrokenLookupLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            fake_app = wrapper.app
            class AppProxy:
                name = fake_app.name
                @property
                def app_id(self):
                    raise RuntimeError('SYNTHETIC_LOOKUP_FAIL')
                @contextmanager
                def run(self, **context_kwargs):
                    raise RuntimeError('SYNTHETIC_ORIGINAL_ENTER_FAIL')
                    yield self
            wrapper.app = AppProxy()
            return wrapper
    kw, _, _, _ = prepared(tmp_path, loader=BrokenLookupLoader(tmp_path / 'stage'))
    with pytest.raises(RuntimeError, match='SYNTHETIC_ORIGINAL_ENTER_FAIL') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert any('SYNTHETIC_LOOKUP_FAIL' in item for item in caught.value.secondary_failures)


def test_run_factory_failure_retains_assigned_app_id(tmp_path):
    class FactoryFailureLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            def run(**context_kwargs):
                wrapper.app._app_id = 'ap-partialRunFactory'
                raise RuntimeError('SYNTHETIC_RUN_FACTORY_FAIL')
            wrapper.app.run = run
            return wrapper
    kw, _, _, _ = prepared(tmp_path, loader=FactoryFailureLoader(tmp_path / 'stage'))
    with pytest.raises(RuntimeError, match='SYNTHETIC_RUN_FACTORY_FAIL') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert caught.value.observed_ids['app_id'] == 'ap-partialRunFactory'


def test_oversized_spawn_error_is_bounded_and_original_is_preserved(tmp_path):
    class HugeSpawnLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            def spawn(*args, **spawn_kwargs):
                raise RuntimeError('SYNTHETIC_HUGE_SPAWN:' + 'x' * 100000)
            wrapper.experiment.spawn = spawn
            return wrapper
    kw, _, _, _ = prepared(tmp_path, loader=HugeSpawnLoader(tmp_path / 'stage'))
    with pytest.raises(RuntimeError) as caught:
        tr.run_fixed_provider_transport(**kw)
    assert len(str(caught.value)) < 4096
    assert caught.value.__cause__ is not None
    assert 'SYNTHETIC_HUGE_SPAWN' in str(caught.value.__cause__)


def test_spawn_exception_is_potential_dispatch_not_zero_attempts(tmp_path):
    loader = InertStagedWrapperLoader(tmp_path / 'stage', fail_spawn=True, fail_exit=True)
    kw, _, _, _ = prepared(tmp_path, loader=loader)
    with pytest.raises(RuntimeError, match='SYNTHETIC_SPAWN_FAIL') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert caught.value.observed_ids['spawn_calls'] == 1
    assert any('CONTEXT_EXIT_FAIL' in s for s in caught.value.secondary_failures)


def test_oversized_provider_error_diagnostic_bounded(tmp_path):
    class HugeErrorLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            raise RuntimeError('x' * 100000)
    kw, _, _, _ = prepared(tmp_path, loader=HugeErrorLoader(tmp_path / 'stage'))
    with pytest.raises(RuntimeError) as caught:
        tr.run_fixed_provider_transport(**kw)
    assert len(str(caught.value)) < 4096


class PublicSdkSurfaceLoader(InertStagedWrapperLoader):
    """Installed SDK has no public App.include_source/Function.kwargs fields."""
    def load(self, **kwargs):
        wrapper = super().load(**kwargs)
        del wrapper.app.include_source
        del wrapper.experiment.kwargs
        return wrapper


def test_transport_not_dependent_on_fake_only_sdk_attributes(tmp_path):
    loader = PublicSdkSurfaceLoader(tmp_path / 'stage')
    kw, _, _, _ = prepared(tmp_path, loader=loader)
    result = tr.run_fixed_provider_transport(**kw)
    assert result['synthetic'] is True


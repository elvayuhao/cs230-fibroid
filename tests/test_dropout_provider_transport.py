"""Offline inert-double tests for fixed provider transport control flow.

No real Modal SDK import/build/spawn, network, ledger mutation, or MRI.
Does not unlock Fake-only orchestrate_submission. Uses real submission `_bundle`
byte evidence (not metadata-only fake hash maps).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

from campaigns.elva_20261127 import budget_v2
from campaigns.elva_20261127 import budget_v3
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import launch_dropout as launch
from tests.test_dropout_submission import write_host_evidence
from tests.test_launch_dropout import (
    current_ledger,
    fitting_ledger,
    freshness_for,
    make_review,
    proposal,
    write_junit,
    write_source_review,
)


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'campaigns/elva_20261127/run_outputs'


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_smoke_paths():
    supervisor = OUT / 'dropout_smoke_v1_supervisor_review.json'
    complete = OUT / 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json'
    assert sha_file(supervisor) == c.SMOKE_SUPERVISOR_SHA
    assert sha_file(complete) == c.SMOKE_COMPLETE_SHA
    return supervisor, complete


def stage_actual20_checkout(root: Path, *, launcher='real'):
    """Transport-only checkout: actual exact20 source bytes (not comment stubs)."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for relative in pkg.packaging_candidate_rels():
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = REPO / relative
        if relative == pkg.LAUNCHER_REL and launcher == 'sentinel':
            dest.write_text('# packaging-only absent-launcher sentinel\n')
        elif relative == pkg.LAUNCHER_REL and launcher == 'absent':
            continue
        else:
            dest.write_bytes(src.read_bytes())
    shutil.copytree(
        REPO / 'fibroid', root / 'fibroid',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
        dirs_exist_ok=True)
    return root


def _transport_bundle(tmp_path, smoke_paths, *, ledger, tests=526):
    """Same mechanics as submission `_bundle`, but with actual20 checkout bytes."""
    checkout = stage_actual20_checkout(tmp_path / 'checkout')
    supervisor, complete = smoke_paths
    stage = tmp_path / 'stage'
    info = launch.create_isolated_stage(
        checkout_root=checkout, stage_root=stage,
        smoke_supervisor_path=supervisor, smoke_complete_path=complete,
        require_free_space=False)
    archive = tmp_path / 'a.tar.gz'
    arch = launch.build_immutable_archive(
        stage, archive, snapshot=info['snapshot'])
    junit = write_junit(tmp_path / 'full_tests.xml', tests=tests)
    junit_sha = sha_file(junit)
    source_review = write_source_review(
        tmp_path / 'source_review.json',
        source_files=info['source_files'],
        packaging=info['packaging_source_files'],
        tests=tests, junit_sha=junit_sha,
        archive_sha=arch['immutable_archive_sha256'])
    source_review_sha = sha_file(source_review)
    review = make_review(
        info['source_files'], info['packaging_source_files'],
        info['packaging_helper_sha256'],
        archive_sha=arch['immutable_archive_sha256'],
        tests_passed=tests, junit_sha=junit_sha,
        source_review_sha=source_review_sha)
    campaign = tmp_path / 'campaign'
    campaign.mkdir()
    apps = [{
        'app_id': launch.ACCEPTED_SMOKE_APP_ID,
        'state': 'stopped',
        'tasks': '0',
    }]
    freshness = freshness_for(
        apps=apps, campaign_root=campaign, source_root=stage, ledger=ledger)
    freshness['observation_provenance'] = 'synthetic_test_fixture'
    freshness['live_authority'] = False
    review_json = json.dumps(review, sort_keys=True, separators=(',', ':'))
    expected = hashlib.sha256(review_json.encode()).hexdigest()
    host = write_host_evidence(tmp_path / 'host_evidence')
    return dict(
        info=info, arch=arch, stage=stage, campaign=campaign, apps=apps,
        ledger=ledger, review=review, review_json=review_json,
        expected_review_sha256=expected, junit=junit, junit_sha=junit_sha,
        source_review=source_review, source_review_sha=source_review_sha,
        supervisor=supervisor, complete=complete, archive_path=archive,
        freshness=freshness, tests=tests, output_dir=tmp_path / 'out',
        host_review_path=host['host_review_path'],
        host_archive_path=host['host_archive_path'],
        host_tests_path=host['host_tests_path'],
    )


@pytest.fixture(autouse=True)
def restore_fake_modules():
    """Keep accepted prelaunch honest: no leaked fake/real modal between cases."""
    names = ['modal', tr.WRAPPER_MODULE]
    old = {key: sys.modules.get(key) for key in names}
    for key in names:
        sys.modules.pop(key, None)
    yield
    for key, value in old.items():
        sys.modules.pop(key, None)
        if value is not None:
            sys.modules[key] = value


class _FakeSecret:
    @staticmethod
    def from_name(name):
        return {'secret': name}


class _FakeVolume:
    def __init__(self, name):
        self.name = name
        self.read_only = False

    @classmethod
    def from_name(cls, name):
        return cls(name)

    def with_mount_options(self, read_only=False):
        self.read_only = read_only
        return self


class _FakeImage:
    def __init__(self):
        self.files = []
        self.packages = None

    @classmethod
    def debian_slim(cls, python_version='3.11'):
        return cls()

    def pip_install(self, *packages):
        self.packages = packages
        return self

    def env(self, mapping):
        return self

    def add_local_file(self, src, dest):
        self.files.append((str(src), str(dest)))
        return self


class _FakeFn:
    def __init__(self, fn, kwargs, *, call_id, fail_spawn=False):
        self.fn = fn
        self.kwargs = kwargs
        self.call_id = call_id
        self.fail_spawn = fail_spawn
        self.spawn_calls = []

    def spawn(self, *args, **kwargs):
        self.spawn_calls.append((args, kwargs))
        if self.fail_spawn:
            raise RuntimeError('SYNTHETIC_SPAWN_FAIL')
        return types.SimpleNamespace(object_id=self.call_id)


class _FakeApp:
    def __init__(self, name, include_source=False, *, app_id, fail_enter=False,
                 fail_exit=False, fail_app_id=False):
        self.name = name
        self.include_source = include_source
        self.functions = {}
        self.entrypoint = None
        self._app_id = None
        self._assigned_app_id = app_id
        self.fail_enter = fail_enter
        self.fail_exit = fail_exit
        self.fail_app_id = fail_app_id
        self.run_calls = []
        self._call_id = 'fc-transportSynthetic01'
        self._fail_spawn = False

    @property
    def app_id(self):
        if self.fail_app_id:
            return {'nested': 'x' * 1000}
        return self._app_id

    def function(self, **kwargs):
        owner = self

        def deco(fn):
            wrapped = _FakeFn(
                fn, kwargs,
                call_id=owner._call_id,
                fail_spawn=owner._fail_spawn)
            owner.functions[fn.__name__] = wrapped
            return wrapped
        return deco

    def local_entrypoint(self):
        def deco(fn):
            self.entrypoint = fn
            return fn
        return deco

    def run(self, **kwargs):
        self.run_calls.append(dict(kwargs))
        app = self

        @contextmanager
        def cm():
            if app.fail_enter:
                raise RuntimeError('SYNTHETIC_CONTEXT_ENTER_FAIL')
            app._app_id = app._assigned_app_id
            try:
                yield app
            finally:
                if app.fail_exit:
                    raise RuntimeError('SYNTHETIC_CONTEXT_EXIT_FAIL')
        return cm()


def _install_transport_fake_modal(
        *, app_id='ap-transportSynthetic01',
        call_id='fc-transportSynthetic01',
        fail_enter=False, fail_exit=False, fail_spawn=False, fail_app_id=False):
    fake = types.ModuleType('modal')

    def App(name, include_source=False):
        app = _FakeApp(
            name, include_source=include_source, app_id=app_id,
            fail_enter=fail_enter, fail_exit=fail_exit, fail_app_id=fail_app_id)
        app._call_id = call_id
        app._fail_spawn = fail_spawn
        fake._last_app = app
        return app

    fake.App = App
    fake.Image = _FakeImage
    fake.Volume = _FakeVolume
    fake.Secret = _FakeSecret
    # Local construction so inert image bake can see staged smoke metadata when
    # present; Main positive copies accepted smoke JSON into the stage tree.
    fake.is_local = lambda: True
    sys.modules['modal'] = fake
    return fake


class InertStagedWrapperLoader(tr.SdkModuleLoader):
    """Loads the REAL staged modal_dropout under an inert fake Modal surface."""

    name = 'inert_staged_wrapper_loader'

    def __init__(
            self, stage_root, *,
            app_id='ap-transportSynthetic01',
            call_id='fc-transportSynthetic01',
            fail_on=None,
            fail_enter=False,
            fail_exit=False,
            fail_spawn=False,
            fail_app_id=False):
        self.stage_root = Path(stage_root)
        self.app_id = app_id
        self.call_id = call_id
        self.fail_on = fail_on
        self.fail_enter = fail_enter
        self.fail_exit = fail_exit
        self.fail_spawn = fail_spawn
        self.fail_app_id = fail_app_id
        self.calls = []
        self.last_wrapper = None
        self.last_fake = None

    def load(self, *, expected_module, expected_source_digest, expected_origin_root):
        self.calls.append({
            'expected_module': expected_module,
            'expected_source_digest': expected_source_digest,
            'expected_origin_root': str(expected_origin_root),
        })
        if self.fail_on == 'load':
            raise RuntimeError('SYNTHETIC_LOADER_FAIL')
        self.last_fake = _install_transport_fake_modal(
            app_id=self.app_id, call_id=self.call_id,
            fail_enter=self.fail_enter, fail_exit=self.fail_exit,
            fail_spawn=self.fail_spawn, fail_app_id=self.fail_app_id)
        wrapper_path = Path(expected_origin_root) / tr.WRAPPER_REL
        if not wrapper_path.is_file():
            wrapper_path = self.stage_root / tr.WRAPPER_REL
        sys.modules.pop(expected_module, None)
        spec = importlib.util.spec_from_file_location(
            expected_module, wrapper_path)
        wrapper = importlib.util.module_from_spec(spec)
        sys.modules[expected_module] = wrapper
        spec.loader.exec_module(wrapper)
        self.last_wrapper = wrapper
        return wrapper


_UNSET = object()


def _kwargs(tmp_path, *, ledger, loader=_UNSET, sink=_UNSET, attempt=None,
            run_kwargs=None):
    """Build transport kwargs with actual20-byte stage/archive/review evidence."""
    smoke = resolve_smoke_paths()
    bundle = _transport_bundle(tmp_path / 'bundle', smoke, ledger=ledger)
    stage = Path(bundle['stage'])
    # Accepted local smoke metadata layout under staged checkout paths.
    for rel in (
            'campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json',
            'campaigns/elva_20261127/run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json'):
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(REPO / rel, target)

    host_evidence = sub.verify_host_submission_evidence(
        host_review_path=bundle['host_review_path'],
        host_archive_path=bundle['host_archive_path'],
        host_tests_path=bundle['host_tests_path'])
    if attempt is None:
        out = bundle['output_dir']
        out.mkdir(parents=True, exist_ok=True)
        attempt = sub.create_attempt_identity(
            output_dir=out,
            review_sha256=bundle['expected_review_sha256'],
            archive_sha256=bundle['arch']['immutable_archive_sha256'],
            host_module_digest=host_evidence['host_module_sha256'],
            observation_provenance='synthetic_test_fixture',
            host_evidence=host_evidence)

    if loader is _UNSET:
        loader = InertStagedWrapperLoader(stage)
    else:
        # Main constructs loaders with tmp_path/stage before the real origin exists;
        # bind stage_root to the actual20 origin used by kwargs.
        if hasattr(loader, 'stage_root'):
            loader.stage_root = stage
    if sink is _UNSET:
        sink = tr.MemoryReceiptSink()

    wrapper_digest = sha_file(stage / tr.WRAPPER_REL)
    kw = dict(
        loader=loader,
        receipt_sink=sink,
        attempt_path=attempt['attempt_path'],
        expected_attempt_id=attempt['record']['attempt_id'],
        review_json=bundle['review_json'],
        expected_review_sha256=bundle['expected_review_sha256'],
        ledger=bundle['ledger'],
        campaign_root=bundle['campaign'],
        packaging_source_files=bundle['info']['packaging_source_files'],
        source_files=bundle['info']['source_files'],
        freshness=bundle['freshness'],
        expected_wrapper_source_digest=wrapper_digest,
        expected_origin_root=stage,
        review=bundle['review'],
        packaging_helper_sha256=bundle['info']['packaging_helper_sha256'],
        apps=bundle['apps'],
        source_root=bundle['stage'],
        proposal=proposal(),
        tests=bundle['tests'],
        junit_sha=bundle['junit_sha'],
        archive_sha=bundle['arch']['immutable_archive_sha256'],
        source_review_sha=bundle['source_review_sha'],
        archive_path=bundle['archive_path'],
        junit_path=bundle['junit'],
        source_review_path=bundle['source_review'],
        smoke_supervisor_path=bundle['supervisor'],
        smoke_complete_path=bundle['complete'],
        host_review_path=bundle['host_review_path'],
        host_archive_path=bundle['host_archive_path'],
        host_tests_path=bundle['host_tests_path'],
    )
    if run_kwargs is not None:
        kw['run_kwargs'] = run_kwargs
    return kw, attempt, stage


def test_transport_outside_frozen_image_allowlist():
    assert tr.TRANSPORT_MODULE_REL not in c.FILES
    assert tr.TRANSPORT_MODULE_REL not in pkg.packaging_candidate_rels()
    assert tr.TRANSPORT_TESTS_REL not in c.FILES
    assert budget_v3.TOTAL == 150.0
    assert budget_v2.TOTAL == 100.0
    assert 'import modal' not in Path(tr.__file__).read_text()
    assert 'skip_offline_gates' not in tr.run_fixed_provider_transport.__code__.co_varnames
    mode = tr.ProviderMode.offline_synthetic()
    assert mode.synthetic is True and mode.paid_submission is False


def test_current_budget_zero_loader_activity(tmp_path):
    stage = tmp_path / 'stage'
    loader = InertStagedWrapperLoader(stage)
    sink = tr.MemoryReceiptSink()
    kw, _, _ = _kwargs(
        tmp_path, ledger=current_ledger(), loader=loader, sink=sink)
    with pytest.raises(ValueError, match='cannot fit|reserve|operating|150'):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []
    assert sink.app_receipts == []
    assert sink.submission_receipts == []
    assert not (Path(kw['attempt_path']).parent / tr.TRANSPORT_CLAIM_NAME).exists()


def test_missing_loader_or_sink_refused_before_factory(tmp_path):
    kw, _, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(), loader=None, sink=None)
    with pytest.raises(ValueError, match='loader'):
        tr.run_fixed_provider_transport(**kw)
    kw2, _, _ = _kwargs(
        tmp_path / 'b', ledger=fitting_ledger(),
        loader=InertStagedWrapperLoader(tmp_path / 'b' / 'stage'), sink=None)
    with pytest.raises(ValueError, match='receipt|sink'):
        tr.run_fixed_provider_transport(**kw2)


def test_synthetic_success_one_spawn_ids_before_exit(tmp_path):
    loader = InertStagedWrapperLoader(tmp_path / 'stage')
    sink = tr.MemoryReceiptSink()
    kw, attempt, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(), loader=loader, sink=sink)
    # Point loader stage_root at actual origin used by kwargs.
    loader.stage_root = stage
    result = tr.run_fixed_provider_transport(**kw)
    assert result['submitted'] is True
    assert result['synthetic'] is True
    assert result['status'] == 'synthetic_submitted_pending_supervisor'
    assert result['paid_submission'] is False
    assert result['spawn_calls'] == 1
    assert result['loader_calls'] == 1
    assert len(sink.app_receipts) == 1
    assert len(sink.submission_receipts) == 1
    assert sink.app_receipts[0]['app_id'] == result['app_id']
    record = json.loads(Path(attempt['attempt_path']).read_text())
    assert record['transport_dispatch_claimed'] is True
    assert record['status'] == tr.CLAIMED_ATTEMPT_STATUS
    assert (Path(attempt['attempt_path']).parent / tr.TRANSPORT_CLAIM_NAME).is_file()
    wrapper = loader.last_wrapper
    assert Path(wrapper.__file__).resolve().is_relative_to(stage.resolve())
    assert wrapper.experiment.spawn_calls == [
        ((kw['review_json'], kw['expected_review_sha256']), {})]
    fake_app = loader.last_fake._last_app
    assert fake_app.run_calls == [dict(tr.REQUIRED_RUN_KWARGS)]


def test_missing_byte_evidence_keys_refused(tmp_path):
    kw, _, loader_stage = _kwargs(tmp_path, ledger=fitting_ledger())
    loader = kw['loader']
    original_keys = {
        'loader', 'receipt_sink', 'attempt_path', 'expected_attempt_id',
        'review_json', 'expected_review_sha256', 'ledger', 'campaign_root',
        'packaging_source_files', 'source_files', 'freshness',
        'expected_wrapper_source_digest', 'expected_origin_root'}
    stripped = {key: value for key, value in kw.items() if key in original_keys}
    with pytest.raises((ValueError, TypeError)):
        tr.run_fixed_provider_transport(**stripped)
    assert loader.calls == []


def test_scientific_source_drift_refused_before_loader(tmp_path):
    kw, _, stage = _kwargs(tmp_path, ledger=fitting_ledger())
    loader = kw['loader']
    source = Path(kw['expected_origin_root']) / 'campaigns/elva_20261127/dropout_runner.py'
    source.write_bytes(source.read_bytes() + b'\n# SYNTHETIC_LATE_DRIFT\n')
    with pytest.raises(ValueError, match='disagree|packaging|drift|digest|mismatch|staged'):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []


def test_substitute_origin_with_altered_fibroid_refused(tmp_path):
    kw, _, stage = _kwargs(tmp_path, ledger=fitting_ledger())
    loader = kw['loader']
    substitute = tmp_path / 'substitute_stage'
    shutil.copytree(kw['expected_origin_root'], substitute)
    (substitute / 'fibroid' / 'paired_continuation.py').write_bytes(
        (substitute / 'fibroid' / 'paired_continuation.py').read_bytes()
        + b'\n# UNREVIEWED_SUBSTITUTE_FIBROID\n')
    kw['expected_origin_root'] = substitute
    with pytest.raises(ValueError, match='source_root|substitute|origin|fibroid|equal'):
        tr.run_fixed_provider_transport(**kw)
    assert loader.calls == []


def test_nested_unreviewed_wrapper_path_refused(tmp_path):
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
    kw, _, stage = _kwargs(tmp_path, ledger=fitting_ledger(), loader=loader)
    with pytest.raises(ValueError, match='WRAPPER_REL|exact|nested|reviewed|wrapper'):
        tr.run_fixed_provider_transport(**kw)
    assert loader.last_wrapper.app.run_calls == []


def test_real_second_call_refused(tmp_path):
    kw, _, stage = _kwargs(tmp_path, ledger=fitting_ledger())
    loader = kw['loader']
    loader.stage_root = stage
    tr.run_fixed_provider_transport(**kw)
    calls = len(loader.calls)
    # Restore modal absence so the durable claim (not modal preload) is decisive.
    sys.modules.pop('modal', None)
    sys.modules.pop(tr.WRAPPER_MODULE, None)
    with pytest.raises(ValueError, match='claim|pristine|repeat|status|transport'):
        tr.run_fixed_provider_transport(**kw)
    assert len(loader.calls) == calls


def test_app_receipt_failure_refuses_spawn(tmp_path):
    sink = tr.MemoryReceiptSink(fail_on='app_id')
    kw, _, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(), sink=sink)
    loader = kw['loader']
    loader.stage_root = stage
    with pytest.raises(RuntimeError, match='app_id|receipt|refuse spawn|uncertain') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert caught.value.observed_ids.get('app_id')
    assert caught.value.observed_ids.get('spawned') is False
    assert loader.last_wrapper.experiment.spawn_calls == []


def test_spawn_failure_counts_attempt(tmp_path):
    kw, _, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(),
        loader=InertStagedWrapperLoader(tmp_path / 'stage', fail_spawn=True))
    kw['loader'].stage_root = stage
    with pytest.raises(RuntimeError, match='SPAWN_FAIL') as caught:
        tr.run_fixed_provider_transport(**kw)
    assert caught.value.observed_ids['spawn_calls'] == 1
    assert caught.value.observed_ids['app_id'] == 'ap-transportSynthetic01'


def test_call_receipt_failure_keeps_ids(tmp_path):
    sink = tr.MemoryReceiptSink(fail_on='function_call_id')
    kw, _, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(), sink=sink)
    kw['loader'].stage_root = stage
    with pytest.raises(RuntimeError, match='object_id|receipt|NEVER retry') as caught:
        tr.run_fixed_provider_transport(**kw)
    ids = caught.value.observed_ids
    assert ids['app_id'] and ids['function_call_id']
    assert any('SYNTHETIC_FUNCTION_CALL_RECEIPT_FAIL' in s
               for s in caught.value.secondary_failures)


def test_oversized_loader_error_bounded(tmp_path):
    class HugeErrorLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            self.calls.append(kwargs)
            raise RuntimeError('x' * 100000)

    kw, _, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(),
        loader=HugeErrorLoader(tmp_path / 'stage'))
    with pytest.raises(RuntimeError) as caught:
        tr.run_fixed_provider_transport(**kw)
    assert len(str(caught.value)) < 4096


def test_public_sdk_surface_without_fake_attrs(tmp_path):
    class PublicSdkSurfaceLoader(InertStagedWrapperLoader):
        def load(self, **kwargs):
            wrapper = super().load(**kwargs)
            del wrapper.app.include_source
            del wrapper.experiment.kwargs
            return wrapper

    loader = PublicSdkSurfaceLoader(tmp_path / 'stage')
    kw, _, stage = _kwargs(
        tmp_path, ledger=fitting_ledger(), loader=loader)
    loader.stage_root = stage
    result = tr.run_fixed_provider_transport(**kw)
    assert result['synthetic'] is True

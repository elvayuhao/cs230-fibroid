"""Inert tests for truthful live host submission wiring.

No real Modal SDK network/build/spawn, no ledger mutation, no MRI, no paid CLI.
Old fake-only orchestrate_submission remains locked and unused here.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import shutil
import subprocess
import sys
import tarfile
import textwrap
import types
from pathlib import Path

import pytest

from tests.dropout_import_isolation import preserve_dropout_imports

pytestmark = pytest.mark.usefixtures('preserve_dropout_imports')

from campaigns.elva_20261127 import dropout_dispatch_integration as disp
from campaigns.elva_20261127 import dropout_live_submission as live
from campaigns.elva_20261127 import dropout_packaging_contract as pkg
from campaigns.elva_20261127 import dropout_production_contract as c
from campaigns.elva_20261127 import dropout_provider_transport as tr
from campaigns.elva_20261127 import dropout_submission as sub
from campaigns.elva_20261127 import dropout_wandb as wandb_cfg
from campaigns.elva_20261127 import launch_dropout as launch
from tests.test_dropout_provider_transport import (
    InertStagedWrapperLoader,
    _transport_bundle,
    resolve_smoke_paths,
)
from tests.test_launch_dropout import (
    current_ledger,
    fitting_ledger,
    proposal,
    unamended_v2_ledger,
)


REPO = Path(__file__).resolve().parents[1]


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_host_live_eight_evidence(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    live_bytes = {}
    digests = {}
    for rel in sorted(live.HOST_LIVE_EIGHT_FILES):
        payload = (REPO / rel).read_bytes()
        live_bytes[rel] = payload
        digests[rel] = hashlib.sha256(payload).hexdigest()
    archive_path = root / 'host_live_eight.tar.gz'
    dir_names = sorted(launch.allowed_archive_directories(live.HOST_LIVE_EIGHT_FILES))
    with tarfile.open(archive_path, 'w:gz') as tar:
        for dirname in dir_names:
            info = tarfile.TarInfo(name=dirname)
            info.type = tarfile.DIRTYPE
            info.size = 0
            info.mtime = 0
            info.mode = 0o755
            tar.addfile(info)
        for name in sorted(live_bytes):
            payload = live_bytes[name]
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(payload))
    junit_path = root / 'host_live_tests.xml'
    cases = ''.join(
        f'<testcase classname="tests.synthetic_live" name="case_{i}" />'
        for i in range(3))
    junit_path.write_text(
        '<?xml version="1.0" ?>\n'
        f'<testsuites><testsuite name="live" tests="3" '
        f'failures="0" errors="0" skipped="0">{cases}'
        '</testsuite></testsuites>\n')
    junit_sha = sha_file(junit_path)
    offline = live.current_offline_host_digests()
    review = {
        'status': live.HOST_LIVE_REVIEW_STATUS,
        'execution': c.NAME,
        'job': c.JOB,
        'host_live_rels': sorted(live.HOST_LIVE_EIGHT_FILES),
        'host_live_digests': digests,
        'host_live_source_test_map': digests,
        'host_live_archive_sha256': sha_file(archive_path),
        'host_live_junit_sha256': junit_sha,
        'test_report_sha256': junit_sha,
        'tests_passed': 3,
        'tests_failed': 0,
        'tests_errors': 0,
        'tests_skipped': 0,
        'offline_two_file_digests': offline['offline_two_file_digests'],
        'offline_six_file_digests': offline['offline_six_file_digests'],
        'launch_approval': False,
        'paid_submission': False,
        'synthetic_fixture': True,
        'observation_provenance': 'injected_live_path_test',
    }
    review_path = root / 'host_live_review.json'
    review_path.write_text(json.dumps(review, sort_keys=True, indent=2) + '\n')
    return {
        'host_live_review_path': review_path,
        'host_live_archive_path': archive_path,
        'host_live_junit_path': junit_path,
    }


def _installed_modal_distribution_version():
    version = importlib.metadata.version('modal')
    assert version == live.REVIEWED_MODAL_SDK_VERSION
    return version


def _inert_reviewed_modal_module(provenance_file: Path, *, version=None):
    dist_version = _installed_modal_distribution_version()
    version = dist_version if version is None else version
    provenance_file = Path(provenance_file)
    provenance_file.parent.mkdir(parents=True, exist_ok=True)
    provenance_file.write_text(
        '# inert fake modal provenance for live-wiring tests only\n'
        f'__version__ = {version!r}\n',
        encoding='utf-8')
    fake = types.ModuleType('modal')
    fake.__version__ = version
    fake.__file__ = str(provenance_file.resolve())
    return fake


def _wandb_obs():
    return {
        'entity': wandb_cfg.ENTITY,
        'project': wandb_cfg.PROJECT,
        'base': wandb_cfg.BASE,
        'visibility': 'PRIVATE',
        'access_required': 'PRIVATE',
        'observed_unix': __import__('time').time(),
    }


def _live_loader(stage, *, modal_provenance_file):
    """Exercise the REAL LazyReviewedStagedWrapperLoader.load path.

    Installs an inert Modal surface that still carries explicit provenance, then
    lets the production loader verify all staged packaging dependency origins.
    """
    from tests.test_dropout_provider_transport import _install_transport_fake_modal
    provenance_file = Path(modal_provenance_file)
    provenance_file.parent.mkdir(parents=True, exist_ok=True)
    version = _installed_modal_distribution_version()
    provenance_file.write_text(
        '# inert fake modal provenance for live-wiring tests only\n'
        f'__version__ = {version!r}\n',
        encoding='utf-8')
    fake = _install_transport_fake_modal()
    fake.__version__ = version
    fake.__file__ = str(provenance_file.resolve())
    return live.LazyReviewedStagedWrapperLoader(
        inert_modal_module=fake,
        inert_provenance_file=provenance_file)


def _observer_for_ledger(ledger, *, apps=None, apps_raw=None):
    apps = [] if apps is None else list(apps)
    if apps_raw is None:
        apps_raw = json.dumps(apps).encode() + b'\n'
    payload = json.dumps(ledger, sort_keys=True, separators=(',', ':')).encode()
    return live.InjectedReadOnlyObserver(
        apps=apps,
        apps_raw=apps_raw,
        apps_exit_code=0,
        ledger_observation={
            'remote_path': live.REMOTE_LEDGER_PATH,
            'raw_bytes': payload,
            'raw_sha256': hashlib.sha256(payload).hexdigest(),
            'volume': live.FIXED_OUTPUT_VOLUME,
            'environment': live.FIXED_ENVIRONMENT,
            'observed_unix': __import__('time').time(),
        },
        output_observation={
            'remote_prefix': live.REMOTE_OUTPUT_PREFIX,
            'entries': [],
            'output_identity_present': False,
            'identity_exists': False,
            'volume': live.FIXED_OUTPUT_VOLUME,
            'environment': live.FIXED_ENVIRONMENT,
            'observed_unix': __import__('time').time(),
        },
        wandb_observation=_wandb_obs(),
    )


def _live_bundle(tmp_path, *, ledger):
    smoke = resolve_smoke_paths()
    bundle = _transport_bundle(tmp_path / 'bundle', smoke, ledger=ledger)
    stage = Path(bundle['stage'])
    for rel in (
            'campaigns/elva_20261127/run_outputs/dropout_smoke_v1_supervisor_review.json',
            'campaigns/elva_20261127/run_outputs/remote/dropout_smoke_v1/SMOKE_COMPLETE.json'):
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(REPO / rel, target)
    eight = write_host_live_eight_evidence(tmp_path / 'live_host')
    out = tmp_path / 'live_out'
    out.mkdir(parents=True, exist_ok=True)
    provenance = tmp_path / 'inert_sdk' / 'modal' / '__init__.py'
    observer = _observer_for_ledger(ledger)
    loader = _live_loader(stage, modal_provenance_file=provenance)
    return dict(
        bundle=bundle,
        stage=stage,
        eight=eight,
        output_dir=out,
        observer=observer,
        loader=loader,
        wrapper_digest=sha_file(stage / tr.WRAPPER_REL),
        modal_provenance_file=provenance,
    )


def _kwargs_from_ctx(ctx, *, ledger, observer=None, loader=None):
    bundle = ctx['bundle']
    eight = ctx['eight']
    return dict(
        observer=observer or ctx['observer'],
        loader=loader or ctx['loader'],
        output_dir=ctx['output_dir'],
        review=bundle['review'],
        review_json=bundle['review_json'],
        expected_review_sha256=bundle['expected_review_sha256'],
        ledger=ledger,
        packaging_source_files=bundle['info']['packaging_source_files'],
        source_files=bundle['info']['source_files'],
        expected_wrapper_source_digest=ctx['wrapper_digest'],
        expected_origin_root=ctx['stage'],
        packaging_helper_sha256=bundle['info']['packaging_helper_sha256'],
        source_root=ctx['stage'],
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
        host_live_review_path=eight['host_live_review_path'],
        host_live_archive_path=eight['host_live_archive_path'],
        host_live_junit_path=eight['host_live_junit_path'],
        injected_test_mode=True,
    )


def _live_kwargs(tmp_path, *, ledger, observer=None, loader=None):
    ctx = _live_bundle(tmp_path, ledger=ledger)
    return _kwargs_from_ctx(
        ctx, ledger=ledger, observer=observer, loader=loader)


def test_maps_remain_base19_packaging21_host_exact8():
    assert len(c.FILES) == 19
    assert len(pkg.packaging_candidate_rels()) == 21
    assert len(disp.HOST_DISPATCH_SIX_FILES) == 6
    assert len(live.HOST_LIVE_EIGHT_FILES) == 8
    assert live.LIVE_MODULE_REL not in pkg.packaging_candidate_rels()


def test_import_has_zero_provider_side_effects(tmp_path):
    marker = tmp_path / 'side_effect_probe'
    marker.mkdir()
    script = textwrap.dedent(r'''
        import importlib
        import importlib.abc
        import pathlib
        import sys
        repo = pathlib.Path(sys.argv[1]).resolve()
        probe = pathlib.Path(sys.argv[2]).resolve()
        sys.path.insert(0, str(repo))
        class NoModal(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'modal' or fullname.startswith('modal.'):
                    raise ImportError('LIVE_WIRING_MODAL_FORBIDDEN')
        sys.meta_path.insert(0, NoModal())
        for name in ('modal', 'modal.volume'):
            try:
                importlib.import_module(name)
            except ImportError as exc:
                assert str(exc) == 'LIVE_WIRING_MODAL_FORBIDDEN', exc
            else:
                raise AssertionError('Modal blocker inactive')
        before = {p.name for p in probe.iterdir()}
        out = repo / 'campaigns/elva_20261127/run_outputs'
        attempt_before = sorted(
            p.name for p in out.glob('ordinary_dropout_v1_submission*'))
        mod = importlib.import_module(
            'campaigns.elva_20261127.dropout_live_submission')
        assert mod.LIVE_MODULE_REL.endswith('dropout_live_submission.py')
        assert 'modal' not in sys.modules
        assert not any(n == 'modal' or n.startswith('modal.')
                       for n in sys.modules)
        after = {p.name for p in probe.iterdir()}
        assert before == after, (before, after)
        attempt_after = sorted(
            p.name for p in out.glob('ordinary_dropout_v1_submission*'))
        assert attempt_before == attempt_after
        print('LIVE_IMPORT_OK_NO_SDK_NO_SIDE_EFFECTS')
    ''')
    result = subprocess.run(
        [sys.executable, '-I', '-B', '-c', script, str(REPO), str(marker)],
        cwd=tmp_path, capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'LIVE_IMPORT_OK_NO_SDK_NO_SIDE_EFFECTS' in result.stdout


def test_live_idle_empty_apps_ok_smoke_required_offline_only():
    launch.require_live_idle_apps([])
    with pytest.raises(ValueError):
        launch.require_accepted_smoke_apps([])


def test_missing_task_count_refused():
    with pytest.raises(ValueError, match='task count|defaulting refused'):
        live.normalize_app_row({'app_id': 'ap-x', 'state': 'stopped'})


def test_failed_blank_app_observation_refused():
    with pytest.raises(ValueError, match='Failed app-list|idle evidence'):
        live.require_successful_app_observation({
            'apps': [], 'raw_bytes': b'', 'raw_sha256': hashlib.sha256(b'').hexdigest(),
            'command': live.app_list_command(), 'exit_code': 1,
            'profile': live.FIXED_MODAL_PROFILE,
            'environment': live.FIXED_ENVIRONMENT,
        })


def test_orchestrate_submission_still_fake_only():
    provider = sub.DeferredRealProviderAdapter(unlock_token='nope')
    with pytest.raises(ValueError, match='locked|live_submission|FakeProvider'):
        provider.submit(
            review_json='{}',
            expected_review_sha256='0' * 64,
            surface=sub.FIXED_PROVIDER_SURFACE)


def test_no_public_skip_offline_gates_on_transport():
    assert 'skip_offline_gates' not in tr.run_fixed_provider_transport.__code__.co_varnames
    assert hasattr(tr, 'ProviderMode')
    # Shared issuer/lifecycle are private implementation details — not public
    # dict-self-attestation entries.
    assert getattr(tr, 'issue_bound_lifecycle_permit', None) is None
    assert not hasattr(tr, 'execute_bound_provider_lifecycle')
    assert getattr(tr, 'BoundLifecyclePermit', None) is None
    assert hasattr(tr, '_execute_bound_provider_lifecycle')
    assert hasattr(tr, '_issue_bound_lifecycle_permit')


def test_unamended_100_refuses_before_attempt(tmp_path):
    kw = _live_kwargs(tmp_path, ledger=unamended_v2_ledger())
    with pytest.raises((ValueError, RuntimeError)):
        live.run_live_host_submission(**kw)
    assert not list(Path(kw['output_dir']).glob('*submission_attempt.json'))


def test_insufficient_budget_refuses_before_attempt(tmp_path):
    kw = _live_kwargs(tmp_path, ledger=current_ledger())
    with pytest.raises((ValueError, RuntimeError), match='cannot fit|reserve|Budget|operating|150'):
        live.run_live_host_submission(**kw)
    assert not list(Path(kw['output_dir']).glob('*submission_attempt.json'))


def test_injected_live_path_empty_apps_succeeds_with_bound_mode(tmp_path):
    ledger = fitting_ledger()
    assert ledger['estimated_spent_usd'] == pytest.approx(85.66666666666667)
    assert ledger['buffer_usd'] == 10.0
    kw = _live_kwargs(tmp_path, ledger=ledger)
    result = live.run_live_host_submission(**kw)
    assert result['kind'] == 'injected_live_path'
    assert result['synthetic'] is False
    assert result['injected_test_mode'] is True
    assert result['paid_submission'] is False
    assert result['potential_paid_activity'] is True
    assert result['live_observation_authority'] is False
    assert result['status'] == 'injected_live_path_pending_supervisor'
    assert result['app_id'].startswith('ap-')
    record = json.loads(Path(result['attempt_path']).read_text())
    assert record['paid_submission'] is False
    assert record['synthetic'] is False
    assert record['injected_test_mode'] is True
    assert record['kind'] == 'injected_live_path'
    # Mode was bound on claim — transport result agrees.
    assert result['transport']['paid_submission'] is False
    assert result['transport']['kind'] == 'injected_live_path'


def test_active_foreign_app_refused(tmp_path):
    ledger = fitting_ledger()
    ctx = _live_bundle(tmp_path, ledger=ledger)
    apps = [{'app_id': 'ap-foreignActive01', 'state': 'ephemeral', 'tasks': '1'}]
    observer = _observer_for_ledger(
        ledger, apps=apps, apps_raw=json.dumps(apps).encode() + b'\n')
    kw = _kwargs_from_ctx(
        ctx, ledger=ledger, observer=observer, loader=ctx['loader'])
    with pytest.raises(ValueError, match='Active|uncertain'):
        live.run_live_host_submission(**kw)


def test_wrong_sdk_version_refused(tmp_path):
    ledger = fitting_ledger()
    ctx = _live_bundle(tmp_path, ledger=ledger)
    bad_file = tmp_path / 'bad_sdk' / 'modal' / '__init__.py'
    bad = _inert_reviewed_modal_module(bad_file, version='0.0.0')
    loader = live.LazyReviewedStagedWrapperLoader(
        inert_modal_module=bad, inert_provenance_file=bad_file)
    kw = _kwargs_from_ctx(ctx, ledger=ledger, loader=loader)
    with pytest.raises((ValueError, RuntimeError),
                       match='Modal SDK version|required'):
        live.run_live_host_submission(**kw)


def test_subprocess_runner_and_remote_observer_doubles(tmp_path):
    class SeqRunner(live.InjectedCommandRunner):
        def __init__(self):
            super().__init__()
            self._n = 0

        def run(self, command, *, timeout_s, max_stdout_bytes):
            self._n += 1
            if command[-1] == 'current' or command[-2:] == ['profile', 'current']:
                self.stdout = b'elvayu20\n'
            else:
                self.stdout = b'[]\n'
            return super().run(
                command, timeout_s=timeout_s, max_stdout_bytes=max_stdout_bytes)

    volume = live.InjectedVolumeReader(
        files={live.REMOTE_LEDGER_PATH: b'{"ok":true}'},
        listings={live.REMOTE_OUTPUT_PREFIX: []})
    wandb = live.InjectedWandbIdentityClient()
    observer = live.FixedOwnRemoteObserver(
        command_runner=SeqRunner(), volume_reader=volume, wandb_client=wandb)
    apps = observer.collect_app_list()
    assert apps['apps'] == []
    assert apps['profile'] == live.FIXED_MODAL_PROFILE
    led = observer.collect_ledger_raw()
    assert led['remote_path'] == live.REMOTE_LEDGER_PATH
    assert led['volume'] == live.FIXED_OUTPUT_VOLUME
    assert led['raw_sha256'] == hashlib.sha256(b'{"ok":true}').hexdigest()
    out = observer.collect_output_inventory()
    assert out['output_identity_present'] is False
    assert out['identity_exists'] is False
    wb = observer.collect_wandb_identity()
    assert wb['visibility'] == 'PRIVATE'
    assert wandb.calls == ['observe_private_own_project']


def test_wandb_identity_client_refuses_non_private():
    client = live.InjectedWandbIdentityClient(access='PUBLIC')
    with pytest.raises(ValueError, match='PRIVATE'):
        client.observe_private_own_project()


@pytest.mark.parametrize('exists', [False, True])
@pytest.mark.parametrize('path_style', ['absolute', 'volume_relative'])
def test_volume_inventory_parent_listing_distinguishes_missing(exists, path_style):
    prefix = live.REMOTE_OUTPUT_PREFIX.rstrip('/')
    parent = prefix.rsplit('/', 1)[0]
    calls = []

    class InertVolume:
        def listdir(self, path):
            calls.append(path)
            if path == parent:
                listed = prefix if path_style == 'absolute' else prefix.lstrip('/')
                return ([types.SimpleNamespace(path=listed, type=2)]
                        if exists else [])
            if path == prefix and exists:
                return []
            raise FileNotFoundError(path)

    reader = live.LazyModalVolumeReader()
    reader._volume = InertVolume()
    result = reader.list_remote_prefix(live.REMOTE_OUTPUT_PREFIX)
    assert result['identity_exists'] is exists
    assert parent in calls
    assert all(path in (parent, prefix) for path in calls)
    if exists:
        assert result['entries']  # empty existing dir is not absence
    else:
        assert result['entries'] == []


def test_volume_path_normalization_rejects_traversal_and_aliases():
    assert live.normalize_volume_relpath('/a/b') == 'a/b'
    assert live.normalize_volume_relpath('a/b') == 'a/b'
    assert live.volume_paths_equal('/a/b', 'a/b')
    for bad in ('a/../b', '/a/./b', 'a//b', 'a\\b', 'file://a', '~/a', ''):
        with pytest.raises(ValueError):
            live.normalize_volume_relpath(bad)
    # Basename-only must not equal the fixed campaign target.
    target = live.REMOTE_OUTPUT_PREFIX.rstrip('/')
    bare = target.rsplit('/', 1)[-1]
    assert not live.volume_paths_equal(bare, target)


def test_volume_inventory_refuses_basename_only_identity_match():
    """Existing empty identity must not be inferred from basename-global match."""
    prefix = live.REMOTE_OUTPUT_PREFIX.rstrip('/')
    parent = prefix.rsplit('/', 1)[0]
    bare = prefix.rsplit('/', 1)[-1]

    class InertVolume:
        def listdir(self, path):
            if path == parent:
                return [types.SimpleNamespace(path=bare, type=2)]
            raise FileNotFoundError(path)

    reader = live.LazyModalVolumeReader()
    reader._volume = InertVolume()
    result = reader.list_remote_prefix(live.REMOTE_OUTPUT_PREFIX)
    assert result['identity_exists'] is False
    assert result['entries'] == []


def test_volume_async_iterdir_wait_for_enforces_hard_timeout(monkeypatch):
    """Outer asyncio.wait_for must bound hanging async iterdir (not post-check)."""
    monkeypatch.setattr(live, 'MAX_VOLUME_OP_SECONDS', 0.05)

    class HangingAsyncVolume:
        async def iterdir(self, path, *, recursive=False):
            import asyncio as aio
            await aio.sleep(30)
            if False:  # pragma: no cover — make this an async generator
                yield None

    reader = live.LazyModalVolumeReader()
    reader._volume = HangingAsyncVolume()
    with pytest.raises(ValueError, match='exceeded|bound|timeout'):
        reader.list_remote_prefix(live.REMOTE_OUTPUT_PREFIX)


def test_production_gates_refuse_synthetic_fixture_and_now_unix(tmp_path):
    ledger = fitting_ledger()
    kw = _live_kwargs(tmp_path, ledger=ledger)
    # Synthetic host-live evidence is only legal under injected_test_mode.
    with pytest.raises(ValueError, match='synthetic_fixture|injected|now_unix'):
        live.validate_live_submission_gates(
            review=kw['review'],
            source_files=kw['source_files'],
            packaging_source_files=kw['packaging_source_files'],
            packaging_helper_sha256=kw['packaging_helper_sha256'],
            ledger=ledger,
            freshness={
                'apps': [],
                'observed_unix': __import__('time').time(),
                'source_root': str(kw['source_root']),
                'ledger_sha256': hashlib.sha256(
                    json.dumps(ledger, sort_keys=True, separators=(',', ':')).encode()
                ).hexdigest(),
                'output_identity_present': False,
                'observation_provenance': 'live_observed_not_authority',
                'injected_test_mode': False,
            },
            source_root=kw['source_root'],
            proposal=kw['proposal'],
            tests=kw['tests'],
            junit_sha=kw['junit_sha'],
            archive_sha=kw['archive_sha'],
            source_review_sha=kw['source_review_sha'],
            archive_path=kw['archive_path'],
            junit_path=kw['junit_path'],
            source_review_path=kw['source_review_path'],
            smoke_supervisor_path=kw['smoke_supervisor_path'],
            smoke_complete_path=kw['smoke_complete_path'],
            host_review_path=kw['host_review_path'],
            host_archive_path=kw['host_archive_path'],
            host_tests_path=kw['host_tests_path'],
            host_live_review_path=kw['host_live_review_path'],
            host_live_archive_path=kw['host_live_archive_path'],
            host_live_junit_path=kw['host_live_junit_path'],
            now_unix=__import__('time').time(),
            injected_test_mode=False)


def test_owned_app_id_excluded_on_pre_spawn_refresh(tmp_path):
    ledger = fitting_ledger()
    owned = 'ap-transportSynthetic01'
    # Refresh returns owned app as ephemeral — must be excluded, not treated foreign.
    class RefreshObserver(live.InjectedReadOnlyObserver):
        def collect_app_list(self):
            self.calls.append('collect_app_list')
            if self.calls.count('collect_app_list') == 1:
                return super().collect_app_list()
            apps = [{'app_id': owned, 'state': 'ephemeral', 'tasks': '1'}]
            raw = json.dumps(apps).encode() + b'\n'
            return {
                'apps': apps,
                'raw_bytes': raw,
                'raw_sha256': hashlib.sha256(raw).hexdigest(),
                'command': live.app_list_command(),
                'exit_code': 0,
                'profile': live.FIXED_MODAL_PROFILE,
                'environment': live.FIXED_ENVIRONMENT,
                'observed_unix': __import__('time').time(),
                'observer': self.name,
                'injected_test_mode': True,
            }

    base = _observer_for_ledger(ledger)
    observer = RefreshObserver(
        apps=[],
        apps_raw=b'[]\n',
        ledger_observation=base.ledger_observation,
        output_observation=base.output_observation,
        wandb_observation=base.wandb_observation)
    kw = _live_kwargs(tmp_path, ledger=ledger, observer=observer)
    result = live.run_live_host_submission(**kw)
    assert result['app_id'] == owned


def test_smoke_only_offline_prelaunch_still_requires_nonempty_smoke():
    with pytest.raises(ValueError, match='Non-empty'):
        launch.require_accepted_smoke_apps([])


def test_broadened_image_map_refused_in_live_gates(tmp_path):
    ledger = fitting_ledger()
    kw = _live_kwargs(tmp_path, ledger=ledger)
    packaging = dict(kw['packaging_source_files'])
    packaging[live.LIVE_MODULE_REL] = '0' * 64
    kw['packaging_source_files'] = packaging
    with pytest.raises(ValueError, match='outside frozen|live_submission|map'):
        live.run_live_host_submission(**kw)

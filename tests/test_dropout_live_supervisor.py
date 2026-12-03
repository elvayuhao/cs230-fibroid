"""Independent, local-only adversarial checks for the unlaunched live path.

No provider imports or network calls. The tested observations are inert fixtures,
not approval, authenticated observations, or evidence of a submitted experiment.
"""
import hashlib
import asyncio
import json
import subprocess
import sys
import textwrap
import time
import types

import pytest

from tests.dropout_import_isolation import preserve_dropout_imports

pytestmark = pytest.mark.usefixtures('preserve_dropout_imports')

from campaigns.elva_20261127 import dropout_live_submission as live
from campaigns.elva_20261127 import dropout_provider_transport as transport
from campaigns.elva_20261127 import dropout_submission as submission


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def apps_observation(rows, *, raw_rows=None):
    raw = json.dumps(rows if raw_rows is None else raw_rows).encode()
    return dict(apps=rows, raw_bytes=raw, raw_sha256=digest(raw),
                command=live.app_list_command(), exit_code=0,
                profile=live.FIXED_MODAL_PROFILE,
                environment=live.FIXED_ENVIRONMENT, observed_unix=time.time())


@pytest.mark.parametrize('reported,raw', [
    ([], [{'app_id': 'ap-foreign', 'state': 'ephemeral', 'tasks': '1'}]),
    ([{'app_id': 'ap-madeUp', 'state': 'stopped', 'tasks': '0'}], []),
])
def test_app_rows_cannot_disagree_with_raw_authenticated_bytes(reported, raw):
    with pytest.raises(ValueError):
        live.require_successful_app_observation(
            apps_observation(reported, raw_rows=raw))


def test_actual_empty_successful_app_response_is_valid():
    assert live.require_successful_app_observation(apps_observation([])) == []


@pytest.mark.parametrize('malformation', ['string', 'object', 'null'])
def test_nonlist_raw_apps_are_not_idle_evidence(malformation):
    obs = apps_observation([])
    raw = {'string': b'"[]"', 'object': b'{}', 'null': b'null'}[malformation]
    obs.update(raw_bytes=raw, raw_sha256=digest(raw))
    with pytest.raises(ValueError):
        live.require_successful_app_observation(obs)


@pytest.mark.parametrize('fault', ['substring', 'symlink', 'hash'])
def test_sdk_origin_is_exact_regular_distribution_file_and_bytes(tmp_path, fault):
    package = tmp_path / 'site-packages' / 'modal'
    package.mkdir(parents=True)
    real = package / '__init__.py'
    real.write_text('# reviewed SDK fixture; never imported\n')
    binding = dict(version=live.REVIEWED_MODAL_SDK_VERSION,
                   origin=str(real), origin_sha256=digest(real.read_bytes()))
    origin = real
    if fault == 'substring':
        origin = package / '__init__.py.unreviewed'
        origin.write_text('# unrelated code\n')
    elif fault == 'symlink':
        origin = package / 'alias.py'
        origin.symlink_to(real)
    else:
        real.write_text('# changed after metadata binding\n')
    module = types.SimpleNamespace(__version__=live.REVIEWED_MODAL_SDK_VERSION,
                                   __file__=str(origin))
    with pytest.raises(ValueError):
        live.require_production_modal_module(module, binding=binding)


def test_exact_sdk_fixture_passes_without_import(tmp_path):
    origin = tmp_path / '__init__.py'
    origin.write_text('# reviewed fixture\n')
    binding = dict(version=live.REVIEWED_MODAL_SDK_VERSION,
                   origin=str(origin), origin_sha256=digest(origin.read_bytes()))
    module = types.SimpleNamespace(__version__=live.REVIEWED_MODAL_SDK_VERSION,
                                   __file__=str(origin))
    assert live.require_production_modal_module(module, binding=binding) == binding['version']


@pytest.mark.parametrize('listing', [
    {}, {'entries': None}, {'entries': ''}, {'entries': False},
    {'entries': {}}, {'entries': [], 'identity_exists': True},
])
def test_remote_output_missing_or_existing_identity_is_not_absence(listing):
    class ProfileOnly(live.InjectedCommandRunner):
        def __init__(self):
            super().__init__(stdout=b'elvayu20\n')

    class Inventory(live.InjectedVolumeReader):
        def list_remote_prefix(self, remote_prefix):
            return dict(remote_prefix=remote_prefix,
                        volume=live.FIXED_OUTPUT_VOLUME,
                        environment=live.FIXED_ENVIRONMENT,
                        observed_unix=time.time(), **listing)

    observer = live.FixedOwnRemoteObserver(command_runner=ProfileOnly(),
                                           volume_reader=Inventory())
    with pytest.raises(ValueError):
        observer.collect_output_inventory()


def test_refresh_accepts_only_the_exact_owned_active_app(tmp_path):
    owned = 'ap-ownedForInertReview01'
    raw = b'{"fixture":true}'
    ledger = dict(remote_path=live.REMOTE_LEDGER_PATH, raw_bytes=raw,
                  raw_sha256=digest(raw), observed_unix=time.time(),
                  volume=live.FIXED_OUTPUT_VOLUME, environment=live.FIXED_ENVIRONMENT)
    output = dict(remote_prefix=live.REMOTE_OUTPUT_PREFIX, entries=[],
                  output_identity_present=False, identity_exists=False,
                  observed_unix=time.time(), volume=live.FIXED_OUTPUT_VOLUME,
                  environment=live.FIXED_ENVIRONMENT)
    wb = dict(entity=live.wandb_cfg.ENTITY, project=live.wandb_cfg.PROJECT,
              base=live.wandb_cfg.BASE, visibility='PRIVATE', access_required='PRIVATE',
              observed_unix=time.time())
    rows = [dict(app_id=owned, state='ephemeral', tasks='1')]
    observer = live.InjectedReadOnlyObserver(
        apps=rows, apps_raw=json.dumps(rows).encode(),
        ledger_observation=ledger, output_observation=output, wandb_observation=wb)
    refresh = live.make_pre_spawn_refresh(
        observer=observer, prior_app_obs=apps_observation([]),
        prior_ledger_obs=ledger, prior_output_obs=output, prior_wandb_obs=wb,
        source_root=tmp_path)
    refresh(owned_app_id=owned)


def freshness_inputs(tmp_path):
    now = time.time()
    raw = b'{"fixture":true}'
    ledger = dict(remote_path=live.REMOTE_LEDGER_PATH, raw_bytes=raw,
                  raw_sha256=digest(raw), observed_unix=now,
                  volume=live.FIXED_OUTPUT_VOLUME, environment=live.FIXED_ENVIRONMENT)
    output = dict(remote_prefix=live.REMOTE_OUTPUT_PREFIX, entries=[],
                  output_identity_present=False, identity_exists=False,
                  observed_unix=now, volume=live.FIXED_OUTPUT_VOLUME,
                  environment=live.FIXED_ENVIRONMENT)
    wb = dict(entity=live.wandb_cfg.ENTITY, project=live.wandb_cfg.PROJECT,
              base=live.wandb_cfg.BASE, visibility='PRIVATE', access_required='PRIVATE',
              observed_unix=now)
    return dict(app_observation=apps_observation([]), ledger_observation=ledger,
                output_observation=output, wandb_observation=wb,
                source_root=tmp_path, ledger={'fixture': True}, injected_test_mode=True)


@pytest.mark.parametrize('section,key,value', [
    ('ledger_observation', 'volume', 'foreign-volume'),
    ('ledger_observation', 'environment', 'foreign-environment'),
    ('ledger_observation', 'raw_sha256', '0' * 64),
    ('output_observation', 'volume', 'foreign-volume'),
    ('output_observation', 'environment', 'foreign-environment'),
    ('output_observation', 'entries', None),
    ('output_observation', 'identity_exists', True),
])
def test_freshness_binds_actual_remote_identity_and_bytes(tmp_path, section, key, value):
    kw = freshness_inputs(tmp_path)
    kw[section][key] = value
    with pytest.raises(ValueError):
        live.build_live_freshness(**kw)


def test_all_stale_observations_cannot_refresh_one_another(tmp_path, monkeypatch):
    # Exercise the real public guard, not require the pure construction helper
    # to enforce a check which may legitimately live at the following boundary.
    from tests.test_dropout_live_submission import _live_kwargs
    from tests.test_launch_dropout import fitting_ledger
    kw = _live_kwargs(tmp_path, ledger=fitting_ledger())
    observer = kw['observer']
    for name in ('collect_app_list', 'collect_ledger_raw',
                 'collect_output_inventory', 'collect_wandb_identity'):
        original = getattr(observer, name)
        def stale(original=original):
            observation = dict(original())
            observation['observed_unix'] = time.time() - 3600
            return observation
        monkeypatch.setattr(observer, name, stale)
    with pytest.raises(ValueError, match='stale|age'):
        live.run_live_host_submission(**kw)
    assert kw['loader'].calls == []


def test_inert_observer_fields_do_not_become_production_via_boolean(tmp_path):
    kw = freshness_inputs(tmp_path)
    kw['injected_test_mode'] = False
    for key in ('app_observation', 'ledger_observation',
                'output_observation', 'wandb_observation'):
        kw[key]['injected_test_mode'] = True
    with pytest.raises(ValueError):
        live.build_live_freshness(**kw)


@pytest.mark.parametrize('access,name,accepted', [
    ('PRIVATE', 'umd-fibroid', True), ('PUBLIC', 'umd-fibroid', False),
    ('PRIVATE', 'foreign-project', False), (None, 'umd-fibroid', False),
])
def test_real_private_identity_query_with_only_sdk_boundary_inert(
        monkeypatch, access, name, accepted):
    calls = []
    client = types.SimpleNamespace(execute=lambda query: (
        calls.append(('query', query)) or
        {'project': {'name': name, 'access': access}}))
    def api_factory(**kwargs):
        calls.append(('api', kwargs))
        return types.SimpleNamespace(client=client)
    # Only the SDK import boundary is replaced; the live client and frozen
    # authenticated query/parser run unchanged. No real SDK/network involved.
    monkeypatch.setitem(sys.modules, 'wandb', types.SimpleNamespace(Api=api_factory))
    monkeypatch.setitem(sys.modules, 'wandb_gql', types.SimpleNamespace(gql=lambda q: q))
    observer = live.LazyAuthenticatedWandbIdentityClient()
    if accepted:
        result = observer.observe_private_own_project()
        assert result['visibility'] == 'PRIVATE'
        assert result['entity'] == 'elvayu-stanford-university'
    else:
        with pytest.raises(ValueError):
            observer.observe_private_own_project()
    assert calls[0] == ('api', dict(overrides={'base_url': live.wandb_cfg.BASE}, timeout=30))
    assert len(calls) == 2
    assert 'elvayu-stanford-university' in calls[1][1]
    assert 'name access' in calls[1][1]


@pytest.mark.parametrize('exists', [False, True])
@pytest.mark.parametrize('path_style', ['absolute', 'volume_relative'])
def test_actual_volume_inventory_distinguishes_missing_from_empty_identity(exists, path_style):
    prefix = live.REMOTE_OUTPUT_PREFIX.rstrip('/')
    parent = prefix.rsplit('/', 1)[0]
    calls = []
    class InertVolume:
        def listdir(self, path):
            calls.append(path)
            if path == parent:
                listed = prefix if path_style == 'absolute' else prefix.lstrip('/')
                return ([types.SimpleNamespace(path=listed, type=2)] if exists else [])
            if path == prefix and exists:
                return []
            raise FileNotFoundError(path)
    reader = live.LazyModalVolumeReader()
    reader._volume = InertVolume()  # Lowest provider-object boundary, never SDK.
    result = reader.list_remote_prefix(live.REMOTE_OUTPUT_PREFIX)
    assert result['identity_exists'] is exists
    assert parent in calls
    assert all(path in (parent, prefix) for path in calls)


def test_actual_staged_loader_checks_referenced_modules_not_only_sys_modules(tmp_path):
    from pathlib import Path
    script = textwrap.dedent('''
        import pathlib, sys, types
        repo, work = map(pathlib.Path, sys.argv[1:])
        sys.path.insert(0, str(repo))
        from tests.test_dropout_live_submission import _live_bundle
        from tests.test_launch_dropout import fitting_ledger
        from campaigns.elva_20261127 import dropout_provider_transport as tr
        ctx = _live_bundle(work, ledger=fitting_ledger())
        stage = ctx['stage'].resolve()
        wrapper = ctx['loader'].load(
            expected_module=tr.WRAPPER_MODULE,
            expected_source_digest=ctx['wrapper_digest'],
            expected_origin_root=stage)
        seen = []
        for key, value in vars(wrapper).items():
            if not isinstance(value, types.ModuleType):
                continue
            name = getattr(value, '__name__', '')
            if name.startswith(('campaigns.elva_20261127.', 'fibroid')):
                path = pathlib.Path(value.__file__).resolve()
                seen.append((key, name, str(path)))
                assert path.is_relative_to(stage), ('FOREIGN_REFERENCED_MODULE', seen)
        assert seen, 'Must actually inspect imported scientific dependencies'
        print('REFERENCED_DEPENDENCIES_STAGED', seen)
    ''')
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, '-I', '-B', '-c', script,
                             str(repo), str(tmp_path / 'inert_stage')],
                            cwd=repo, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'REFERENCED_DEPENDENCIES_STAGED' in result.stdout


def test_public_permit_issuer_cannot_treat_caller_dictionary_as_validated_gates():
    issuer = getattr(transport, 'issue_bound_lifecycle_permit', None)
    # An internal shared helper may be private; a public effect-enabling entry
    # must actually validate evidence, not turn guessed hashes into authority.
    if issuer is None:
        assert not hasattr(transport, 'execute_bound_provider_lifecycle')
        return
    evidence = {key: '0' * 64 for key in (
        'host_module_sha256', 'host_tests_sha256',
        'host_archive_sha256', 'host_review_sha256')}
    evidence.update(synthetic_fixture=False, launch_approval=False)
    forged = dict(host_evidence=evidence, host_module_sha256='0' * 64,
                  launch_approval=False)
    with pytest.raises(ValueError):
        issuer(host_evidence=evidence, provider_mode=transport.ProviderMode.live_paid(),
               gate_attestation=forged)


def test_live_loader_failure_preserves_first_secondary_persistence_error(tmp_path, monkeypatch):
    from tests.test_dropout_live_submission import _live_kwargs
    from tests.test_launch_dropout import fitting_ledger
    kw = _live_kwargs(tmp_path, ledger=fitting_ledger())
    def loader_failure(**kwargs):
        raise RuntimeError('PRIMARY_INERT_LOADER_FAILURE')
    monkeypatch.setattr(kw['loader'], 'load', loader_failure)
    original = submission.rewrite_owned_json
    injected = []
    def fail_first_uncertain(path, payload, **kwargs):
        if payload.get('status') == 'uncertain_pending_reconciliation' and not injected:
            injected.append(True)
            raise OSError('SECONDARY_FIRST_UNCERTAIN_WRITE_FAILURE')
        return original(path, payload, **kwargs)
    monkeypatch.setattr(submission, 'rewrite_owned_json', fail_first_uncertain)
    with pytest.raises(RuntimeError, match='PRIMARY_INERT_LOADER_FAILURE') as caught:
        live.run_live_host_submission(**kw)
    assert injected == [True], 'Must actually exercise the secondary failure'
    assert 'SECONDARY_FIRST_UNCERTAIN_WRITE_FAILURE' in repr(
        getattr(caught.value, 'secondary_failures', []))


@pytest.mark.parametrize('artifact', [
    'host_live_archive_path', 'host_live_junit_path', 'junit_path', 'staged_fibroid',
])
def test_actual_pre_spawn_rechecks_artifact_bytes_after_provider_build(
        tmp_path, monkeypatch, artifact):
    from pathlib import Path
    from tests.test_dropout_live_submission import _live_kwargs
    from tests.test_launch_dropout import fitting_ledger
    kw = _live_kwargs(tmp_path, ledger=fitting_ledger())
    target = (Path(kw['source_root']) / 'fibroid' / '__init__.py'
              if artifact == 'staged_fibroid' else Path(kw[artifact]))
    assert target.resolve().is_relative_to(tmp_path.resolve()), 'Synthetic files only'
    original = kw['observer'].collect_app_list
    calls = []
    def mutate_after_build():
        calls.append(True)
        if len(calls) == 2:
            target.write_bytes(target.read_bytes() + b'\n# late synthetic mutation\n')
        return original()
    monkeypatch.setattr(kw['observer'], 'collect_app_list', mutate_after_build)
    with pytest.raises((ValueError, RuntimeError)) as caught:
        live.run_live_host_submission(**kw)
    assert len(calls) == 2, 'Must reach actual pre-spawn refresh'
    observed = getattr(caught.value, 'observed_ids', {})
    assert observed.get('spawn_calls') == 0
    assert observed.get('app_id'), 'Observed app identity must survive refusal'
    records = list(Path(kw['output_dir']).glob('*submission_attempt.json'))
    assert len(records) == 1
    assert json.loads(records[0].read_text()).get('app_id') == observed['app_id']


@pytest.mark.parametrize('operation', ['list', 'read'])
def test_actual_remote_reader_timeout_covers_wait_before_first_item(monkeypatch, operation):
    # Lowest provider boundary supports the real SDK sync/.aio signatures.
    # Nothing contacts Modal; the stalled coroutine must be cancelled by the
    # reader's outer deadline rather than checked after a blocking call returns.
    calls = []
    class SlowStream:
        def __call__(self, *args, **kwargs):
            calls.append('sync')
            time.sleep(0.3)
            return iter([] if operation == 'list' else [b'{}'])
        async def aio(self, *args, **kwargs):
            calls.append('async')
            await asyncio.sleep(0.3)
            if operation == 'read':
                yield b'{}'
    class SlowList:
        def __call__(self, *args, **kwargs):
            calls.append('sync-list')
            time.sleep(0.3)
            return []
        async def aio(self, *args, **kwargs):
            calls.append('async-list')
            await asyncio.sleep(0.3)
            return []
    reader = live.LazyModalVolumeReader()
    reader._volume = types.SimpleNamespace(
        listdir=SlowList(), iterdir=SlowStream(), read_file=SlowStream())
    monkeypatch.setattr(live, 'MAX_VOLUME_OP_SECONDS', 0.02)
    started = time.monotonic()
    with pytest.raises((TimeoutError, ValueError, RuntimeError)):
        if operation == 'list':
            reader.list_remote_prefix(live.REMOTE_OUTPUT_PREFIX)
        else:
            reader.read_remote_file(live.REMOTE_LEDGER_PATH)
    elapsed = time.monotonic() - started
    assert calls, 'Must exercise the provider boundary'
    assert elapsed < 0.2, f'Deadline was checked only after blocking return: {elapsed}'


def test_public_live_mode_reaches_inert_dispatch_with_truthful_pristine_labels(
        tmp_path, monkeypatch):
    """Exercise real mode branches, not merely the injected-mode labels.

    All generated evidence is synthetic under tmp_path. Only the lowest remote
    observation and SDK objects are inert. No gate/receipt/transport is replaced,
    and this fixture must never be used as actual live authorization evidence.
    """
    from pathlib import Path
    from tests.test_dropout_live_submission import _live_kwargs
    from tests.test_launch_dropout import fitting_ledger
    kw = _live_kwargs(tmp_path, ledger=fitting_ledger())
    assert kw['loader']._inert is True  # Cannot reach a real SDK in this test.
    kw['injected_test_mode'] = False
    for key in ('host_review_path', 'host_live_review_path', 'source_review_path'):
        path = Path(kw[key])
        assert path.resolve().is_relative_to(tmp_path.resolve())
        note = json.loads(path.read_text())
        note['synthetic_fixture'] = False
        note['observation_provenance'] = 'live_observed_not_authority'
        path.write_text(json.dumps(note, sort_keys=True) + '\n')
    kw['source_review_sha'] = digest(Path(kw['source_review_path']).read_bytes())
    kw['review']['independent_source_review_sha256'] = kw['source_review_sha']
    kw['review_json'] = json.dumps(kw['review'], sort_keys=True, separators=(',', ':'))
    kw['expected_review_sha256'] = digest(kw['review_json'].encode())
    for name in ('collect_app_list', 'collect_ledger_raw',
                 'collect_output_inventory', 'collect_wandb_identity'):
        original = getattr(kw['observer'], name)
        def remote_boundary_double(original=original):
            obs = dict(original())
            obs['injected_test_mode'] = False
            return obs
        monkeypatch.setattr(kw['observer'], name, remote_boundary_double)
    result = live.run_live_host_submission(**kw)
    assert result['kind'] == 'live'
    assert result['paid_submission'] is True
    assert result['synthetic'] is False
    assert result['transport']['spawn_calls'] == 1
    record = json.loads(Path(result['attempt_path']).read_text())
    assert record['app_id'] == result['app_id']
    assert record['function_call_id'] == result['function_call_id']
    assert record['kind'] == 'live'
    assert record['completion_claimed'] is False

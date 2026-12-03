"""Synthetic-only host regressions. No real SDK/network/provider/MRI operations."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import types
import xml.etree.ElementTree as ET

import pytest

REPO = Path(__file__).absolute().parents[1]
spec = importlib.util.spec_from_file_location('v2_host_under_test', REPO / 'campaigns/elva_20261127/dropout_live_submission_v2.py')
h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)


def collection_fixture(repo, tests=None, sources=None):
    tests = tests or {'tests/test_a.py': 'a' * 64, 'tests/test_b.py': 'b' * 64}
    sources = sources or {'campaigns/elva_20261127/example.py': 'c' * 64}
    nodes = [name + '::test_synthetic_' + str(i) for name in sorted(tests)
             if Path(name).name.startswith('test_') for i in range(3)]
    common = dict(cwd=str(repo), rootdir=str(repo), test_root='tests', environment=h.TEST_ENV,
        exit_code=0, deselected=0, test_files=tests, source_files=sources,
        config={'path': '/dev/null', 'sha256': h.sha(b'')},
        plugins=[{'name': '_pytest.python', 'version': 'synthetic', 'origin_sha256': 'd' * 64}], nodeids=nodes)
    ca, ra = h.test_commands(repo)
    collection = dict(common, schema='dropout_v2_full_collection_v1', argv=ca)
    run = dict(common, schema='dropout_v2_full_run_v1', argv=ra + [
        '--junitxml=' + str(repo / h.OUT_REL / 'SYNTHETIC.xml'),
        '--basetemp=' + str(repo / h.OUT_REL / 'SYNTHETIC_temp')])
    root = ET.Element('testsuites'); suite = ET.SubElement(root, 'testsuite', tests=str(len(nodes)), failures='0', errors='0', skipped='0')
    for node in nodes:
        cls, name = h.junit_id(node); ET.SubElement(suite, 'testcase', classname=cls, name=name)
    xml = ET.tostring(root); run['junit_sha256'] = h.sha(xml)
    return collection, run, xml, tests, sources


def test_full_collection_is_one_to_one_not_count_only(tmp_path):
    ca, run, xml, tests, sources = collection_fixture(tmp_path)
    assert h.verify_full_repository(ca, run, xml, tests, sources, repo=tmp_path) == 6


@pytest.mark.parametrize('fault', ['subset_root', 'filtered_collect', 'filtered_run', 'missing_module',
    'duplicate_node', 'run_node_drift', 'test_bytes', 'source_bytes', 'plugin_drift', 'empty_plugins',
    'environment', 'deselected', 'failed_exit', 'wrong_cwd', 'hidden_skip', 'hidden_failure',
    'hidden_error', 'junit_subset', 'junit_duplicate', 'header_count', 'xml_sha', 'config'])
def test_fullrepo_semantic_negative_with_rebound_outer_hashes(tmp_path, fault):
    ca, run, xml, tests, sources = copy.deepcopy(collection_fixture(tmp_path))
    if fault == 'subset_root': ca['test_root'] = 'tests/one'
    elif fault == 'filtered_collect': ca['argv'] += ['-k', 'positive']
    elif fault == 'filtered_run': run['argv'].insert(-2, 'tests/test_a.py')
    elif fault == 'missing_module':
        ca['nodeids'] = run['nodeids'] = ca['nodeids'][:3]
        root = ET.fromstring(xml); suite = root[0]
        for case in list(suite)[3:]: suite.remove(case)
        suite.set('tests', '3'); xml = ET.tostring(root)
    elif fault == 'duplicate_node': ca['nodeids'] = run['nodeids'] = [ca['nodeids'][0]] * 6
    elif fault == 'run_node_drift': run['nodeids'] = run['nodeids'][:-1]
    elif fault == 'test_bytes': ca['test_files'] = {}
    elif fault == 'source_bytes': ca['source_files'] = {}
    elif fault == 'plugin_drift': run['plugins'] = []
    elif fault == 'empty_plugins': ca['plugins'] = run['plugins'] = []
    elif fault == 'environment': ca['environment'] = dict(h.TEST_ENV, PYTEST_ADDOPTS='-k x')
    elif fault == 'deselected': ca['deselected'] = 1
    elif fault == 'failed_exit': run['exit_code'] = 1
    elif fault == 'wrong_cwd': run['cwd'] = '/foreign'
    elif fault == 'config': ca['config'] = {'path': 'pytest.ini', 'sha256': h.sha(b'')}
    elif fault == 'xml_sha': run['junit_sha256'] = '0' * 64
    else:
        root = ET.fromstring(xml); suite = root[0]
        if fault.startswith('hidden_'): ET.SubElement(suite[0], {'hidden_skip': 'skipped', 'hidden_failure': 'failure', 'hidden_error': 'error'}[fault])
        elif fault == 'junit_subset': suite.remove(suite[-1]); suite.set('tests', '5')
        elif fault == 'junit_duplicate': suite[1].attrib = dict(suite[0].attrib)
        else: suite.set('tests', '7')
        xml = ET.tostring(root)
    if fault != 'xml_sha': run['junit_sha256'] = h.sha(xml)
    with pytest.raises(ValueError): h.verify_full_repository(ca, run, xml, tests, sources, repo=tmp_path)


@pytest.mark.parametrize('kind', ['file', 'parent', 'symlink', 'inplace'])
def test_evidence_retains_original_identity_not_just_bytes(tmp_path, kind):
    parent = tmp_path / 'parent'; parent.mkdir(); path = parent / 'record'; path.write_bytes(b'exact')
    reader = h.ReadSet(); assert reader.read(path) == b'exact'
    if kind == 'file': path.rename(parent / 'retained'); path.write_bytes(b'exact')
    elif kind == 'parent': parent.rename(tmp_path / 'retained'); parent.mkdir(); path.write_bytes(b'exact')
    elif kind == 'symlink': path.rename(parent / 'retained'); path.symlink_to(parent / 'retained')
    else: path.write_bytes(b'other')
    with pytest.raises(ValueError): reader.verify()


@pytest.mark.parametrize('key', ['MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET', 'MODAL_CONFIG_PATH', 'MODAL_SERVER_URL',
    'MODAL_OVERRIDE_HEADERS', 'MODAL_OAUTH_REFRESH_TOKEN', 'MODAL_IS_REMOTE', 'MODAL_FUTURE_OVERRIDE', 'WANDB_API_KEY'])
@pytest.mark.parametrize('value', ['', 'synthetic'])
def test_override_presence_refused_before_sdk(monkeypatch, key, value):
    monkeypatch.setenv('MODAL_PROFILE', 'elvayu20'); monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match='override'): h.native_environment()


def observations():
    from tests.test_dropout_production_contract_v2 import ledger_raw
    raw = dict(identity=h.PROFILE, identity_after=h.PROFILE, apps='[]', ledger=ledger_raw().decode(), inventory='[]',
               wandb=json.dumps({'data': {'project': {'name': h.WB_PROJECT, 'access': 'PRIVATE'}}}))
    return {k: dict(raw=v, exit_code=0, workspace=h.PROFILE, observed_unix=1000,
                   identity_method='authenticated_fixed_project' if k == 'wandb' else 'same_client_WorkspaceNameLookup')
            for k, v in raw.items()}


@pytest.fixture
def dispatch_ctx(tmp_path):
    from campaigns.elva_20261127 import launch_dropout_v2 as prep
    from campaigns.elva_20261127 import dropout_production_contract_v2 as c
    out = tmp_path / h.OUT_REL; out.mkdir(parents=True)
    stage = tmp_path / 'stage'; stage.mkdir()
    tests = tmp_path / 'tests'; tests.mkdir()
    (tmp_path / 'fibroid').mkdir(); (tmp_path / 'campaigns/elva_20261127').mkdir(exist_ok=True)
    return dict(repo=tmp_path, root=stage, stage=stage, review_sha='a' * 64,
                review={'provenance': 'synthetic_fixture'}, records={}, evidence=h.ReadSet(),
                stage_namespace=h.tree(stage), preparation_namespace=h.tree(stage),
                test_namespace=h.tree(tests), source_files={}, deps={'prep': prep, 'c': c})


class Observer(h.InertObserver):
    def __init__(self, fault=None): self.calls = 0; self.fault = fault
    def collect(self):
        self.calls += 1; result = observations()
        if self.calls == 2:
            result['apps']['raw'] = json.dumps([{'app_id': 'ap-SYNTHETIC001', 'tasks': 0, 'state': 'active_or_unknown'}])
            if self.fault: self.fault(result)
        return result


class Backend(h.InertBackend):
    def __init__(self, ctx, primary=None, exit_error=False):
        self.ctx, self.primary, self.exit_error, self.calls = ctx, primary, exit_error, []
    def build(self, ctx):
        self.calls.append('build'); assert (ctx['repo'] / h.OUT_REL / 'ordinary_dropout_v2_host_attempt/CLAIM.json').is_file()
        if self.primary == 'build': raise RuntimeError('primary build')
    def context(self):
        owner = self
        class Manager:
            def __enter__(self): owner.calls.append('enter')
            def __exit__(self, typ, value, tb):
                owner.calls.append('exit')
                if owner.exit_error: raise OSError('secondary exit')
                return True  # must never suppress original failure
        return Manager()
    def app_id(self): return 'ap-SYNTHETIC001'
    def spawn(self, ctx):
        self.calls.append('spawn')
        root = ctx['repo'] / h.OUT_REL / 'ordinary_dropout_v2_host_attempt'
        assert (root / 'APP_ID.json').is_file() and (root / 'SPAWN_INTENT.json').is_file()
        if self.primary == 'spawn': raise RuntimeError('primary spawn unknown')
        if self.primary == 'call_id':
            class Call:
                @property
                def object_id(self): raise RuntimeError('primary call ID unknown')
            return Call()
        return types.SimpleNamespace(object_id='fc-SYNTHETIC001')


def test_one_spawn_durable_ids_and_no_retry(dispatch_ctx):
    backend = Backend(dispatch_ctx)
    result = h.exercise_inert(dispatch_ctx, backend, Observer(), now=lambda: 1000)
    assert backend.calls == ['build', 'enter', 'spawn', 'exit']
    assert result['synthetic'] is True and result['provider_activity_possible'] is False
    assert result['training_complete'] is False and result['remote_ledger_written_by_host'] is False
    backend2 = Backend(dispatch_ctx)
    with pytest.raises(FileExistsError): h.exercise_inert(dispatch_ctx, backend2, Observer(), now=lambda: 1000)
    assert backend2.calls == []


@pytest.mark.parametrize('primary', ['build', 'spawn', 'call_id'])
@pytest.mark.parametrize('exit_error', [False, True])
def test_primary_secondary_unknown_ids_preserved(dispatch_ctx, primary, exit_error):
    backend = Backend(dispatch_ctx, primary, exit_error)
    with pytest.raises(RuntimeError) as caught:
        h.exercise_inert(dispatch_ctx, backend, Observer(), now=lambda: 1000)
    assert caught.value.reconciliation_required and backend.calls.count('spawn') <= 1
    assert 'primary ' + ('call ID' if primary == 'call_id' else primary) in str(caught.value)
    if exit_error and primary != 'build': assert any('secondary exit' in n for n in caught.value.__notes__)
    assert caught.value.observed_ids['app_id'] == 'ap-SYNTHETIC001'
    root = dispatch_ctx['repo'] / h.OUT_REL / 'ordinary_dropout_v2_host_attempt'
    assert (root / 'CLAIM.json').is_file() and (root / 'FAILED_OR_UNCERTAIN.json').is_file()


@pytest.mark.parametrize('fault', ['foreign', 'owned_tasks', 'missing', 'blank', 'stale', 'future', 'private', 'used_output', 'identity', 'ledger'])
def test_raw_observation_guards(dispatch_ctx, fault):
    value = observations()
    if fault in ('foreign', 'owned_tasks'):
        value['apps']['raw'] = json.dumps([{'app_id': 'ap-SYNTHETIC001', 'tasks': 1 if fault == 'owned_tasks' else 0, 'state': 'active_or_unknown'}])
    elif fault == 'missing': value.pop('inventory')
    elif fault == 'blank': value['apps']['raw'] = ''
    elif fault == 'stale': value['apps']['observed_unix'] = 879
    elif fault == 'future': value['apps']['observed_unix'] = 1001
    elif fault == 'private': value['wandb']['raw'] = value['wandb']['raw'].replace('PRIVATE', 'PUBLIC')
    elif fault == 'used_output': value['inventory']['raw'] = json.dumps([{'path': h.PARENT + '/' + h.NAME, 'type': 2, 'size': 0}])
    elif fault == 'identity': value['apps']['identity_method'] = 'profile_echo'
    else: value['ledger']['raw'] += 'provider progress output'
    with pytest.raises(ValueError):
        h.validate_observations(value, dispatch_ctx, now=1000, owned_app='ap-SYNTHETIC001' if fault == 'owned_tasks' else None)


def test_empty_success_idle_is_valid(dispatch_ctx):
    assert h.validate_observations(observations(), dispatch_ctx, now=1000) == h.BASELINE


@pytest.mark.parametrize('where', ['CLAIM.json', 'APP_ID.json', 'FUNCTION_CALL_ID.json'])
def test_receipt_same_bytes_foreign_inode_never_adopted(dispatch_ctx, monkeypatch, where):
    prep = dispatch_ctx['deps']['prep']; original = prep.OwnedTree.write
    def replaced(self, path, raw):
        result = original(self, path, raw)
        if path.name == where:
            path.rename(path.with_name('retained_' + path.name)); path.write_bytes(raw)
        return result
    monkeypatch.setattr(prep.OwnedTree, 'write', replaced)
    backend = Backend(dispatch_ctx)
    with pytest.raises(ValueError): h.exercise_inert(dispatch_ctx, backend, Observer(), now=lambda: 1000)
    assert backend.calls.count('spawn') == (1 if where == 'FUNCTION_CALL_ID.json' else 0)
    root = dispatch_ctx['repo'] / h.OUT_REL / 'ordinary_dropout_v2_host_attempt'
    assert (root / where).read_bytes() == (root / ('retained_' + where)).read_bytes()
    assert not (root / 'FAILED_OR_UNCERTAIN.json').exists()


def test_preserved_claim_on_parent_fsync_failure(dispatch_ctx, monkeypatch):
    original = os.fsync
    def fail(fd):
        if os.fstat(fd).st_ino == (dispatch_ctx['repo'] / h.OUT_REL).stat().st_ino: raise OSError('parent fsync')
        original(fd)
    monkeypatch.setattr(os, 'fsync', fail); backend = Backend(dispatch_ctx)
    with pytest.raises(OSError, match='parent fsync'): h.exercise_inert(dispatch_ctx, backend, Observer(), now=lambda: 1000)
    assert backend.calls == [] and (dispatch_ctx['repo'] / h.OUT_REL / 'ordinary_dropout_v2_host_attempt').is_dir()


def test_freshness_after_intent_write_prevents_spawn(dispatch_ctx, monkeypatch):
    original = h.Attempt.write; clock = [1000]
    def slow(self, name, value):
        result = original(self, name, value)
        if name == 'SPAWN_INTENT.json': clock[0] = 1121
        return result
    monkeypatch.setattr(h.Attempt, 'write', slow); backend = Backend(dispatch_ctx)
    with pytest.raises(ValueError, match='Fresh'): h.exercise_inert(dispatch_ctx, backend, Observer(), now=lambda: clock[0])
    assert 'spawn' not in backend.calls


def test_live_entry_has_no_adapter_or_clock_override():
    import inspect
    assert list(inspect.signature(h.submit).parameters) == ['preparation', 'final_review', 'expected_sha']
    assert h.HOST_REL not in __import__('campaigns.elva_20261127.dropout_production_contract_v2', fromlist=['FILES']).FILES


def test_native_collection_retains_partial_read_failure_without_retry(monkeypatch):
    session = h.NativeSession({}); session.client = object(); calls = []
    monkeypatch.setattr(session, 'connect', lambda: None)
    def read(client, kind):
        assert client is session.client; calls.append(kind)
        if kind == 'ledger': raise OSError('inert ledger read failure')
        return observations()[kind]
    session.blocking_read = read
    with pytest.raises(OSError, match='inert ledger') as caught: session.collect()
    assert calls == ['identity', 'apps', 'ledger']
    assert caught.value.partial_observations == {k: observations()[k] for k in ('identity', 'apps')}


def test_native_spawn_has_no_long_file_gate_after_final_freshness(monkeypatch):
    called = []; session = types.SimpleNamespace(check_config=lambda: called.append('config'))
    backend = h.NativeBackend(session)
    backend.function = types.SimpleNamespace(spawn=lambda *args: called.append(('spawn', args)))
    def late(ctx): raise AssertionError('long file gate after final freshness')
    monkeypatch.setattr(h, 'verify_origins', late)
    backend.spawn({'records': {'production-review.json': b'{}'}})
    assert called == ['config', ('spawn', ('{}', h.sha(b'{}')))]


def test_native_app_iterator_stops_at_bound_not_after_exhaustion(monkeypatch):
    import asyncio
    session = h.NativeSession({}); consumed = []
    async def auth(client): return client
    session.authenticate = auth
    def rows():
        for i in range(10000):
            consumed.append(i)
            yield types.SimpleNamespace(app_id='ap-INERT'+str(i), n_running_tasks=0, state=1)
    async def apps(*args, **kwargs): return types.SimpleNamespace(apps=rows())
    session.api = types.SimpleNamespace(APP_STATE_STOPPED=1, AppListRequest=lambda **kw: kw)
    client = types.SimpleNamespace(_stub=types.SimpleNamespace(AppList=apps))
    with pytest.raises(ValueError, match='Bounded app'):
        asyncio.run(session.read_async(client, 'apps'))
    assert len(consumed) == 4097


@pytest.mark.parametrize('mode', ['ok', 'limit', 'timeout', 'nonzero'])
def test_bounded_local_process_uses_only_harmless_synthetic_text(tmp_path, mode):
    import sys
    script = {'ok': 'print("inert text")', 'limit': 'print("x"*5000)',
              'timeout': 'import time;time.sleep(2)', 'nonzero': 'import sys;sys.exit(3)'}[mode]
    argv = [sys.executable, '-I', '-B', '-c', script]
    if mode in ('limit', 'timeout'):
        with pytest.raises(ValueError): h._bounded_process(argv, cwd=tmp_path, timeout=.2, limit=1024)
    else:
        result = h._bounded_process(argv, cwd=tmp_path, timeout=2, limit=1024)
        assert result['exit_code'] == (3 if mode == 'nonzero' else 0)
        assert result['stdout'] == ('' if mode == 'nonzero' else 'inert text\n')


def test_wandb_observer_binds_fixed_bounded_child_without_network(monkeypatch):
    monkeypatch.setenv('MODAL_PROFILE', 'elvayu20'); calls = []
    def inert(argv, **kw):
        calls.append((argv, kw))
        return dict(exit_code=0, stderr='', stdout=observations()['wandb']['raw'])
    monkeypatch.setattr(h, '_bounded_process', inert)
    value = h.NativeSession({}).wandb_read()
    assert value['raw'] == observations()['wandb']['raw']
    assert calls == [([str(h.REPO / '.conda-env/bin/python'), '-I', '-B', '-c', h.WB_READ_SCRIPT],
                      dict(cwd=h.REPO, timeout=40, limit=h.MAX_BYTES))]


def test_native_read_authenticates_same_client_and_exact_volume_operations():
    import asyncio
    calls = []; session = h.NativeSession({}); client = object()
    async def auth(value): assert value is client; calls.append('auth'); return value
    session.authenticate = auth
    class Volume:
        @classmethod
        def from_name(cls, name, **kw):
            assert name == h.OUTPUT_VOLUME and kw == dict(environment_name='main', client=client, create_if_missing=False)
            calls.append('volume'); return cls()
        async def read_file(self, path):
            assert path == h.LEDGER; yield b'  exact '; yield b'raw\n'
        async def iterdir(self, path, recursive):
            assert path == h.PARENT and recursive is False
            if False: yield
    session.volume_type = Volume
    assert asyncio.run(session.read_async(client, 'ledger'))['raw'] == '  exact raw\n'
    assert json.loads(asyncio.run(session.read_async(client, 'inventory'))['raw']) == []
    assert calls == ['auth', 'volume', 'auth', 'volume']


def test_partial_observations_are_persisted_without_provider(dispatch_ctx):
    class Broken(h.InertObserver):
        def collect(self):
            error = OSError('inert interrupted read'); error.partial_observations = {'apps': observations()['apps']}
            raise error
    backend = Backend(dispatch_ctx)
    with pytest.raises(OSError): h.exercise_inert(dispatch_ctx, backend, Broken(), now=lambda: 1000)
    packet = json.loads((dispatch_ctx['repo'] / h.OUT_REL / 'ordinary_dropout_v2_host_attempt/FAILED_OR_UNCERTAIN.json').read_bytes())
    assert backend.calls == [] and packet['partial_observations'] == {'apps': observations()['apps']}

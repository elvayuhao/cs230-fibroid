"""Actual local staged bytes with inert SDK only; no production evidence."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tests.test_dropout_live_submission_v2 import h, REPO, collection_fixture
from campaigns.elva_20261127 import launch_dropout_v2 as prep
from campaigns.elva_20261127 import dropout_production_contract_v2 as c
from tests.test_dropout_production_contract_v2 import review as production_review, proposal


@pytest.fixture(scope='module')
def candidate(tmp_path_factory):
    repo = tmp_path_factory.mktemp('live_v2_candidate') / 'repo'; repo.mkdir()
    out = repo / h.OUT_REL; out.mkdir(parents=True)
    for folder in ('tests', 'fibroid', 'campaigns/elva_20261127'):
        for source in sorted((REPO / folder).glob('*.py')):
            destination = repo / source.relative_to(REPO); destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    metadata = [h.FROZEN_RECEIPT]
    metadata += [h.OUT_REL + '/' + n for n in (
        'dropout_smoke_v1_supervisor_review.json', 'remote/dropout_smoke_v1/SMOKE_COMPLETE.json',
        'ordinary_dropout_v1_cloud_failure_readback_20261202.json', 'dropout_runtime_probe_v1_actual_readback_20261203.json',
        'dropout_runtime_probe_v1_independent_acceptance_20261203.json', 'budget_authorization_200_20261202.json',
        'budget200_actual_independent_review_20261203.json')]
    for name in metadata:
        destination = repo / name; destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((REPO / name).read_bytes())
    destination = out / 'synthetic_preparation'
    prep.prepare_offline(destination=destination, checkout_root=REPO, evidence_root=REPO)
    manifest = json.loads((destination / 'PREPARATION_ONLY.json').read_bytes())
    hosts = {n: (repo / n).read_bytes() for n in h.HOST_FILES}
    values = {'host-source.tar.gz': prep.archive_bytes(hosts), 'resource-proposal.json': h.encoded(proposal())}
    sources = {p.relative_to(repo).as_posix(): h.sha(p.read_bytes()) for folder in ('campaigns/elva_20261127', 'fibroid')
               for p in (repo / folder).glob('*.py')}
    tests = {p.relative_to(repo).as_posix(): h.sha(p.read_bytes()) for p in (repo / 'tests').glob('*.py')}
    collection, run, xml, _, _ = collection_fixture(repo, tests, sources)
    values.update({'collection.json': h.encoded(collection), 'test-run.json': h.encoded(run), 'full-tests.xml': xml})
    note = dict(schema='dropout_v2_independent_complete_source_review_v1', status='independent_source_resource_review_passed',
        provenance='synthetic_fixture', source_files=sources, test_files=tests,
        host_files={n: h.sha(v) for n, v in hosts.items()}, packaging_source_files=manifest['packaging_source_files'],
        artifact_hashes={n: h.sha(v) for n, v in values.items()}, image_archive_sha256=manifest['archive_sha256'])
    values['source-review.json'] = h.encoded(note)
    production = production_review(); production.update(source_files=manifest['source_files'],
        packaging_source_files=manifest['packaging_source_files'],
        packaging_helper_sha256=manifest['packaging_source_files']['campaigns/elva_20261127/dropout_packaging_contract_v2.py'],
        tests_passed=len(collection['nodeids']), test_report_sha256=h.sha(xml),
        immutable_archive_sha256=manifest['archive_sha256'], independent_source_review_sha256=h.sha(values['source-review.json']))
    values['production-review.json'] = h.encoded(production)
    for name, raw in values.items(): (destination / name).write_bytes(raw)
    origin = repo / '.conda-env/lib/python3.11/site-packages/modal/__init__.py'
    origin.parent.mkdir(parents=True); origin.write_bytes(b'# inert SDK origin fixture, never imported\n')
    final = dict(schema='dropout_v2_host_final_review_v1', execution=h.NAME, job=h.JOB,
        status='independently_reviewed_for_one_v2_dispatch', preparation=destination.name, provenance='synthetic_fixture',
        files={n: h.sha(v) for n, v in values.items()}, manifest_sha256=h.sha((destination / 'PREPARATION_ONLY.json').read_bytes()),
        sdk_binding={'version': '1.6.3', 'origin': str(origin), 'origin_sha256': h.sha(origin.read_bytes())})
    final_path = out / 'synthetic_final.json'; final_path.write_bytes(h.encoded(final))
    return dict(repo=repo, root=destination, review=final_path, sha=h.sha(final_path.read_bytes()))


def test_actual_full29_and_separate3host_binding(candidate):
    ctx = h._candidate(candidate['root'], candidate['review'], candidate['sha'], repo=candidate['repo'])
    assert len(ctx['manifest']['packaging_source_files']) == 29 and len(h.HOST_FILES) == 3
    assert ctx['review']['provenance'] == 'synthetic_fixture'
    assert h.HOST_REL not in ctx['manifest']['packaging_source_files']
    h.rebind(ctx)


CHILD = r'''
import importlib.util,importlib.abc,json,sys,types
from pathlib import Path
repo,root,review=map(Path,sys.argv[1:4]);digest,mode=sys.argv[4:6]
spec=importlib.util.spec_from_file_location('actual_v2_host',repo/'campaigns/elva_20261127/dropout_live_submission_v2.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname=='modal' or fullname.startswith('modal.'):
            raise ImportError('NO_REAL_MODAL_IMPORT')
sys.meta_path.insert(0,NoModal())
ctx=h._candidate(root,review,digest,repo=repo)
h.staged_dependencies(ctx)
assert 'modal' not in sys.modules
if mode=='wrapper':
    calls=[]
    class Image:
        @classmethod
        def debian_slim(cls,**kw):return cls()
        def pip_install(self,*a):return self
        def env(self,*a):return self
        def add_local_file(self,*a):calls.append(a);return self
    class Volume:
        @classmethod
        def from_name(cls,name):return cls()
        def with_mount_options(self,**kw):assert kw=={'read_only':True};return self
    class Function:
        def __init__(self,f):self.f=f
        def get_raw_f(self):return self.f
    class App:
        def __init__(self,name,**kw):assert kw=={'include_source':False};self.name=name
        def function(self,**kw):
            assert kw['timeout']==79740 and kw['startup_timeout']==300 and kw['retries']==0
            assert kw['gpu']=='A10G' and kw['cpu']==(4,4) and kw['memory']==(16384,16384)
            return Function
    sdk=types.ModuleType('modal');sdk.App=App;sdk.Image=Image;sdk.Volume=Volume
    sdk.Secret=types.SimpleNamespace(from_name=lambda n: n);sdk.is_local=lambda:True
    sys.modules['modal']=sdk # INERT module only, never import/remove an installed SDK
    session=types.SimpleNamespace(connect=lambda:None,blocking_auth=lambda c:None,client=object())
    backend=h.NativeBackend(session);backend.build(ctx)
    assert len(calls)==len(ctx['payloads'])
    assert len([a for a in calls if '/resource-evidence/' in a[1]])==5
    h.verify_origins(ctx)
print('ACTUAL_STAGE_INERT_ONLY_'+mode)
'''


@pytest.mark.parametrize('mode', ['scientific', 'wrapper'])
def test_fresh_no_modal_science_separate_actual_local_wrapper(candidate, mode):
    result = subprocess.run([sys.executable, '-I', '-B', '-c', CHILD, str(candidate['repo']), str(candidate['root']),
        str(candidate['review']), candidate['sha'], mode], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'ACTUAL_STAGE_INERT_ONLY_' + mode


def test_real_entry_refuses_synthetic_before_provider(candidate, monkeypatch):
    monkeypatch.setattr(h, 'REPO', REPO)
    monkeypatch.setenv('MODAL_PROFILE', h.PROFILE)
    # The real boundary does not accept caller repo roots or synthetic contexts.
    with pytest.raises(ValueError, match='Fixed own output'):
        h.submit(candidate['root'], candidate['review'], candidate['sha'])


NATIVE_CHILD = CHILD.split("if mode=='wrapper':")[0] + r'''
import os
from synchronicity import Synchronizer
from google.protobuf.empty_pb2 import Empty
sync=Synchronizer();auth=[];loads=[]
class Client:
    def __init__(self):self._stub=self
    @classmethod
    async def from_env(cls):
        auth.append('client');return cls()
    async def WorkspaceNameLookup(self,request,**kw):
        assert kw==dict(retry=None,timeout=3);auth.append(('workspace',id(self)))
        return types.SimpleNamespace(username='foreign' if mode=='foreign' else 'elvayu20')
class Config:
    def get(self,key):
        if key=='server_url':return 'https://foreign.invalid' if mode=='server' else h.SERVER
        if key=='override_headers':return {'x':'bad'} if mode=='headers' else {}
        raise AssertionError(key)
def module(name,**attrs):
    value=types.ModuleType(name);value.__dict__.update(attrs);sys.modules[name]=value;return value
origin=Path(ctx['review']['sdk_binding']['origin'])
sdk=types.ModuleType('modal');sdk.__file__=str(origin);sdk.__version__='wrong' if mode=='version' else '1.6.3'
def load(name):
    assert name=='modal';loads.append(name)
    module('modal.client',_Client=Client);module('modal.volume',_Volume=object)
    module('modal.config',config=Config());module('modal._utils.async_utils',synchronizer=sync)
    module('modal_proto',api_pb2=types.SimpleNamespace())
    return sdk
h.importlib.metadata.distribution=lambda name:types.SimpleNamespace(version='1.6.3',locate_file=lambda p:origin)
h.importlib.import_module=load
os.environ['MODAL_PROFILE']='elvayu20';os.environ['MODAL_ENVIRONMENT']='main'
session=h.NativeSession(ctx)
try:session.connect()
except ValueError:
    assert mode in ('foreign','version','server','headers')
    if mode!='foreign':assert auth==[]
else:
    assert mode=='ok' and auth[0]=='client' and len(auth)==2
    session.blocking_auth(session.client)
    assert len(auth)==3 and auth[1]==auth[2] # SAME client, not profile echo
    calls=[];backend=h.NativeBackend(session)
    backend.app=types.SimpleNamespace(run=lambda **kw:calls.append(kw))
    backend.context()
    assert calls==[dict(client=session.client,detach=True,interactive=False,environment_name='main')]
assert loads==['modal']
print('NATIVE_PATH_INERT_ONLY_'+mode)
'''


@pytest.mark.parametrize('mode', ['ok', 'foreign', 'version', 'server', 'headers'])
def test_actual_lazy_client_auth_config_with_inert_sdk_only(candidate, mode):
    result = subprocess.run([sys.executable, '-I', '-B', '-c', NATIVE_CHILD, str(candidate['repo']),
        str(candidate['root']), str(candidate['review']), candidate['sha'], mode],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'NATIVE_PATH_INERT_ONLY_' + mode


def test_preparation_root_late_extra_is_not_accepted(candidate):
    ctx = h._candidate(candidate['root'], candidate['review'], candidate['sha'], repo=candidate['repo'])
    extra = candidate['root'] / 'unexpected_late_record.json'
    extra.write_bytes(b'foreign evidence retained')
    with pytest.raises(ValueError, match='Preparation'): h.rebind(ctx)
    assert extra.read_bytes() == b'foreign evidence retained'

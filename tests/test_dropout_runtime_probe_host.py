"""Host tests: actual copied source/archive bytes, synthetic evidence and adapters.

Fake2144case XML is deliberately a fixture, NEVER the real launch suite. No live
SDK import/build/spawn/volume/ledger/MRI access is performed by these tests.
"""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET

import pytest

from campaigns.elva_20261127 import dropout_runtime_probe_host as h
from campaigns.elva_20261127 import dropout_runtime_probe_worker as w
from campaigns.elva_20261127 import dropout_runtime_probe_wrapper as m


@pytest.fixture
def candidate(tmp_path,monkeypatch):
    real=h.REPO; repo=tmp_path/'own_checkout'; repo.mkdir()
    failed_raw=(real/h.FROZEN_REVIEW_REL).read_bytes()
    frozen=json.loads(failed_raw)['source_and_test_files_after']
    names=set(frozen)|set(h.source_values(real))|{m.WRAPPER_REL,h.HOST_REL,h.TEST_REL,h.FROZEN_REVIEW_REL}
    names.update(p.relative_to(real).as_posix() for p in (real/'tests').rglob('*.py'))
    for name in names:
        p=repo/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes((real/name).read_bytes())
    out=repo/'campaigns/elva_20261127/run_outputs'; out.mkdir(exist_ok=True)
    monkeypatch.setattr(h,'REPO',repo); monkeypatch.setattr(h,'OUT',out)
    monkeypatch.setattr(h,'ATTEMPT',out/'dropout_runtime_probe_v1_host_attempt')
    prep=out/'synthetic_candidate'; manifest=h.prepare(prep)
    values=h.source_values(repo)
    suite=ET.Element('testsuites'); child=ET.SubElement(suite,'testsuite',tests='2144',failures='0',errors='0',skipped='0')
    for i in range(2144): ET.SubElement(child,'testcase',classname='synthetic_fixture_not_production',name=str(i))
    full_xml=ET.tostring(suite)
    (prep/'full-tests.xml').write_bytes(full_xml)
    sources={**values,m.WRAPPER_REL:(repo/m.WRAPPER_REL).read_bytes(),h.HOST_REL:(repo/h.HOST_REL).read_bytes()}
    sr=dict(schema='metadata_probe_source_review_v1',status='review_passed',execution=w.NAME,
        source_files={n:w.sha(raw) for n,raw in sources.items()},test_files=h.test_file_map(),
        full_suite_command=['.conda-env/bin/python','-m','pytest','tests'],
        full_test_report_sha256=w.sha(full_xml),frozen_failed_review_sha256=h.FROZEN_REVIEW_SHA)
    sr_raw=h.raw_json(sr); (prep/'source-review.json').write_bytes(sr_raw)
    wr=dict(schema='dropout_metadata_probe_review_v1',execution=w.NAME,job=w.JOB,
        resources=copy.deepcopy(w.RESOURCES),reservation_max_usd=1.0,baseline_ledger_sha256=w.BASELINE_LEDGER_SHA,
        failed_v1_record_sha256=w.FAILED_RECORD_SHA,scope='new_runtime_metadata_only_no_v1_reconstruction',
        source_files=manifest['source_files'],source_archive_sha256=manifest['archive_sha256']['worker'],
        full_test_report_sha256=w.sha(full_xml),source_review_sha256=w.sha(sr_raw),tests_passed=2144)
    wr_raw=h.raw_json(wr); (prep/'worker-review.json').write_bytes(wr_raw)
    cr=dict(schema='dropout_metadata_probe_control_review_v1',execution=w.NAME,job=w.JOB,
        worker_review_sha256=w.sha(wr_raw),source_archive_sha256=manifest['archive_sha256']['worker'],
        wrapper_sha256=h.WRAPPER_SHA,full_test_report_sha256=w.sha(full_xml),source_review_sha256=w.sha(sr_raw))
    (prep/'control-review.json').write_bytes(h.raw_json(cr))
    evidence=['worker-source.tar.gz','control-source.tar.gz','host-source.tar.gz','worker-review.json',
              'control-review.json','source-review.json','full-tests.xml','PREPARATION_ONLY.json']
    sdk_origin=repo/'.conda-env/lib/python3.11/site-packages/modal/__init__.py'
    sdk_origin.parent.mkdir(parents=True); sdk_origin.write_text('# inert SDK fixture only\n')
    cli=repo/'.conda-env/bin/modal'; cli.parent.mkdir(parents=True)
    cli.write_bytes((real/'.conda-env/bin/modal').read_bytes())
    launch=dict(schema='metadata_probe_launch_review_v1',execution=w.NAME,job=w.JOB,
        status='reviewed_for_one_metadata_dispatch',files={n:w.sha((prep/n).read_bytes()) for n in evidence},
        sdk_binding=dict(version='1.6.3',origin=str(sdk_origin),origin_sha256=w.sha(sdk_origin.read_bytes()),
                         cli_sha256=w.sha(cli.read_bytes())))
    launch_path=out/'SYNTHETIC_launch_review.json'; launch_path.write_bytes(h.raw_json(launch))
    ledger=(real/'campaigns/elva_20261127/run_outputs/20261202_user_total_200_execution/20261202_user_total_200_amendment/candidate.json').read_text()
    return dict(repo=repo,out=out,prep=prep,review=launch_path,sha=w.sha(launch_path.read_bytes()),
                ledger_raw=ledger,sdk_origin=sdk_origin,synthetic=True)


def observations(candidate,*,owned=False,stamp=1000):
    raw=dict(profile=h.PROFILE+'\n',apps=json.dumps([{'app_id':'ap-SYNTHETIC001','state':'ephemeral','tasks':'0'}] if owned else []),
             ledger=candidate['ledger_raw'],inventory=json.dumps([{'filename':'elva_campaign_20261127/ordinary_dropout_v1',
                                                             'type':'dir','size':0}]))
    result={k:dict(operation=op,exit_code=0,stdout=raw[k],stderr='',observed_unix=stamp,
                   workspace=h.PROFILE,identity_method='WorkspaceNameLookup:same_client')
            for k,op in h.observation_operations().items()}
    result['profile_after']=copy.deepcopy(result['profile'])
    return result


class Observer(h.SyntheticObserver):
    def __init__(self,candidate,second=None): self.candidate=candidate; self.calls=0; self.second=second
    def collect(self):
        self.calls+=1
        if self.calls==2 and self.second is not None: return self.second
        return observations(self.candidate,owned=self.calls>1)


class Backend(h.SyntheticBackend):
    def __init__(self,mode=None): self.calls=[]; self.mode=mode; self.id=None; self.mutate=None
    def build(self,ctx):
        self.calls.append('build')
        assert (h.ATTEMPT/'CLAIM.json').is_file()
        if self.mutate: self.mutate(ctx)
        if self.mode=='build_fail': raise RuntimeError('synthetic build failure')
    @contextmanager
    def context(self):
        self.calls.append('enter'); self.id='ap-SYNTHETIC001'
        if self.mode=='entry_fail': raise RuntimeError('synthetic entry failure')
        yield self
        self.calls.append('exit')
        if self.mode=='exit_fail': raise RuntimeError('synthetic exit failure')
        if 'spawn' in self.calls: assert (h.ATTEMPT/'FUNCTION_CALL_ID.json').is_file()
    def app_id(self): return 'BAD-APP' if self.mode=='bad_app' else self.id
    def spawn(self,ctx):
        self.calls.append('spawn')
        assert json.loads((h.ATTEMPT/'APP_ID.json').read_text())['app_id']=='ap-SYNTHETIC001'
        assert (h.ATTEMPT/'PRESPAWN_OBSERVATION.json').is_file()
        assert (h.ATTEMPT/'DISPATCH_STARTED.json').is_file()
        if self.mode=='spawn_fail': raise RuntimeError('synthetic unknown spawn outcome')
        if self.mode=='call_property_fail':
            class Unknown:
                @property
                def object_id(self): raise RuntimeError('synthetic call ID unavailable')
            return Unknown()
        return types.SimpleNamespace(object_id='bad-call' if self.mode=='bad_call' else 'fc-SYNTHETIC001')


def run(candidate,backend=None,observer=None):
    return h.exercise_synthetic(candidate['prep'],candidate['review'],candidate['sha'],
        backend=backend or Backend(),observer=observer or Observer(candidate),now=lambda:1000)


def test_actual_prepare_byte_roundtrip_and_all_gates(candidate):
    ctx=h.validate_candidate(candidate['prep'],candidate['review'],candidate['sha'])
    assert len(ctx['values'])==49 and len(ctx['hosts'])==2
    before={p:p.read_bytes() for p in candidate['prep'].rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='already exists'): h.prepare(candidate['prep'])
    assert all(p.read_bytes()==raw for p,raw in before.items())


def test_once_durable_app_then_call_before_context_exit(candidate):
    backend=Backend(); observer=Observer(candidate)
    result=run(candidate,backend,observer)
    assert backend.calls==['build','enter','spawn','exit'] and observer.calls==2
    assert result['status']=='synthetic_dispatch_pending_only' and result['synthetic'] is True
    assert result['provider_activity_possible'] is False and result['training_complete'] is False
    assert result['remote_ledger_written_by_host'] is False
    claim=(h.ATTEMPT/'CLAIM.json').read_bytes()
    duplicate=Backend()
    with pytest.raises(ValueError,match='already claimed'): run(candidate,duplicate)
    assert duplicate.calls==[] and (h.ATTEMPT/'CLAIM.json').read_bytes()==claim


@pytest.mark.parametrize('mode',['build_fail','entry_fail','bad_app','spawn_fail','call_property_fail','bad_call','exit_fail'])
def test_uncertain_outcome_retains_claim_and_observed_ids_no_retry(candidate,mode):
    backend=Backend(mode)
    with pytest.raises((RuntimeError,ValueError)) as error: run(candidate,backend)
    failure=json.loads((h.ATTEMPT/'SUBMISSION_FAILED_OR_UNCERTAIN.json').read_text())
    assert failure['status']=='reconcile_without_retry' and failure['training_complete'] is False
    assert backend.calls.count('spawn')<=1
    assert failure['dispatch_started']==('spawn' in backend.calls)
    if mode not in ('build_fail','bad_app'): assert failure['observed_app_id']=='ap-SYNTHETIC001'
    if mode=='bad_call': assert failure['observed_call_id']=='bad-call'
    if mode=='exit_fail':
        assert failure['observed_call_id']=='fc-SYNTHETIC001'
        assert (h.ATTEMPT/'FUNCTION_CALL_ID.json').is_file()
    assert any('Observed diagnostic IDs' in n for n in error.value.__notes__)
    assert not (h.ATTEMPT/'DISPATCH_RETURNED.json').exists()


@pytest.mark.parametrize('target',['APP_ID.json','FUNCTION_CALL_ID.json','SUBMISSION_FAILED_OR_UNCERTAIN.json'])
def test_persistence_failures_preserve_ids_and_primary_error(candidate,monkeypatch,target):
    original=h.receipt
    def failing(path,value):
        if path.name==target: raise OSError('synthetic fsync failure')
        return original(path,value)
    monkeypatch.setattr(h,'receipt',failing)
    backend=Backend('spawn_fail' if target.startswith('SUBMISSION') else None)
    with pytest.raises((OSError,RuntimeError)) as exc: run(candidate,backend)
    if target=='APP_ID.json': assert 'spawn' not in backend.calls
    else: assert backend.calls.count('spawn')==1
    if target=='FUNCTION_CALL_ID.json': assert any('fc-SYNTHETIC001' in n for n in exc.value.__notes__)
    if target.startswith('SUBMISSION'):
        assert str(exc.value)=='synthetic unknown spawn outcome'
        assert any('Secondary persistence' in n for n in exc.value.__notes__)
    assert (h.ATTEMPT/'CLAIM.json').is_file()


@pytest.mark.parametrize('kind',['blank','bad_json','failed','profile','foreign_active','missing_tasks',
    'stale','future','old_budget','used_output','used_control','listing_missing','wrong_command','owned_active'])
def test_raw_live_observation_guards(candidate,kind):
    obs=observations(candidate)
    if kind=='blank': obs['apps']['stdout']=''
    elif kind=='bad_json': obs['apps']['stdout']='not json'
    elif kind=='failed': obs['apps']['exit_code']=1
    elif kind=='profile': obs['profile']['stdout']='Kuba'
    elif kind=='foreign_active': obs['apps']['stdout']=json.dumps([{'app_id':'ap-FOREIGN0001','state':'ephemeral','tasks':'1'}])
    elif kind=='missing_tasks': obs['apps']['stdout']=json.dumps([{'app_id':'ap-FOREIGN0001','state':'stopped'}])
    elif kind=='stale': obs['ledger']['observed_unix']=800
    elif kind=='future': obs['ledger']['observed_unix']=1001
    elif kind=='old_budget':
        ledger=json.loads(obs['ledger']['stdout']); ledger['authorized_total_usd']=100
        obs['ledger']['stdout']=json.dumps(ledger)
    elif kind in ('used_output','used_control'):
        name=w.NAME+('_control' if kind=='used_control' else '')
        obs['inventory']['stdout']=json.dumps([{'filename':'elva_campaign_20261127/'+name,'type':'dir','size':0}])
    elif kind=='listing_missing': obs['inventory']['stdout']='{}'
    elif kind=='wrong_command': obs['apps']['operation']=['echo','[]']
    else: obs['apps']['stdout']=json.dumps([{'app_id':'ap-SYNTHETIC001','state':'ephemeral','tasks':'1'}])
    with pytest.raises(ValueError): h.validate_observation(obs,now=1000,owned_app='ap-SYNTHETIC001')


def test_successful_empty_apps_is_valid_without_fabricated_smoke(candidate):
    obs=observations(candidate)
    assert json.loads(obs['apps']['stdout'])==[]
    assert h.validate_observation(obs,now=1000)==w.BASELINE_LEDGER_SHA


@pytest.mark.parametrize('target',['full-tests.xml','worker-source.tar.gz','control-source.tar.gz',
    'host-source.tar.gz','worker-review.json','control-review.json','source-review.json'])
def test_actual_evidence_drift_before_build_and_again_after_build(candidate,target):
    path=candidate['prep']/target; before=path.read_bytes()
    backend=Backend(); backend.mutate=lambda ctx:path.write_bytes(before+b'\n')
    with pytest.raises(ValueError,match='evidence bytes changed'): run(candidate,backend)
    assert backend.calls==['build','enter']
    assert (h.ATTEMPT/'APP_ID.json').is_file() and not (h.ATTEMPT/'DISPATCH_STARTED.json').exists()
    new=Backend()
    with pytest.raises(ValueError): run(candidate,new)
    assert new.calls==[]


@pytest.mark.parametrize('kind',['claim','app_receipt','host_source','test_source','scientific_source','stage_alias','stage_extra'])
def test_late_owner_and_actual_source_drift_prevents_spawn(candidate,kind):
    backend=Backend()
    def mutate(ctx):
        if kind=='claim':
            (h.ATTEMPT/'CLAIM.json').write_text('{}')
        elif kind=='app_receipt':
            (h.ATTEMPT/'APP_ID.json').write_text('foreign race')
        elif kind in ('host_source','test_source','scientific_source'):
            name={'host_source':h.HOST_REL,'test_source':h.TEST_REL,'scientific_source':'fibroid/model.py'}[kind]
            p=candidate['repo']/name; p.write_bytes(p.read_bytes()+b'\n')
        elif kind=='stage_extra': (candidate['prep']/'source/extra.py').write_text('x=1')
        else:
            p=candidate['prep']/'source/fibroid/model.py'; saved=p.with_name('retained.py')
            p.rename(saved); p.symlink_to(saved)
    backend.mutate=mutate
    with pytest.raises((ValueError,FileExistsError)): run(candidate,backend)
    assert 'spawn' not in backend.calls
    if kind=='claim':
        # Never append to a foreign-owned journal, even to report its failure.
        assert (h.ATTEMPT/'CLAIM.json').read_text()=='{}'
        assert not (h.ATTEMPT/'SUBMISSION_FAILED_OR_UNCERTAIN.json').exists()
    else:
        assert (h.ATTEMPT/'SUBMISSION_FAILED_OR_UNCERTAIN.json').is_file()


def test_refresh_after_build_blocks_foreign_new_job(candidate):
    obs=observations(candidate,owned=True)
    rows=json.loads(obs['apps']['stdout']); rows.append({'app_id':'ap-FOREIGN0001','state':'ephemeral','tasks':'1'})
    obs['apps']['stdout']=json.dumps(rows)
    backend=Backend()
    with pytest.raises(ValueError,match='Foreign active'): run(candidate,backend,Observer(candidate,obs))
    assert 'spawn' not in backend.calls and (h.ATTEMPT/'APP_ID.json').is_file()


def test_native_observer_fixed_read_only_operations_with_inert_session(candidate,monkeypatch):
    expected=observations(candidate); calls=[]
    def fake(self,key):
        calls.append(key)
        return copy.deepcopy(expected[key])
    monkeypatch.setenv('MODAL_PROFILE',h.PROFILE)
    monkeypatch.setattr(h.NativeSession,'read',fake)
    got=h.NativeObserver(h.NativeSession({})).collect()
    assert calls==list(h.observation_operations())+['profile']
    assert h.validate_observation(got,now=1000)==w.BASELINE_LEDGER_SHA
    assert not any('put' in op or 'run' in op for op in calls)
    saved=list(candidate['out'].glob('runtime_probe_readonly_observation_*.json'))
    assert len(saved)==1
    packet=json.loads(saved[0].read_text())
    assert packet['observations']==got and packet['status']=='raw_unvalidated'
    assert packet['paid_job_submitted'] is False and packet['ledger_written'] is False


@pytest.mark.parametrize('secondary',[False,True])
def test_native_observer_read_failure_preserves_partial_raw_and_original(candidate,monkeypatch,secondary):
    calls=[];original=RuntimeError('synthetic read interruption')
    def fake(self,key):
        calls.append(key)
        if len(calls)==2: raise original
        return observations(candidate)['profile']
    monkeypatch.setenv('MODAL_PROFILE',h.PROFILE)
    monkeypatch.setattr(h.NativeSession,'read',fake)
    if secondary:
        def failed_receipt(*args): raise OSError('synthetic disk error')
        monkeypatch.setattr(h,'receipt',failed_receipt)
    with pytest.raises(RuntimeError) as caught: h.NativeObserver(h.NativeSession({})).collect()
    assert caught.value is original and not h.ATTEMPT.exists() and len(calls)==2
    saved=list(candidate['out'].glob('runtime_probe_readonly_observation_*.json'))
    if secondary:
        assert not saved and any('Secondary observation preservation' in x for x in original.__notes__)
    else:
        packet=json.loads(saved[0].read_text())
        assert packet['status']=='read_failed' and set(packet['observations'])=={'profile'}
        assert packet['error']=='synthetic read interruption'


@pytest.mark.parametrize('mode',['ok','too_large','timeout','nonzero'])
def test_real_bounded_subprocess_only_synthetic_local_text(tmp_path,monkeypatch,mode):
    monkeypatch.setattr(h,'REPO',tmp_path)
    script={'ok':'print("fixture")','too_large':'print("x"*20000)',
            'timeout':'import time;time.sleep(2)','nonzero':'import sys;sys.exit(3)'}[mode]
    argv=[sys.executable,'-I','-c',script]
    if mode in ('too_large','timeout'):
        with pytest.raises(ValueError): h.bounded_command(argv,timeout=.15,limit=1024)
    else:
        result=h.bounded_command(argv,timeout=2,limit=1024)
        assert result['exit_code']==(3 if mode=='nonzero' else 0)
        assert result['argv']==argv


def test_synthetic_api_cannot_use_native_backend(candidate):
    with pytest.raises(ValueError,match='Inert typed'):
        h.exercise_synthetic(candidate['prep'],candidate['review'],candidate['sha'],
            backend=h.NativeBackend(),observer=Observer(candidate),now=lambda:1000)
    assert not h.ATTEMPT.exists()


NATIVE_CHILD=r'''
import ast,importlib,os,sys,types
from synchronicity import Synchronizer
from google.protobuf.empty_pb2 import Empty
from pathlib import Path
repo,prep,review=map(Path,sys.argv[1:4]);digest,mode=sys.argv[4:6]
sys.path.insert(0,str(repo));sys.dont_write_bytecode=True
from campaigns.elva_20261127 import dropout_runtime_probe_host as h
h.REPO=repo;h.OUT=prep.parent;h.ATTEMPT=prep.parent/'unused_attempt'
ctx=h.validate_candidate(prep,review,digest)
# Reuse only the inert SDK class AST, not a real SDK or test-module execution.
tree=ast.parse((repo/'tests/test_dropout_runtime_probe_wrapper.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SDK')
namespace={'Path':Path,'types':types};exec(compile(ast.Module(body=[node],type_ignores=[]),'inert_sdk','exec'),namespace)
sdk=namespace['SDK'](); sdk.__version__='1.6.3';sdk.__file__=ctx['review']['sdk_binding']['origin']
loads=[]
sync=Synchronizer(); auth=[]
class Client:
    def __init__(self): self._stub=self
    @classmethod
    async def from_env(cls):
        auth.append('client')
        if mode=='client_timeout': await h.asyncio.sleep(1)
        return cls()
    async def WorkspaceNameLookup(self,request,**kw):
        assert kw==dict(retry=None,timeout=3);auth.append('workspace')
        return types.SimpleNamespace(username='Kuba' if mode=='foreign_workspace' else 'elvayu20')
public_client=sync.create_blocking(Client)
class Config:
    def get(self,key):
        if key=='override_headers': return {'unsafe':'x'} if mode=='config_headers' else {}
        if key=='server_url': return 'https://foreign.invalid' if mode=='config_server' else h.SERVER_URL
        raise AssertionError(key)
def module(name,**attrs):
    m=types.ModuleType(name);m.__dict__.update(attrs);sys.modules[name]=m
def load(name):
    assert name=='modal'; loads.append(name)
    module('modal.client',_Client=Client)
    module('modal.volume',_Volume=object)
    module('modal.config',config=Config())
    module('modal._utils.async_utils',synchronizer=sync)
    module('modal_proto',api_pb2=types.SimpleNamespace())
    return sdk
origin=Path(sdk.__file__)
h.importlib.metadata.distribution=lambda name:types.SimpleNamespace(version='1.6.3',locate_file=lambda x:origin)
h.importlib.import_module=load
os.environ['MODAL_PROFILE']='elvayu20';os.environ['MODAL_ENVIRONMENT']='main'
if mode=='wrong_profile': os.environ['MODAL_PROFILE']='Kuba'
elif mode=='version': sdk.__version__='wrong'
elif mode=='sdk_hash': origin.write_text('drift')
elif mode=='module_origin': h.wrapper.__file__='/UNREVIEWED/wrapper.py'
elif mode=='preloaded': sys.modules['modal']=types.ModuleType('modal')
session=h.NativeSession(ctx);backend=h.NativeBackend(session)
if mode=='client_timeout':
    actual_wait=h.asyncio.wait_for
    async def short_wait(awaitable,timeout):
        assert timeout==40
        return await actual_wait(awaitable,timeout=.01)
    h.asyncio.wait_for=short_wait
try: backend.build(ctx)
except (ValueError,TimeoutError):
    assert mode!='ok'
    assert sdk.calls==[]
    if mode not in ('version','foreign_workspace','config_headers','config_server','client_timeout'): assert loads==[]
    if mode in ('config_headers','config_server'): assert auth==[]
    if mode=='client_timeout': assert auth==['client']
else:
    assert mode=='ok' and loads==['modal']
    assert len(sdk.files)==50
    assert backend.function.__qualname__=='experiment'
    assert sdk.function_options['retries']==0 and 'secrets' not in sdk.function_options
    assert isinstance(session.client,public_client)
    assert auth==['client','workspace','workspace']
    calls=[]
    backend.app.run=lambda **kw:calls.append(kw)
    backend.context()
    assert calls==[dict(client=session.client,detach=True,interactive=False,environment_name='main')]
    assert auth[-1]=='workspace'
print('native-control-flow-with-inert-sdk-only')
'''


@pytest.mark.parametrize('mode',['ok','wrong_profile','version','sdk_hash','module_origin','preloaded',
                               'foreign_workspace','config_headers','config_server','client_timeout'])
def test_actual_native_backend_in_fresh_process_with_only_inert_sdk(candidate,tmp_path,mode):
    result=subprocess.run([sys.executable,'-I','-B','-c',NATIVE_CHILD,str(candidate['repo']),
        str(candidate['prep']),str(candidate['review']),candidate['sha'],mode],
        cwd=tmp_path,capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
    assert result.stdout.strip()=='native-control-flow-with-inert-sdk-only'


def test_cli_byte_drift_refused_before_readonly_observer(candidate):
    p=candidate['repo']/'.conda-env/bin/modal';p.write_bytes(p.read_bytes()+b'\n')
    observer=Observer(candidate);backend=Backend()
    with pytest.raises(ValueError,match='CLI bytes changed'): run(candidate,backend,observer)
    assert observer.calls==0 and backend.calls==[] and not h.ATTEMPT.exists()


def rebind_synthetic_evidence(candidate):
    """Synthetic-only refreshed outer hashes; exercise semantic, not hash-only gates."""
    prep=candidate['prep']; report=(prep/'full-tests.xml').read_bytes()
    sr=json.loads((prep/'source-review.json').read_text())
    sr['full_test_report_sha256']=w.sha(report);(prep/'source-review.json').write_bytes(h.raw_json(sr))
    wr=json.loads((prep/'worker-review.json').read_text())
    wr['full_test_report_sha256']=w.sha(report)
    wr['source_review_sha256']=w.sha((prep/'source-review.json').read_bytes())
    (prep/'worker-review.json').write_bytes(h.raw_json(wr))
    cr=json.loads((prep/'control-review.json').read_text())
    cr.update(worker_review_sha256=w.sha((prep/'worker-review.json').read_bytes()),
              full_test_report_sha256=w.sha(report),source_review_sha256=wr['source_review_sha256'])
    (prep/'control-review.json').write_bytes(h.raw_json(cr))
    launch=json.loads(candidate['review'].read_text())
    launch['files']={n:w.sha((prep/n).read_bytes()) for n in launch['files']}
    candidate['review'].write_bytes(h.raw_json(launch));candidate['sha']=w.sha(candidate['review'].read_bytes())


@pytest.mark.parametrize('kind',['failure','skip','duplicate','count','partial','wrong_command','missing_tests','review_not_passed'])
def test_self_consistent_outer_hashes_cannot_replace_full_passed_review(candidate,kind):
    prep=candidate['prep']
    if kind in ('failure','skip','duplicate','count','partial'):
        tree=ET.parse(prep/'full-tests.xml'); suite=tree.getroot()[0]
        if kind=='failure': ET.SubElement(suite[0],'failure').text='real failure retained'
        elif kind=='skip': ET.SubElement(suite[0],'skipped')
        elif kind=='duplicate': suite[1].attrib=dict(suite[0].attrib)
        elif kind=='count': suite.attrib['tests']='2145'
        else:
            for child in list(suite)[1:]: suite.remove(child)
            suite.attrib['tests']='1'
        (prep/'full-tests.xml').write_bytes(ET.tostring(tree.getroot()))
    else:
        sr=json.loads((prep/'source-review.json').read_text())
        if kind=='wrong_command': sr['full_suite_command']=['pytest','one_test.py']
        elif kind=='missing_tests': sr['test_files'].pop(h.TEST_REL)
        else: sr['status']='pending_review'
        (prep/'source-review.json').write_bytes(h.raw_json(sr))
    rebind_synthetic_evidence(candidate)
    backend=Backend();observer=Observer(candidate)
    with pytest.raises(ValueError): run(candidate,backend,observer)
    assert backend.calls==[] and observer.calls==0 and not h.ATTEMPT.exists()


def test_freshness_rechecked_after_slow_file_gate_before_spawn(candidate):
    times=iter([1000,1000,1121]);backend=Backend()
    with pytest.raises(ValueError,match='Fresh observations'):
        h.exercise_synthetic(candidate['prep'],candidate['review'],candidate['sha'],
            backend=backend,observer=Observer(candidate),now=lambda:next(times))
    assert 'spawn' not in backend.calls and (h.ATTEMPT/'APP_ID.json').is_file()


def test_dangling_attempt_alias_is_not_absence(candidate):
    h.ATTEMPT.symlink_to(candidate['out']/'never-created')
    backend=Backend()
    with pytest.raises(ValueError,match='already claimed'): run(candidate,backend)
    assert backend.calls==[] and h.ATTEMPT.is_symlink()


def test_recorded_actual_cli_schema_with_separate_trusted_raw_ledger():
    p=h.REPO/'campaigns/elva_20261127/run_outputs/runtime_probe_readonly_cli_raw_20261202T222400.json'
    raw=p.read_bytes();assert w.sha(raw)=='1cbcd916c1e1a3e3b28d5d39dd073e3bc7a3067e5037da2833246a3b335556fa'
    obs=json.loads(raw)['observations']
    old=json.loads((h.REPO/'campaigns/elva_20261127/run_outputs/ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_text())['ledger']['raw']
    assert w.sha(old.encode())=='050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485'
    assert obs['ledger']['stdout']==old+'✓ Finished downloading files to local!\n'
    # The entire CLI output is NOT valid raw ledger evidence and must not be trimmed.
    with pytest.raises(json.JSONDecodeError): json.loads(obs['ledger']['stdout'])
    # Historical CLI provenance is NOT same-client authenticated SDK evidence.
    stamp=max(x['observed_unix'] for x in obs.values())
    with pytest.raises(ValueError,match='provenance'):
        h.validate_observation(obs,now=stamp)


def test_recorded_exact_sdk_readback_is_historical_evidence_not_live_freshness():
    p=h.REPO/'campaigns/elva_20261127/run_outputs/runtime_probe_readonly_observation_0cf417bcbfdc4b3ea17637976b298073.json'
    raw=p.read_bytes()
    assert w.sha(raw)=='2fca35613058006e4abb64a7b98441b87fb62d2be1a9b7664f92dd97bb678ca7'
    packet=json.loads(raw);obs=packet['observations']
    assert packet['status']=='raw_unvalidated' and packet['runtime_gpu_observed'] is False
    assert w.sha(obs['ledger']['stdout'].encode())=='050d3b43a660d64eacd0bdc06837f853052641a265ae119f1f658360f5fef485'
    assert json.loads(obs['ledger']['stdout'])
    stamp=max(x['observed_unix'] for x in obs.values())
    with pytest.raises(ValueError,match='provenance'):
        h.validate_observation(obs,now=stamp)
    with pytest.raises(ValueError):
        h.validate_observation(obs,now=stamp+121)


@pytest.mark.parametrize('kind',['profile','apps','ledger','inventory'])
@pytest.mark.parametrize('mode',['ok','foreign_workspace','overflow','stream_failure'])
def test_actual_sdk_reads_share_authenticated_client_with_inert_sdk(monkeypatch,kind,mode):
    import asyncio
    events=[]
    monkeypatch.setenv('MODAL_PROFILE',h.PROFILE)
    session=h.NativeSession({})
    session.config=types.SimpleNamespace(get=lambda key:{} if key=='override_headers' else h.SERVER_URL)
    session.Empty=lambda:None
    session.api=types.SimpleNamespace(APP_STATE_STOPPED=1,AppListRequest=lambda **kw:kw)
    class Client:
        async def WorkspaceNameLookup(self,request,**kw):
            events.append('workspace')
            assert kw==dict(retry=None,timeout=3)
            return types.SimpleNamespace(username='Kuba' if mode=='foreign_workspace' else h.PROFILE)
        async def AppList(self,request,**kw):
            events.append('apps');assert request=={'environment_name':'main'}
            return types.SimpleNamespace(apps=[types.SimpleNamespace(app_id='ap-SYNTHETIC001',state=1,n_running_tasks=0)])
    client=Client();client._stub=client
    class Volume:
        @staticmethod
        def from_name(name,**kwargs):
            assert name==m.OUTPUT_NAME and kwargs==dict(environment_name='main',client=client,create_if_missing=False)
            events.append('volume');return Volume()
        async def read_file(self,path):
            assert path==h.LEDGER_REL;events.append('ledger')
            yield b'x'*(4194305 if mode=='overflow' else 100)
            if mode=='stream_failure': raise OSError('synthetic partial stream')
        async def iterdir(self,path,**kwargs):
            assert path==h.PARENT_REL and kwargs=={'recursive':False};events.append('inventory')
            yield types.SimpleNamespace(path='x'*(4194305 if mode=='overflow' else 100),type=2,size=0)
            if mode=='stream_failure': raise OSError('synthetic partial stream')
    session.volume_type=Volume
    if mode=='foreign_workspace' or (kind in ('ledger','inventory') and mode in ('overflow','stream_failure')):
        with pytest.raises((ValueError,OSError)): asyncio.run(session.read_async(client,kind))
        if mode=='foreign_workspace': assert events==['workspace']
    else:
        result=asyncio.run(session.read_async(client,kind))
        assert result['workspace']==h.PROFILE and result['operation']==h.observation_operations()[kind]
        assert result['identity_method']=='WorkspaceNameLookup:same_client'
        if kind=='ledger': assert result['stdout']=='x'*100
        if kind=='apps': assert json.loads(result['stdout'])[0]['state']=='stopped'
        assert events[0]=='workspace'


@pytest.mark.parametrize('key',['MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_CONFIG_PATH',
    'MODAL_SERVER_URL','MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID',
    'MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY','MODAL_OVERRIDE_HEADERS',
    'MODAL_IS_REMOTE','MODAL_FUTURE_UNREVIEWED_OVERRIDE'])
@pytest.mark.parametrize('value',['','synthetic-override'])
def test_all_native_environment_overrides_refused_before_sdk_or_observation(monkeypatch,key,value):
    monkeypatch.setenv('MODAL_PROFILE',h.PROFILE);monkeypatch.setenv(key,value)
    before=set(sys.modules)
    for invoke in (h.native_environment,lambda:h.NativeSession({}).connect(),
                   lambda:h.NativeObserver().collect(),lambda:h.NativeBackend().build({})):
        with pytest.raises(ValueError,match='override refused'): invoke()
    assert set(sys.modules)==before


def test_parent_fsync_precedes_provider_and_failed_sync_leaves_nonretryable_claim(candidate,monkeypatch):
    backend=Backend();events=[];original=m.sync_dir
    def failing(path):
        events.append(path)
        if path==h.OUT: raise OSError('parent fsync failed')
        original(path)
    monkeypatch.setattr(m,'sync_dir',failing)
    with pytest.raises(OSError,match='parent fsync failed'): run(candidate,backend)
    assert events==[h.OUT] and backend.calls==[]
    assert h.ATTEMPT.is_dir() and list(h.ATTEMPT.iterdir())==[]
    with pytest.raises(ValueError,match='already claimed'): run(candidate,Backend())


@pytest.mark.parametrize('kind',['same_byte_receipt_replacement','directory_replacement','directory_alias'])
def test_owned_inode_identity_prevents_provider_on_claim_replacement(candidate,kind):
    backend=Backend()
    def mutate(ctx):
        if kind=='same_byte_receipt_replacement':
            p=h.ATTEMPT/'CLAIM.json';raw=p.read_bytes();p.rename(p.with_name('retained_claim.json'));p.write_bytes(raw)
        else:
            saved=h.ATTEMPT.with_name('retained_attempt');h.ATTEMPT.rename(saved)
            if kind=='directory_alias': h.ATTEMPT.symlink_to(saved)
            else: h.ATTEMPT.mkdir()
    backend.mutate=mutate
    with pytest.raises(ValueError) as caught: run(candidate,backend)
    assert backend.calls==['build'] and any('Observed diagnostic IDs' in n for n in caught.value.__notes__)
    assert not (h.ATTEMPT/'SUBMISSION_FAILED_OR_UNCERTAIN.json').exists()


@pytest.mark.parametrize('primary',['spawn','app_receipt','call_receipt'])
@pytest.mark.parametrize('exit_mode',['raises','suppresses'])
def test_combined_primary_and_exit_failures_preserve_original_ids_and_no_retry(candidate,monkeypatch,primary,exit_mode):
    class Combined(Backend):
        def context(self):
            owner=self
            class Manager:
                def __enter__(self): owner.calls.append('enter');owner.id='ap-SYNTHETIC001'
                def __exit__(self,typ,value,tb):
                    owner.calls.append('exit')
                    assert value is expected
                    if exit_mode=='raises': raise RuntimeError('secondary context exit')
                    return True
            return Manager()
        def spawn(self,ctx):
            if primary=='spawn': self.calls.append('spawn');raise expected
            return super().spawn(ctx)
    expected=OSError('original '+primary);original=h.receipt
    def write(path,value):
        if path.name=={'app_receipt':'APP_ID.json','call_receipt':'FUNCTION_CALL_ID.json'}.get(primary): raise expected
        return original(path,value)
    monkeypatch.setattr(h,'receipt',write)
    backend=Combined()
    with pytest.raises(OSError) as caught: run(candidate,backend)
    assert caught.value is expected
    assert backend.calls.count('spawn')==(0 if primary=='app_receipt' else 1)
    assert backend.calls.count('exit')==1
    failure=json.loads((h.ATTEMPT/'SUBMISSION_FAILED_OR_UNCERTAIN.json').read_text())
    assert failure['error']==str(expected) and failure['observed_app_id']=='ap-SYNTHETIC001'
    if primary=='call_receipt': assert failure['observed_call_id']=='fc-SYNTHETIC001'
    if exit_mode=='raises':
        assert any('secondary context exit' in n for n in expected.__notes__)
        assert any('secondary context exit' in n for n in failure['secondary_errors'])
    assert not (h.ATTEMPT/'DISPATCH_RETURNED.json').exists()


def test_parent_sync_and_owned_receipts_are_read_back_before_provider(candidate,monkeypatch):
    events=[];original=m.sync_dir
    def sync(path): events.append(path);return original(path)
    monkeypatch.setattr(m,'sync_dir',sync)
    class Checked(Backend):
        def build(self,ctx):
            assert events[0]==h.OUT and events.count(h.ATTEMPT)>=2
            return super().build(ctx)
    run(candidate,Checked())


def test_actual_old150_ledger_refused_before_attempt_or_provider(candidate):
    old=json.loads((Path(__file__).parents[1]/'campaigns/elva_20261127/run_outputs/ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_text())['ledger']['raw']
    obs=observations(candidate);obs['ledger']['stdout']=old
    observer=Observer(candidate);observer.collect=lambda:obs
    backend=Backend()
    with pytest.raises(ValueError,match='baseline'): run(candidate,backend,observer)
    assert backend.calls==[] and not h.ATTEMPT.exists()


def test_read_only_subprocess_primary_survives_secondary_cleanup(tmp_path,monkeypatch):
    original=ValueError('original selector failure');real=h.selectors.DefaultSelector
    class Selector:
        def __init__(self): self.inner=real()
        def register(self,*a,**kw): return self.inner.register(*a,**kw)
        def get_map(self): return self.inner.get_map()
        def select(self,**kw): raise original
        def close(self): self.inner.close();raise OSError('secondary selector close')
    monkeypatch.setattr(h,'REPO',tmp_path)
    monkeypatch.setattr(h.selectors,'DefaultSelector',Selector)
    with pytest.raises(ValueError) as caught:
        h.bounded_command([sys.executable,'-I','-B','-c','print("synthetic only")'],timeout=2,limit=1024)
    assert caught.value is original and any('secondary selector close' in n for n in original.__notes__)


def test_immediate_same_byte_receipt_replacement_cannot_be_adopted_as_owned(candidate,monkeypatch):
    original=h.receipt;backend=Backend()
    def replacement(path,value):
        identity=original(path,value)
        if path.name=='CLAIM.json':
            raw=path.read_bytes();path.rename(path.with_name('retained_original_claim.json'))
            path.write_bytes(raw)
        return identity
    monkeypatch.setattr(h,'receipt',replacement)
    with pytest.raises(ValueError,match='receipt|identity'): run(candidate,backend)
    assert backend.calls==[]
    assert (h.ATTEMPT/'retained_original_claim.json').read_bytes()==(h.ATTEMPT/'CLAIM.json').read_bytes()


def test_final_freshness_gate_after_durable_dispatch_marker(candidate,monkeypatch):
    clock=[1000];original=h.receipt;backend=Backend()
    def slow(path,value):
        identity=original(path,value)
        if path.name=='DISPATCH_STARTED.json': clock[0]=1121
        return identity
    monkeypatch.setattr(h,'receipt',slow)
    with pytest.raises(ValueError,match='Fresh observations'):
        h.exercise_synthetic(candidate['prep'],candidate['review'],candidate['sha'],
            backend=backend,observer=Observer(candidate),now=lambda:clock[0])
    assert 'spawn' not in backend.calls
    failure=json.loads((h.ATTEMPT/'SUBMISSION_FAILED_OR_UNCERTAIN.json').read_text())
    assert failure['dispatch_started'] is False
    assert (h.ATTEMPT/'DISPATCH_STARTED.json').exists()  # conservative marker retained, never retried

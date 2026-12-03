"""No real SDK/network: inert transport and actual bounded local pipe tests."""
import base64
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import pytest

from campaigns.elva_20261127 import budget200_transport as t

RUN=t.amendment.OUT
PRIOR=json.loads((RUN/'ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_bytes())['ledger']['raw'].encode()
AUTH=(RUN/'budget_authorization_200_20261202.json').read_bytes()
CANDIDATE=t.amendment.encoded(t.b.amendment(PRIOR,AUTH))


def authenticated_observation():
    return dict(profile='elvayu20',environment='main',workspace='elvayu20',
        identity_method='WorkspaceNameLookup+AppList:same_client',command_succeeded=True,
        observed_unix=time.time(),raw_apps_utf8='[]',raw_apps_sha256=t.b.digest(b'[]'),apps=[])


class InertRunner:
    def __init__(self):
        self.files={t.amendment.LEDGER:PRIOR}
        self.calls=[];self.uploads=[];self.fail=None

    def run(self,argv,payload,*,timeout,limit):
        assert 0<timeout<=40 and limit==t.MAX_STREAM
        self.calls.append((copy.deepcopy(argv),payload))
        if argv==t.branch_command(): raw=b'elva/cs230-uterine-fibroid\n'
        elif argv==t.profile_command(): raw=b'elvayu20\n'
        elif argv==t.apps_command(): raw=b'[]'
        else:
            assert argv==t.sdk_command()
            request=json.loads(payload)
            if request['operation']=='observe': raw=t.amendment.encoded(authenticated_observation())
            elif request['operation']=='read': raw=self.files[request['path']]
            else:
                assert request['operation']=='upload'
                for item in request['files']:
                    if not request['force'] and item['path'] in self.files: raise FileExistsError(item['path'])
                    content=base64.b64decode(item['data_base64'],validate=True)
                    assert t.b.digest(content)==item['sha256']
                    self.files[item['path']]=content
                    self.uploads.append(item['path'])
                if self.fail=='after_write' and request['force']: raise TimeoutError('unknown upload outcome')
                raw=t.amendment.encoded(dict(status='upload_returned_readback_still_required',
                    mutation_observation=authenticated_observation(),candidate_sha256=t.b.digest(CANDIDATE)))
        return dict(argv=argv,exit_code=0,stdout=raw,stderr=b'',observed_unix=time.time())


def transport(runner=None):
    return t.Transport(runner or InertRunner(),prior_bytes=PRIOR,authorization_bytes=AUTH)


def test_actual_io_composition_inert_only(tmp_path):
    runner=InertRunner();x=transport(runner)
    receipt=t.amendment.apply_once(volume=x,observe=x.observe,auth_bytes=AUTH,output_root=tmp_path)
    assert runner.files[t.amendment.LEDGER]==CANDIDATE
    assert receipt['total']==200 and not receipt['production_launched']
    assert runner.uploads==[t.TARGETS[1],t.TARGETS[2],t.TARGETS[0]]
    assert all(args in (t.branch_command(),t.profile_command(),t.apps_command(),t.sdk_command())
               for args,_ in runner.calls)
    assert sum(args==t.sdk_command() and json.loads(payload)['operation']=='observe'
               for args,payload in runner.calls)==2


def test_ambiguous_transport_error_never_retried(tmp_path):
    runner=InertRunner();runner.fail='after_write';x=transport(runner)
    with pytest.raises(TimeoutError):
        t.amendment.apply_once(volume=x,observe=x.observe,auth_bytes=AUTH,output_root=tmp_path)
    note=json.loads((tmp_path/t.amendment.DIRECTORY/'failure.json').read_bytes())
    assert note['ledger_write_attempted'] and note['ledger_outcome_unknown']
    assert runner.uploads.count(t.amendment.LEDGER)==1


@pytest.mark.parametrize('path',['/shared_input',t.amendment.PREFIX+'/other',t.amendment.LEDGER+'/../x'])
def test_other_read_targets_zero_activity(path):
    runner=InertRunner();x=transport(runner)
    with pytest.raises(RuntimeError): list(x.read_file(path))
    assert not runner.calls


@pytest.mark.parametrize('mode',['wrong_path','wrong_bytes','order','missing','extra','not_bool'])
def test_exact_upload_closure_before_activity(mode):
    runner=InertRunner();x=transport(runner)
    with pytest.raises(RuntimeError):
        with x.batch_upload(1 if mode=='not_bool' else False) as batch:
            if mode=='missing': pass
            elif mode=='wrong_path': batch.put_file(io.BytesIO(PRIOR),'/other')
            elif mode=='wrong_bytes': batch.put_file(io.BytesIO(PRIOR+b' '),t.TARGETS[1])
            elif mode=='order': batch.put_file(io.BytesIO(CANDIDATE),t.TARGETS[2])
            else:
                batch.put_file(io.BytesIO(PRIOR),t.TARGETS[1])
                batch.put_file(io.BytesIO(CANDIDATE),t.TARGETS[2])
                batch.put_file(io.BytesIO(CANDIDATE),t.TARGETS[2])
    assert not runner.calls


def test_batch_body_failure_does_not_upload():
    runner=InertRunner();x=transport(runner)
    with pytest.raises(OSError):
        with x.batch_upload(True) as batch:
            batch.put_file(io.BytesIO(CANDIDATE),t.amendment.LEDGER)
            raise OSError('body failed')
    assert not runner.calls


@pytest.mark.parametrize('change',[{'exit_code':1},{'exit_code':False},{'stdout':b''},
    {'stdout':'notbytes'},{'stderr':None},{'argv':['other']},{'observed_unix':0},
    {'observed_unix':True},{'observed_unix':float('nan')}])
def test_bad_command_results_refused(change):
    class Bad(InertRunner):
        def run(self,*args,**kwargs):
            result=super().run(*args,**kwargs);result.update(change);return result
    with pytest.raises(RuntimeError): transport(Bad()).observe()


def test_overall_deadline_before_call():
    runner=InertRunner();x=transport(runner);x.started-=t.TOTAL_SECONDS+1
    with pytest.raises(RuntimeError): x.observe()
    assert not runner.calls


def test_raw_progress_contamination_never_trimmed():
    runner=InertRunner();runner.files[t.amendment.LEDGER]=PRIOR+b'Finished downloading files to local!\n'
    x=transport(runner)
    actual=b''.join(x.read_file(t.amendment.LEDGER))
    assert actual!=PRIOR
    with pytest.raises(RuntimeError): t.b.amendment(actual,AUTH)


def test_native_runner_closed_before_any_child(monkeypatch):
    def nochild(*args,**kwargs): raise AssertionError('No child allowed')
    monkeypatch.setattr(t,'stream_process',nochild)
    monkeypatch.delenv('MODAL_PROFILE',raising=False)
    with pytest.raises(RuntimeError,match='profile'): t.NativeRunner().run(t.profile_command())
    monkeypatch.setenv('MODAL_PROFILE','elvayu20')
    monkeypatch.setenv('MODAL_SERVER_URL','https://untrusted.example')
    with pytest.raises(RuntimeError,match='override'): t.NativeRunner().run(t.profile_command())
    monkeypatch.delenv('MODAL_SERVER_URL')
    for key in t.FORBIDDEN_OVERRIDES:
        monkeypatch.delenv(key,raising=False)
    with pytest.raises(RuntimeError,match='allowlist'): t.NativeRunner().run(['other'])


def test_real_local_pipe_backpressure_not_provider():
    payload=b'x'*300000
    script='import sys;sys.stderr.buffer.write(b"y"*200000);sys.stderr.flush();sys.stdout.buffer.write(sys.stdin.buffer.read())'
    result=t.stream_process([str(t.PYTHON),'-I','-B','-c',script],payload,timeout=5,limit=t.MAX_STREAM)
    assert result['exit_code']==0 and result['stdout']==payload and result['stderr']==b'y'*200000


@pytest.mark.parametrize('script,timeout,limit',[
    ('import time;time.sleep(10)',.1,1000),
    ('import sys;sys.stdout.buffer.write(b"x"*100000)',5,1000),
    ('import sys;sys.stderr.buffer.write(b"x"*100000)',5,1000),
])
def test_real_inert_child_bounds(script,timeout,limit):
    start=time.monotonic()
    with pytest.raises(RuntimeError):
        t.stream_process([str(t.PYTHON),'-I','-B','-c',script],b'',timeout=timeout,limit=limit)
    assert time.monotonic()-start<6


def test_primary_timeout_not_masked_by_secondary_cleanup(monkeypatch):
    native=t.subprocess.Popen
    children=[]
    def popen(*args,**kwargs):
        child=native(*args,**kwargs);children.append(child);kill=child.kill
        def kill_then_error():
            kill();raise OSError('secondary kill transport error')
        child.kill=kill_then_error
        return child
    monkeypatch.setattr(t.subprocess,'Popen',popen)
    with pytest.raises(RuntimeError,match='timed out') as caught:
        t.stream_process([str(t.PYTHON),'-I','-B','-c','import time;time.sleep(10)'],b'',timeout=.1,limit=1000)
    assert any('Secondary transport cleanup errors' in n for n in caught.value.__notes__)
    assert len(children)==1 and children[0].poll() is not None


class FakeVolume:
    def __init__(self,prior=PRIOR): self.files={t.amendment.LEDGER:prior};self.writes=[]
    async def read_file(self,path): yield self.files[path]
    def batch_upload(self,force):
        owner=self
        class Batch:
            def __init__(self): self.items=[]
            async def __aenter__(self): return self
            async def __aexit__(self,typ,value,tb):
                if typ is None:
                    for path,raw in self.items:
                        owner.files[path]=raw;owner.writes.append(path)
                return False
            def put_file(self,stream,path):
                if not force and path in owner.files: raise FileExistsError(path)
                self.items.append((path,stream.read()))
        return Batch()


def child_request(force=True, candidate=CANDIDATE):
    values=[(t.amendment.LEDGER,candidate)] if force else [(t.TARGETS[1],PRIOR),(t.TARGETS[2],candidate)]
    return dict(operation='upload',force=force,candidate_sha256=t.b.digest(candidate),
                files=[dict(path=p,data_base64=base64.b64encode(v).decode(),sha256=t.b.digest(v)) for p,v in values])


def run_child_script_with_fake_sdk(monkeypatch,request,volume,*,workspace='elvayu20',
                                   apps=(),override=None,events=None):
    calls=[]
    events=events if events is not None else []
    class Stub:
        async def WorkspaceNameLookup(self,request,**kwargs):
            assert kwargs==dict(retry=None,timeout=3)
            events.append('identity')
            return types.SimpleNamespace(username=workspace)
        async def AppList(self,request,**kwargs):
            assert request.environment_name=='main' and kwargs==dict(retry=None,timeout=10)
            events.append('apps')
            return types.SimpleNamespace(apps=apps)
    client=types.SimpleNamespace(_stub=Stub())
    class Client:
        @classmethod
        async def from_env(cls): events.append('client');return client
    class Factory:
        @staticmethod
        def from_name(name,**kwargs):
            assert name==t.VOLUME and kwargs=={'environment_name':'main','client':client}
            events.append('volume')
            calls.append(name);return volume
    fake=types.SimpleNamespace(__version__='1.6.3',__file__=str(t.SDK))
    monkeypatch.setitem(sys.modules,'modal',fake)
    monkeypatch.setitem(sys.modules,'modal.client',types.SimpleNamespace(_Client=Client))
    monkeypatch.setitem(sys.modules,'modal.volume',types.SimpleNamespace(_Volume=Factory))
    proto=types.SimpleNamespace(APP_STATE_STOPPED=4,
        AppListRequest=lambda **kw:types.SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules,'modal_proto',types.SimpleNamespace(api_pb2=proto))
    monkeypatch.setenv('MODAL_PROFILE','elvayu20')
    for k in t.FORBIDDEN_OVERRIDES:
        monkeypatch.delenv(k,raising=False)
    if override: monkeypatch.setenv(*override)
    monkeypatch.setattr(sys,'path',list(sys.path))
    stdin=io.TextIOWrapper(io.BytesIO(t.request_bytes(request)))
    stdout=io.TextIOWrapper(io.BytesIO())
    monkeypatch.setattr(sys,'stdin',stdin);monkeypatch.setattr(sys,'stdout',stdout)
    exec(compile(t.SDK_SCRIPT,'<inert-sdk-child>','exec'),{'__name__':'__main__'})
    stdout.flush()
    return stdout.buffer.getvalue(),calls


@pytest.mark.parametrize('force',[False,True])
def test_actual_child_script_inert_sdk_exact_payload(monkeypatch,force):
    volume=FakeVolume()
    raw,calls=run_child_script_with_fake_sdk(monkeypatch,child_request(force),volume)
    ack=json.loads(raw)
    assert ack['status']=='upload_returned_readback_still_required' and calls==[t.VOLUME]
    assert ack['mutation_observation']['workspace']=='elvayu20'
    assert volume.writes==([t.amendment.LEDGER] if force else list(t.TARGETS[1:]))


def test_child_read_preserves_exact_bytes(monkeypatch):
    raw,_=run_child_script_with_fake_sdk(monkeypatch,dict(operation='read',path=t.amendment.LEDGER),FakeVolume())
    assert raw==PRIOR


def test_child_independently_rejects_candidate_history_reclaim(monkeypatch):
    changed=json.loads(CANDIDATE);changed['entries'][-1]['estimated_usd']=0
    volume=FakeVolume()
    with pytest.raises(RuntimeError,match='trusted-history'):
        run_child_script_with_fake_sdk(monkeypatch,child_request(candidate=t.amendment.encoded(changed)),volume)
    assert not volume.writes


def test_child_refuses_prior_drift_before_write(monkeypatch):
    volume=FakeVolume(PRIOR+b' ')
    with pytest.raises(RuntimeError,match='prior drift'):
        run_child_script_with_fake_sdk(monkeypatch,child_request(),volume)
    assert not volume.writes


@pytest.mark.parametrize('packet',[
    {'operation':'spawn'}, {'operation':'read','path':'/shared'},
    {'operation':'upload','force':1,'files':[],'candidate_sha256':'x'},
])
def test_child_rejects_unknown_actions_before_sdk(monkeypatch,packet):
    volume=FakeVolume()
    with pytest.raises(RuntimeError): run_child_script_with_fake_sdk(monkeypatch,packet,volume)
    assert not volume.writes


def test_module_import_never_imports_provider():
    script='''import sys,importlib.abc
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in ('modal','wandb','torch'): raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
from campaigns.elva_20261127 import budget200_transport
assert not any(k.split('.')[0] in ('modal','wandb','torch') for k in sys.modules)
'''
    result=subprocess.run([str(t.PYTHON),'-B','-c',script],cwd=t.REPO,capture_output=True,timeout=20)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('key', ['MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID',
    'MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY'])
@pytest.mark.parametrize('value', ['', 'synthetic-override'])
def test_review_oauth_overrides_refuse_before_child(monkeypatch,key,value):
    monkeypatch.setenv('MODAL_PROFILE','elvayu20')
    for name in ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_CONFIG_PATH','MODAL_SERVER_URL',
                 'MODAL_OAUTH_REFRESH_TOKEN','MODAL_OAUTH_CLIENT_ID',
                 'MODAL_OAUTH_CLIENT_SECRET','MODAL_OAUTH_JWT_KEY'):
        monkeypatch.delenv(name,raising=False)
    monkeypatch.setenv(key,value)
    def forbidden(*args,**kwargs): raise AssertionError('Provider child reached despite override')
    monkeypatch.setattr(t,'stream_process',forbidden)
    with pytest.raises(RuntimeError,match='override'):
        t.NativeRunner().run(t.profile_command())


@pytest.mark.parametrize('key',t.FORBIDDEN_OVERRIDES)
@pytest.mark.parametrize('value',['','synthetic-override'])
def test_review_child_refuses_every_override_before_auth(monkeypatch,key,value):
    events=[];volume=FakeVolume()
    with pytest.raises(RuntimeError,match='override'):
        run_child_script_with_fake_sdk(monkeypatch,child_request(),volume,
                                      override=(key,value),events=events)
    assert events==[] and volume.writes==[]


@pytest.mark.parametrize('packet',[{'operation':'observe'},
    {'operation':'read','path':t.amendment.LEDGER},child_request()])
def test_review_foreign_authenticated_workspace_before_volume(monkeypatch,packet):
    events=[];volume=FakeVolume()
    with pytest.raises(RuntimeError,match='Authenticated own workspace'):
        run_child_script_with_fake_sdk(monkeypatch,packet,volume,workspace='foreign',events=events)
    assert events==['client','identity'] and not volume.writes


def test_review_actual_child_observe_authenticates_and_checks_all_apps(monkeypatch):
    events=[]
    app=types.SimpleNamespace(app_id='ap-valid1234',state=4,n_running_tasks=0)
    raw,calls=run_child_script_with_fake_sdk(monkeypatch,dict(operation='observe'),
        FakeVolume(),apps=[app],events=events)
    actual=json.loads(raw)
    assert t.amendment.idle(actual,time.time())==actual
    assert actual['apps']==[dict(app_id=app.app_id,state='stopped',tasks=0)]
    assert events==['client','identity','apps'] and not calls


@pytest.mark.parametrize('state,tasks',[(1,0),(4,1),(4,False)])
def test_review_child_active_unknown_app_no_mutation(monkeypatch,state,tasks):
    volume=FakeVolume()
    app=types.SimpleNamespace(app_id='ap-valid1234',state=state,n_running_tasks=tasks)
    with pytest.raises(RuntimeError,match='Active/unknown'):
        run_child_script_with_fake_sdk(monkeypatch,child_request(),volume,apps=[app])
    assert not volume.writes


@pytest.mark.parametrize('phase',['ledger_read','context_entry','put_file'])
def test_review_child_refuses_stale_observation_at_every_upload_boundary(monkeypatch,phase):
    clock=[time.time()]
    monkeypatch.setattr(time,'time',lambda:clock[0])
    class Slow(FakeVolume):
        async def read_file(self,path):
            async for block in super().read_file(path): yield block
            if phase=='ledger_read': clock[0]+=31
        def batch_upload(self,force):
            inner=super().batch_upload(force)
            class Delayed:
                async def __aenter__(self):
                    await inner.__aenter__()
                    if phase=='context_entry': clock[0]+=31
                    return self
                def put_file(self,stream,path):
                    inner.put_file(stream,path)
                    if phase=='put_file': clock[0]+=31
                async def __aexit__(self,*args): return await inner.__aexit__(*args)
            return Delayed()
    volume=Slow()
    with pytest.raises(RuntimeError,match='Fresh idle'):
        run_child_script_with_fake_sdk(monkeypatch,child_request(),volume)
    assert volume.writes==[] and volume.files[t.amendment.LEDGER]==PRIOR


def test_review_slow_observer_response_cannot_refresh_its_own_timestamp(monkeypatch):
    clock=[time.time()]
    monkeypatch.setattr(time,'time',lambda:clock[0])
    class SlowApps:
        def __iter__(self): clock[0]+=31;return iter(())
    with pytest.raises(RuntimeError,match='Fresh idle'):
        run_child_script_with_fake_sdk(monkeypatch,dict(operation='observe'),FakeVolume(),apps=SlowApps())


def test_review_host_refuses_forged_workspace_observation_no_claim(tmp_path):
    class Foreign(InertRunner):
        def run(self,argv,payload,**kwargs):
            result=super().run(argv,payload,**kwargs)
            if payload and json.loads(payload)['operation']=='observe':
                changed=json.loads(result['stdout']);changed['workspace']='foreign'
                result['stdout']=t.amendment.encoded(changed)
            return result
    runner=Foreign();x=transport(runner)
    with pytest.raises(RuntimeError,match='Authenticated own workspace'):
        t.amendment.apply_once(volume=x,observe=x.observe,auth_bytes=AUTH,output_root=tmp_path)
    assert not runner.uploads and not (tmp_path/t.amendment.DIRECTORY).exists()

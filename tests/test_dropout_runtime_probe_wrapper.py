"""Metadata wrapper lifecycle through inert local adapters only."""
import copy
import ast
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

from campaigns.elva_20261127 import dropout_runtime_probe_wrapper as m
from campaigns.elva_20261127 import dropout_runtime_probe_worker as w
from tests.test_dropout_runtime_probe_worker import fixed, encoded


class Volume:
    def __init__(self, fail=0): self.calls=[]; self.fail=fail; self.commits=0
    def reload(self): self.calls.append('reload')
    def commit(self):
        self.calls.append('commit'); self.commits+=1
        if self.commits==self.fail: raise OSError('synthetic commit uncertainty')


class Process:
    def __init__(self, code=0, running=False, unkillable=False):
        self.returncode=None if running else code
        self.unkillable=unkillable; self.calls=[]
    def poll(self): return self.returncode
    def terminate(self):
        self.calls.append('terminate')
        if not self.unkillable: self.returncode=-15
    def kill(self):
        self.calls.append('kill')
        if not self.unkillable: self.returncode=-9
    def wait(self,timeout):
        self.calls.append(('wait',timeout))
        if self.unkillable: raise subprocess.TimeoutExpired('synthetic worker',timeout)
        return self.returncode


@pytest.fixture
def world(fixed,tmp_path,monkeypatch):
    original_wrapper=Path(m.__file__).read_bytes()
    control_source=tmp_path/'control_source.py'; control_source.write_bytes(original_wrapper)
    fixed['own'].rename(tmp_path/'retained_synthetic_worker_fixture')
    own=tmp_path/'probe'; control=tmp_path/'probe_control'
    before=(w.Path.cwd()/'campaigns/elva_20261127/run_outputs/20261202_user_total_200_execution/20261202_user_total_200_amendment/candidate.json').read_bytes()
    fixed['ledger_path'].write_bytes(before)
    monkeypatch.setattr(w,'SOURCE_ROOT',fixed['stage'])
    monkeypatch.setattr(w,'__file__',str(fixed['stage']/w.WORKER_REL))
    monkeypatch.setattr(w,'OWN',own); monkeypatch.setattr(w,'LEDGER',fixed['ledger_path'])
    monkeypatch.setattr(m,'OWN',own); monkeypatch.setattr(m,'CONTROL',control)
    monkeypatch.setattr(m,'LEDGER',fixed['ledger_path'])
    monkeypatch.setattr(m,'__file__',str(control_source))
    monkeypatch.setattr(m,'CONTROL_SOURCE',control_source)
    monkeypatch.setattr(m,'verify_mounts',lambda:None)  # only local synthetic mount fixture
    review=dict(schema='dropout_metadata_probe_control_review_v1',execution=w.NAME,job=w.JOB,
        worker_review_sha256=fixed['review_sha'], source_archive_sha256=w.sha(fixed['archive']),
        wrapper_sha256=w.sha(original_wrapper),full_test_report_sha256='1'*64,source_review_sha256='2'*64)
    raw=encoded(review)
    return {**fixed,'own':own,'control':control,'before':before,'control_source':control_source,
            'control_review':review,'control_raw':raw,'control_sha':w.sha(raw)}


def invoke(world, *, fail_commit=0, mode='ok', popen_error=False):
    volume=Volume(fail_commit); spawned=[]; clock=[0.0]
    process=Process(code=1 if mode=='worker_fail' else 0,
                    running=mode in ('timeout','unkillable','periodic'),unkillable=mode=='unkillable')
    def popen(cmd,**kwargs):
        spawned.append(cmd)
        assert volume.calls==['reload','commit']
        ledger=json.loads(world['ledger_path'].read_text())
        claim=json.loads((world['own']/'CLAIM.json').read_text())
        assert ledger['reserved_usd']==1 and ledger['entries'][-1]['job']=='20261201_ordinary_dropout_v1'
        assert ledger['reservations'][-1]['attempt_id']==claim['attempt_id']
        assert claim['acquired_ledger_sha256']==w.sha(world['ledger_path'].read_bytes())
        assert set(p.name for p in world['own'].iterdir())=={'review.json','source.tar.gz','CLAIM.json'}
        assert cmd[1:4]==['-I','-B','-c'] and '/opt/elva' in cmd[4]
        assert kwargs['cwd']==str(world['stage']) and kwargs['stderr']==subprocess.STDOUT
        if popen_error: raise OSError('synthetic spawn failed')
        observation=world['own']/'observation'; observation.mkdir()
        raw=encoded({'synthetic_fixture':True,'observed':{'gpu':'TEST-ONLY'}})
        (observation/'RUNTIME_OBSERVATION.json').write_bytes(raw)
        result=dict(execution=w.NAME,job=w.JOB,status='new_runtime_metadata_pending_supervisor',
            observation_sha256=w.sha(raw),original_guard_passed=True,
            supervisor_acceptance=False,launch_approval=False,failed_v1_values_reconstructed=False,
            optimizer_updates=0,pixels_read=0,training=False)
        if mode=='false_acceptance': result['supervisor_acceptance']=True
        if mode=='guard_false': result['original_guard_passed']=False
        if mode=='bad_observation': result['observation_sha256']='0'*64
        if mode=='bool_pixels': result['pixels_read']=False
        if mode!='worker_fail': (world['own']/'PROBE_RESULT_PENDING_REVIEW.json').write_bytes(encoded(result))
        if mode=='ledger_drift': world['ledger_path'].write_bytes(world['ledger_path'].read_bytes()+b'\n')
        if mode=='source_drift':
            p=world['stage']/'campaigns/elva_20261127/audit_pilot.py'; p.write_bytes(p.read_bytes()+b'\n')
        if mode in ('review_drift','archive_drift','claim_drift','control_drift'):
            p={'review_drift':world['own']/'review.json','archive_drift':world['own']/'source.tar.gz',
               'claim_drift':world['own']/'CLAIM.json','control_drift':world['control']/'control_review.json'}[mode]
            p.write_bytes(p.read_bytes()+b'\n')
        if mode=='large_log':
            kwargs['stdout'].write(b'x'*(m.LOG_LIMIT+1)); kwargs['stdout'].flush()
        return process
    try:
        result=m.experiment_body(world['control_raw'],world['control_sha'],world['review_raw'],
            world['archive'],volume=volume,popen=popen,monotonic=lambda:clock[0],
            wall_time=lambda:123.0,sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
        error=None
    except BaseException as exc:
        result=None; error=exc
    return result,error,volume,spawned,process


def test_success_reserve_before_worker_and_conservative_settle_once(world):
    result,error,volume,spawned,_=invoke(world)
    assert error is None
    assert len(spawned)==1 and volume.commits==3
    assert result['status']=='metadata_only_pending_independent_supervisor'
    assert result['provider_invoice'] is False and result['supervisor_acceptance'] is False
    ledger=json.loads(world['ledger_path'].read_text()); before=json.loads(world['before'])
    assert ledger['entries'][:-1]==before['entries']
    assert ledger['reservations'][:-1]==before['reservations']
    assert ledger['estimated_spent_usd']==pytest.approx(131.63333333333333)
    assert ledger['reserved_usd']==0 and ledger['remaining_operating_usd']==pytest.approx(58.366666666666674)
    assert ledger['authorization_amendments']==before['authorization_amendments']
    assert ledger['buffer_usd']==10 and ledger['entries'][-1]['estimated_usd']==1
    assert ledger['reservations'][-1]['open'] is False
    assert (world['control']/'LEDGER_BEFORE.json').read_bytes()==world['before']


@pytest.mark.parametrize('mode',['worker_fail','false_acceptance','guard_false','bool_pixels',
    'bad_observation','source_drift','timeout','review_drift','archive_drift','claim_drift',
    'control_drift','large_log'])
def test_worker_failures_preserved_and_settled_after_stop(world,mode):
    _,error,volume,spawned,process=invoke(world,mode=mode)
    assert isinstance(error,ValueError)
    assert len(spawned)==1
    assert (world['own']/'observation/RUNTIME_OBSERVATION.json').is_file()
    receipt=json.loads((world['control']/'WRAPPER_FAILED.json').read_text())
    assert receipt['type']=='ValueError' and receipt['error']==str(error)
    assert receipt['child_stopped'] is True
    ledger=json.loads(world['ledger_path'].read_text())
    assert ledger['reserved_usd']==0 and ledger['entries'][-1]['status']=='metadata_failed'
    if mode=='timeout': assert process.calls[0]=='terminate'


def test_popen_failure_settles_owned_reservation_without_retry(world):
    _,error,volume,spawned,_=invoke(world,popen_error=True)
    assert isinstance(error,OSError) and str(error)=='synthetic spawn failed'
    assert len(spawned)==1 and volume.commits==3
    assert json.loads(world['ledger_path'].read_text())['reserved_usd']==0


@pytest.mark.parametrize('commit',[1,2,3])
def test_commit_uncertainty_stops_no_retry_or_later_commit(world,commit):
    _,error,volume,spawned,_=invoke(world,fail_commit=commit)
    assert isinstance(error,OSError) and 'commit uncertainty' in str(error)
    assert volume.commits==commit
    assert len(spawned)==(0 if commit==1 else 1)
    ledger=json.loads(world['ledger_path'].read_text())
    if commit<3: assert ledger['reserved_usd']==1 and len(ledger['entries'])==17
    else: assert ledger['reserved_usd']==0 and len(ledger['entries'])==18
    assert (world['control']/'CONTROL_CLAIM.json').is_file()


def test_periodic_commit_failure_stops_worker_and_leaves_open(world):
    _,error,volume,spawned,process=invoke(world,fail_commit=2,mode='periodic')
    assert isinstance(error,OSError) and volume.commits==2
    assert process.calls[0]=='terminate' and len(spawned)==1
    assert json.loads(world['ledger_path'].read_text())['reserved_usd']==1


def test_live_child_never_settled(world):
    _,error,volume,_,process=invoke(world,mode='unkillable')
    assert isinstance(error,ValueError) and 'deadline' in str(error)
    assert process.calls==['terminate',('wait',10),'kill',('wait',5)]
    ledger=json.loads(world['ledger_path'].read_text())
    assert ledger['reserved_usd']==1 and len(ledger['entries'])==17
    assert any('child still live' in note for note in error.__notes__)


def test_foreign_ledger_drift_preserved_no_settlement(world):
    _,error,volume,_,_=invoke(world,mode='ledger_drift')
    assert isinstance(error,ValueError) and 'reservation changed' in str(error)
    assert json.loads(world['ledger_path'].read_text())['reserved_usd']==1
    assert any('Ledger changed before owned settlement' in n for n in error.__notes__)


@pytest.mark.parametrize('kind',['old_ledger','existing_output','bad_sha','bad_wrapper','bad_archive'])
def test_preflight_failure_no_provider_worker_or_ledger_write(world,kind):
    if kind=='old_ledger':
        d=json.loads(world['before']); d['authorized_total_usd']=100
        world['ledger_path'].write_bytes(encoded(d))
    elif kind=='existing_output': world['own'].mkdir()
    elif kind=='bad_sha': world['control_sha']='0'*64
    elif kind=='bad_wrapper': world['control_source'].write_bytes(b'changed')
    else: world['archive']+=b'changed'
    before=world['ledger_path'].read_bytes()
    _,error,volume,spawned,_=invoke(world)
    assert isinstance(error,ValueError) and spawned==[] and volume.commits==0
    assert world['ledger_path'].read_bytes()==before
    assert not world['control'].exists()


def test_secondary_failure_record_does_not_replace_original(world,monkeypatch):
    original=w.write_new
    def fail(path,value):
        if path.name=='WRAPPER_FAILED.json': raise OSError('secondary disk error')
        return original(path,value)
    monkeypatch.setattr(w,'write_new',fail)
    _,error,volume,_,_=invoke(world,mode='worker_fail')
    assert isinstance(error,ValueError) and str(error)=='Metadata worker exited 1'
    assert any('secondary disk error' in note for note in error.__notes__)
    assert json.loads(world['ledger_path'].read_text())['reserved_usd']==0


class SDK:
    """Inert declarations only; there is deliberately no run/spawn/network API."""
    def __init__(self):
        self.calls=[]; self.files=[]; self.function_options=None
        owner=self
        class App:
            def __init__(self,*args,**kwargs): owner.calls.append(('App',args,kwargs))
            def function(self,**options):
                owner.function_options=options
                def decorate(fn):
                    # Mirror installed SDK app.py's actual non-serialized rule.
                    if '<locals>' in fn.__qualname__.split('.'):
                        raise ValueError('SDK requires a module-global non-serialized function')
                    return fn
                return decorate
        class VolumeFactory:
            @staticmethod
            def from_name(name):
                owner.calls.append(('Volume',name))
                return types.SimpleNamespace(with_mount_options=lambda **kw:(name,kw))
        class Image:
            @classmethod
            def debian_slim(cls,**kw): owner.calls.append(('base',kw)); return cls()
            def pip_install(self,*packages): owner.calls.append(('packages',packages)); return self
            def env(self,env): owner.calls.append(('environment',dict(env))); return self
            def add_local_file(self,local,remote): owner.files.append((Path(local),remote)); return self
        self.App=App; self.Volume=VolumeFactory; self.Image=Image


def test_actual_image_declarations_use_exact_source_and_no_secret(world):
    sdk=SDK()
    app,fn=m.build_app(sdk,world['stage'],world['control_source'],world['review'],world['control_review'])
    assert callable(fn) and app is not None
    assert fn is m.experiment and fn.__qualname__=='experiment'
    assert sdk.calls[0]==('App',(m.APP_NAME,),{'include_source':False})
    assert ('packages',m.PACKAGES) in sdk.calls
    assert ('environment',m.ENVIRONMENT) in sdk.calls
    options=sdk.function_options
    assert {k:v for k,v in options.items() if k not in ('image','volumes')}==dict(
        gpu='A10G',timeout=600,startup_timeout=300,cpu=(4,4),memory=(16384,16384),
        retries=0,max_containers=1,scaledown_window=2,include_source=False)
    assert options['volumes']['/data']==('umd-fibroid',{'read_only':True})
    assert len(sdk.files)==50 and 'secrets' not in options
    expected={str(w.SOURCE_ROOT/n) for n in world['review']['source_files']}|{str(m.CONTROL_SOURCE)}
    assert {remote for _,remote in sdk.files}==expected
    assert not hasattr(m,'modal') and not hasattr(m,'launch')


@pytest.mark.parametrize('kind',['drift','map','extra','empty_directory','symlink'])
def test_image_gates_run_before_any_sdk_activity(world,kind):
    review=copy.deepcopy(world['review'])
    path=world['stage']/'campaigns/elva_20261127/audit_pilot.py'
    if kind=='drift': path.write_bytes(path.read_bytes()+b'\n')
    elif kind=='map': review['source_files'][w.WORKER_REL]='0'*64
    elif kind=='extra': (world['stage']/'extra.py').write_text('unreviewed')
    elif kind=='empty_directory': (world['stage']/'extra').mkdir()
    else:
        saved=world['stage'].parent/'saved.py'; path.rename(saved); path.symlink_to(saved)
    sdk=SDK()
    with pytest.raises(ValueError):
        m.build_app(sdk,world['stage'],world['control_source'],review,world['control_review'])
    assert sdk.calls==[] and sdk.files==[]


def test_atomic_ledger_compare_preserves_foreign_change(world,monkeypatch):
    real=m.write_bytes_new
    changed=world['before']+b'\n'
    def race(path,raw):
        real(path,raw)
        if path.suffix=='.tmp': world['ledger_path'].write_bytes(changed)
    monkeypatch.setattr(m,'write_bytes_new',race)
    new=m.reserve(json.loads(world['before']),'a'*32,world['review_sha'],1.0)
    with pytest.raises(ValueError,match='during replacement'):
        m.replace_ledger(world['before'],new,'a'*32)
    assert world['ledger_path'].read_bytes()==changed
    assert len(list(world['ledger_path'].parent.glob('runtime_probe_*.tmp')))==1


@pytest.mark.parametrize('kind',['valid','wrong_input','wrong_output','child_alias'])
def test_actual_known_mount_validation_with_local_aliases(world,tmp_path,monkeypatch,kind):
    # Exercise the real function, not the world fixture's no-op.
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('probe_wrapper_mount_test',Path(__file__).parents[1]/m.WRAPPER_REL)
    isolated=module_from_spec(spec); spec.loader.exec_module(isolated)
    root=tmp_path/'mounted_runs'; root.mkdir()
    inp=tmp_path/'mounted_input'; inp.mkdir()
    wrong=tmp_path/'foreign'; wrong.mkdir()
    campaign=root/'elva_campaign_20261127'; campaign.mkdir()
    alias_runs=tmp_path/'runs'; alias_runs.symlink_to(wrong if kind=='wrong_output' else root)
    alias_data=tmp_path/'data'; alias_data.symlink_to(wrong if kind=='wrong_input' else inp)
    monkeypatch.setattr(isolated,'RUNS',root); monkeypatch.setattr(isolated,'INPUT',inp)
    monkeypatch.setattr(isolated,'CAMPAIGN',campaign)
    monkeypatch.setattr(isolated,'LEDGER',world['ledger_path'])
    monkeypatch.setattr(isolated,'OWN',world['own'])
    real_path=Path
    monkeypatch.setattr(isolated,'Path',lambda s: {'/runs':alias_runs,'/data':alias_data}.get(str(s),real_path(s)))
    if kind=='child_alias':
        campaign.rmdir(); campaign.symlink_to(wrong)
    if kind=='valid': isolated.verify_mounts()
    else:
        with pytest.raises(ValueError): isolated.verify_mounts()


def test_fresh_staged_control_import_has_no_provider_or_training(world,tmp_path):
    control_stage=tmp_path/'separate_control'
    target=control_stage/m.WRAPPER_REL; target.parent.mkdir(parents=True)
    target.write_bytes(world['control_source'].read_bytes())
    code=r'''
import importlib.abc,sys
from pathlib import Path
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='modal' or fullname.startswith('modal.') or fullname=='wandb' or fullname.startswith('wandb.'):
            raise AssertionError('Provider imported in control import test')
sys.meta_path.insert(0,Block());sys.path[:0]=sys.argv[1:3]
from campaigns.elva_20261127 import dropout_runtime_probe_wrapper as m
assert Path(m.__file__).absolute()==Path(sys.argv[2])/m.WRAPPER_REL
assert Path(m.worker.__file__).absolute()==Path(sys.argv[1])/m.worker.WORKER_REL
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
assert not hasattr(m,'launch') and not hasattr(m,'modal')
print('isolated_control_import_only')
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(world['stage']),str(control_stage)],
        cwd=tmp_path,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    assert result.stdout.strip()=='isolated_control_import_only'


def test_installed_sdk_actual_global_predicate_without_sdk_import():
    # Execute only the inspected pure one-function AST, never import Modal.
    path=Path(sys.executable).parent.parent/'lib/python3.11/site-packages/modal/_utils/function_utils.py'
    node=next(n for n in ast.parse(path.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='is_global_object')
    module=ast.Module(body=[node],type_ignores=[])
    namespace={}
    exec(compile(module,str(path),'exec'),namespace)
    assert namespace['is_global_object'](m.experiment.__qualname__) is True
    assert namespace['is_global_object']('build_app.<locals>.experiment') is False


def test_global_cloud_entry_composes_fixed_volume_with_inert_sdk(monkeypatch):
    events=[]; volume=object()
    def from_name(name): events.append(name); return volume
    monkeypatch.setitem(sys.modules,'modal',types.SimpleNamespace(
        Volume=types.SimpleNamespace(from_name=from_name)))
    def body(*args,**kwargs):
        assert args==(b'control','sha',b'worker',b'archive')
        assert kwargs=={'volume':volume}
        return {'synthetic_only':True}
    monkeypatch.setattr(m,'experiment_body',body)
    assert m.experiment(b'control','sha',b'worker',b'archive')=={'synthetic_only':True}
    assert events==['umd-fibroid-elva-runs']


def test_actual150_baseline_rejected_before_reservation_commit_worker(world):
    old=json.loads((Path(__file__).parents[1]/'campaigns/elva_20261127/run_outputs/ordinary_dropout_v1_cloud_failure_readback_20261202.json').read_text())['ledger']['raw'].encode()
    world['ledger_path'].write_bytes(old)
    _,error,volume,spawned,_=invoke(world)
    assert isinstance(error,ValueError) and 'baseline' in str(error)
    assert volume.commits==0 and spawned==[] and world['ledger_path'].read_bytes()==old
    assert not world['control'].exists()


@pytest.mark.parametrize('operation',['file','directory'])
def test_primary_fsync_failure_not_replaced_by_secondary_descriptor_close(tmp_path,monkeypatch,operation):
    original=OSError('original fsync');closed=[];real_close=m.os.close
    def fsync(fd): raise original
    def close(fd):
        real_close(fd);closed.append(fd);raise OSError('secondary close')
    monkeypatch.setattr(m.os,'fsync',fsync);monkeypatch.setattr(m.os,'close',close)
    with pytest.raises(OSError) as caught:
        if operation=='file': m.write_bytes_new(tmp_path/'partial.json',b'owned bytes')
        else: m.sync_dir(tmp_path)
    assert caught.value is original and len(closed)==1
    assert any('secondary close' in n for n in original.__notes__)
    if operation=='file': assert (tmp_path/'partial.json').read_bytes()==b'owned bytes'


def test_new_receipt_returns_actual_exclusive_descriptor_identity(tmp_path):
    path=tmp_path/'owned.json'
    identity=m.write_bytes_new(path,b'owned bytes')
    current=path.stat()
    assert identity==(current.st_dev,current.st_ino) and path.read_bytes()==b'owned bytes'


def test_replacement_during_directory_sync_cannot_be_adopted(tmp_path,monkeypatch):
    path=tmp_path/'owned.json';original=m.sync_dir
    def replaced(parent):
        original(parent)
        path.rename(tmp_path/'retained_original.json')
        path.write_bytes(b'owned bytes')
    monkeypatch.setattr(m,'sync_dir',replaced)
    with pytest.raises(ValueError,match='receipt identity'):
        m.write_bytes_new(path,b'owned bytes')
    assert (tmp_path/'retained_original.json').read_bytes()==b'owned bytes'
    assert path.read_bytes()==b'owned bytes'

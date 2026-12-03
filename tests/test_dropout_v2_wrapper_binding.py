"""Adversarial v2 wrapper binding tests; all IO confined to synthetic tmp paths."""
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_modal_dropout_v2 import case, invoke, ledger, assert_not_success, REPO, actual_evidence
from tests.test_modal_dropout import Proc, _FakeImage
from campaigns.elva_20261127 import dropout_production_contract_v2 as c
from campaigns.elva_20261127 import dropout_production_worker_v2 as worker
from campaigns.elva_20261127 import dropout_packaging_contract_v2 as pkg
from tests.test_dropout_packaging_contract_v2 import stage_tree
from tests.test_dropout_production_contract_v2 import ledger_raw


@pytest.mark.parametrize('fault',[
    'source_files_sha256','training_source_sha256','pipeline_complete_sha256',
    'artifact_inventory_sha256','missing_inventory','pipeline_contents','changed_artifact',
    'extra_artifact','study_root','results_root','reservation_changed','forbidden_acceptance',
    'mask_batches','eval_dropout','wrong_volumes','wrong_montages','runtime_packet','runtime_owner',
])
def test_actual_candidate_binds_artifacts_and_full_schema(case,fault):
    def tamper(cmd,env=None):
        proc=case['popen'](cmd,env=env);own=case['own'];path=own/worker.COMPLETE_NAME
        value=json.loads(path.read_bytes())
        if fault.endswith('sha256'):value[fault]='0'*64
        elif fault=='missing_inventory':value.pop('artifact_inventory')
        elif fault=='pipeline_contents':value['pipeline']['audit']['optimizer_updates_performed_by_auditor']=1
        elif fault=='changed_artifact':(own/'source'/pkg.AUDIT_PILOT_REL).write_text('mutated')
        elif fault=='extra_artifact':(own/'extra').write_text('extra')
        elif fault in ('study_root','results_root'):value[fault]=str(own/'wrong')
        elif fault=='reservation_changed':
            x=ledger(case);x['reservations'][-1]['owner']='foreign';case['ledger'].write_text(json.dumps(x))
        elif fault=='forbidden_acceptance':(own/'AUDIT_PASSED.json').write_text('{}')
        else:
            complete_path=own/'study'/worker.pipe.COMPLETE_NAME
            complete=json.loads(complete_path.read_bytes())
            arm=complete['audit']['arm_results']['control']
            if fault=='mask_batches':arm['streams']['checked_mask_batches']=8
            elif fault=='eval_dropout':arm['phases']['best']['dropout_active_during_eval']=True
            elif fault=='wrong_volumes':arm['phases']['best']['volumes']=1
            elif fault=='wrong_montages':arm['phases']['final']['montages']=1
            elif fault=='runtime_packet':complete['runtime_gate']['packet']['failure']='bad'
            elif fault=='runtime_owner':complete['execution_directory_identity']=[0,0]
            raw=json.dumps(complete).encode();complete_path.write_bytes(raw)
            value['pipeline']=complete;value['pipeline_complete_sha256']=hashlib.sha256(raw).hexdigest()
        path.write_text(json.dumps(value));return proc
    with pytest.raises((ValueError,RuntimeError,OSError)):invoke(case,popen=tamper)
    assert case['state']['calls']==1
    if fault=='reservation_changed':
        assert ledger(case)['reservations'][-1]['open'] is True
        assert not any(x.get('job')==c.JOB for x in ledger(case)['entries'])


@pytest.mark.parametrize('name',['FAILED_attempt_x.json','PIPELINE_FAILED_attempt_x.json',
    'WRAPPER_FAILED_attempt_x.json','PRODUCTION_INVALIDATED_x.json',
    'PRODUCTION_COMPLETE_PENDING_SUPERVISOR_rejected_x.json','PIPELINE_COMPLETE_rejected_x.json',
    'WRAPPER_FAILED.json','WRAPPER_INVALIDATED_x.json'])
@pytest.mark.parametrize('kind',['file','dangling_symlink'])
def test_every_failure_record_rejects_even_if_worker_exit_zero(case,name,kind):
    def poison(cmd,env=None):
        proc=case['popen'](cmd,env=env);path=case['own']/name
        if kind=='file':path.write_text('{}')
        else:path.symlink_to(case['own']/'absent')
        return proc
    with pytest.raises((ValueError,RuntimeError,OSError)):invoke(case,popen=poison)
    assert (case['own']/name).exists() or (case['own']/name).is_symlink()


@pytest.mark.parametrize('commit_number',[1,2,3,4])
def test_commit_lost_ack_means_unknown_not_rollback_or_reopen(case,commit_number):
    calls=[];cloud=[];primary=OSError('ACK_LOST_AFTER_COMMIT')
    def commit():
        calls.append(1);cloud.append(copy.deepcopy(ledger(case))) # actual simulated commit
        if len(calls)==commit_number:raise primary
    case['volume'].commit=commit
    with pytest.raises(OSError) as caught:invoke(case)
    assert caught.value is primary and primary.ledger_uncertain is True
    assert len(calls)==commit_number # no subsequent commit/reopen/retry
    value=ledger(case);assert value==cloud[-1]
    assert value['reservations'][-1]['open'] is (commit_number!=4)
    assert len(value['entries'])==(19 if commit_number==4 else 18)
    assert case['state']['calls']==(1 if commit_number>=3 else 0)


@pytest.mark.parametrize('phase',['reserve','settlement'])
def test_replacement_succeeds_then_ack_lost_preserves_actual_bytes(case,monkeypatch,phase):
    m=case['m'];real=m.os.replace;primary=OSError('REPLACE_ACK_LOST');calls=[]
    def replace(src,dst,**kwargs):
        result=real(src,dst,**kwargs);calls.append(str(src))
        if str(src).startswith(phase+'_'):raise primary
        return result
    monkeypatch.setattr(m.os,'replace',replace)
    with pytest.raises(OSError) as caught:invoke(case)
    assert caught.value is primary and primary.ledger_uncertain
    value=ledger(case)
    assert len(calls)==(1 if phase=='reserve' else 2)
    assert value['reservations'][-1]['open'] is (phase=='reserve')
    assert case['volume'].commits==(0 if phase=='reserve' else 3)


def test_settlement_commit_then_readback_failure_does_not_reopen(case,monkeypatch):
    m=case['m'];real=m.pkg.read_bound;calls=[];primary=OSError('POSTCOMMIT_READBACK_LOST')
    def commit():calls.append(1)
    case['volume'].commit=commit
    def read(path,**kw):
        if Path(path)==case['ledger'] and len(calls)>=4:raise primary
        return real(path,**kw)
    monkeypatch.setattr(m.pkg,'read_bound',read)
    with pytest.raises(OSError) as caught:invoke(case)
    assert caught.value is primary and primary.ledger_uncertain
    assert len(calls)==4 and ledger(case)['reservations'][-1]['open'] is False
    assert len(ledger(case)['entries'])==19


@pytest.mark.parametrize('relative',[pkg.AUDIT_PILOT_REL,pkg.PACKAGING_HELPER_REL,'fibroid/losses.py'])
@pytest.mark.parametrize('root',['staged','saved'])
def test_late_source_drift_cannot_become_success_via_new_inventory(case,relative,root):
    def mutate(cmd,env=None):
        # Saved-source mutation before actual worker must fail its source check.
        if root=='saved':
            (case['own']/'source'/relative).write_text('changed before inventory')
        proc=case['popen'](cmd,env=env)
        if root=='staged':(case['source']/relative).write_text('changed after worker')
        return proc
    with pytest.raises((ValueError,RuntimeError,OSError)):invoke(case,popen=mutate)
    assert_not_success(case)


@pytest.mark.parametrize('kind',['changed','extra','removed'])
def test_output_commit_artifact_mutation_refused(case,kind):
    calls=[]
    def commit():
        calls.append(1)
        if len(calls)==3:
            p=case['own']/'study'/worker.pipe.COMPLETE_NAME
            if kind=='changed':p.write_text('{}')
            elif kind=='extra':(case['own']/'extra').write_text('extra')
            else:p.unlink()
    case['volume'].commit=commit
    with pytest.raises((ValueError,RuntimeError,OSError)):invoke(case)
    assert len(calls)==3 and ledger(case)['reservations'][-1]['open'] is True


def test_foreign_pending_replacement_is_never_renamed_or_deleted(case):
    calls=[];foreign=b'{"foreign":true}'
    def commit():
        calls.append(1)
        if len(calls)==3:
            path=case['own']/worker.COMPLETE_NAME
            path.rename(case['own']/'original_candidate.json');path.write_bytes(foreign)
    case['volume'].commit=commit
    with pytest.raises((ValueError,OSError)):invoke(case)
    assert (case['own']/worker.COMPLETE_NAME).read_bytes()==foreign
    assert (case['own']/'original_candidate.json').is_file()
    records=[json.loads(p.read_bytes()) for p in case['own'].glob('WRAPPER_FAILED_attempt_*')]
    assert records and records[0]['candidate_invalidation']['candidate_moved_or_deleted'] is False


def test_foreign_own_namespace_never_receives_failure_or_candidate(case):
    calls=[];foreign=case['root']/'original_own'
    def commit():
        calls.append(1)
        if len(calls)==3:
            case['own'].rename(foreign);case['own'].mkdir();(case['own']/'owner.txt').write_text('foreign')
    case['volume'].commit=commit
    with pytest.raises((ValueError,OSError)):invoke(case)
    assert sorted(p.name for p in case['own'].iterdir())==['owner.txt']
    assert (foreign/worker.COMPLETE_NAME).is_file()
    assert len(calls)==3


def test_live_child_cannot_be_settled(case):
    class Alive:
        returncode=None
        def poll(self):return None
        def terminate(self):raise OSError('TERM_FAIL')
        def kill(self):raise OSError('KILL_FAIL')
        def wait(self,timeout):raise OSError('WAIT_FAIL')
    clock=[0.]
    def sleep(_):clock[0]+=c.TIMEOUT
    with pytest.raises(TimeoutError) as caught:
        invoke(case,popen=lambda *a,**kw:Alive(),monotonic=lambda:clock[0],sleep=sleep)
    assert ledger(case)['reservations'][-1]['open'] is True
    assert len(ledger(case)['entries'])==18
    assert 'TERM_FAIL' in str(caught.value.__notes__)


@pytest.mark.parametrize('key',['entries','reservations','authorization_amendments'])
def test_entire_acquired_history_drift_not_just_open_row(case,key):
    def mutate(cmd,env=None):
        proc=case['popen'](cmd,env=env);value=ledger(case)
        value[key][0]['foreign_change']='changed';case['ledger'].write_text(json.dumps(value))
        return proc
    with pytest.raises((ValueError,RuntimeError,OSError)):invoke(case,popen=mutate)
    assert ledger(case)[key][0]['foreign_change']=='changed'
    assert len(ledger(case)['entries'])==18


def test_directory_close_after_confirmed_settlement_cannot_return_success(case,monkeypatch):
    m=case['m'];real=m.BoundDirectory.close;fired=[]
    def close(self,primary=None):
        result=real(self,primary)
        if self.path==case['own'] and ledger(case)['reservations'][-1]['open'] is False and not fired:
            fired.append(1);return OSError('OWN_FINAL_CLOSE_FAILED')
        return result
    monkeypatch.setattr(m.BoundDirectory,'close',close)
    with pytest.raises(OSError,match='OWN_FINAL_CLOSE_FAILED'):invoke(case)
    assert fired and ledger(case)['reservations'][-1]['open'] is False
    assert list(case['own'].glob('WRAPPER_FAILED_attempt_*'))


@pytest.mark.parametrize('name',['CLAIM.json','WRAPPER_STARTED.json','review.json'])
def test_fsynced_setup_record_failure_prevents_worker(case,monkeypatch,name):
    m=case['m'];real=m.BoundDirectory.write_new;primary=OSError('SETUP_RECORD_FAILURE')
    def write(self,target,raw):
        value=real(self,target,raw)
        if target==name:raise primary
        return value
    monkeypatch.setattr(m.BoundDirectory,'write_new',write)
    with pytest.raises(OSError) as caught:invoke(case)
    assert caught.value is primary and case['state']['calls']==0
    if name=='CLAIM.json':assert case['ledger'].read_bytes()==ledger_raw()


def test_mount_mapping_rechecked_after_worker(case,monkeypatch):
    m=case['m'];real=m.verify_mounts
    def verify():
        if case['state']['calls']:raise ValueError('PROVIDER_MAPPING_CHANGED')
        return real()
    monkeypatch.setattr(m,'verify_mounts',verify)
    with pytest.raises(ValueError,match='PROVIDER_MAPPING_CHANGED'):invoke(case)


def test_exclusive_record_refuses_existing_and_checks_exact_readback(case,monkeypatch,tmp_path):
    m=case['m'];path=tmp_path/'owned';path.mkdir();owner=m.BoundDirectory(path)
    try:
        owner.write_new('one.json',b'first')
        with pytest.raises(FileExistsError):owner.write_new('one.json',b'second')
        assert (path/'one.json').read_bytes()==b'first'
        read=m.os.read
        def corrupt(fd,n):
            result=read(fd,n);return b'wrong' if result else result
        monkeypatch.setattr(m.os,'read',corrupt)
        with pytest.raises(ValueError,match='readback'):owner.write_new('two.json',b'second')
    finally:owner.close()


def staged_inert_import(tmp_path,omit=None):
    stage,base,full=stage_tree(tmp_path/'stage')
    if omit is not None:(stage/omit).unlink()
    evidence=stage/'resource-evidence';evidence.mkdir()
    names={'smoke_supervisor.json':c.SMOKE_SUPERVISOR_REL,'smoke_complete.json':c.SMOKE_COMPLETE_REL,
           'failed_v1.json':c.FAILED_V1_REL,'probe_observation.json':c.PROBE_OBSERVATION_REL,
           'probe_acceptance.json':c.PROBE_ACCEPTANCE_REL}
    for name,rel in names.items():(evidence/name).write_bytes(actual_evidence(rel))
    script=r'''
import sys,types,pathlib,importlib,hashlib
stage=pathlib.Path(sys.argv[1]);repo=pathlib.Path(sys.argv[2])
sys.path=[str(stage)]+[p for p in sys.path if p and pathlib.Path(p).resolve()!=repo]
files=[];functions={}
class Surface:
 def __init__(self,*a,**kw):pass
 @classmethod
 def from_name(cls,*a,**kw):return cls()
 @classmethod
 def debian_slim(cls,*a,**kw):return cls()
 def pip_install(self,*a,**kw):return self
 def env(self,*a,**kw):return self
 def add_local_file(self,src,dst):files.append((str(src),str(dst)));return self
 def with_mount_options(self,**kw):return self
 def function(self,**kw):
  def deco(fn):functions[fn.__name__]=kw;return fn
  return deco
sdk=types.ModuleType('modal');sdk.is_local=lambda:False
sdk.App=sdk.Image=sdk.Volume=sdk.Secret=Surface
sys.modules['modal']=sdk
c=importlib.import_module('campaigns.elva_20261127.dropout_production_contract_v2');c.SOURCE=stage
m=importlib.import_module('campaigns.elva_20261127.modal_dropout_v2')
pkg=m.pkg;rels=pkg.packaging_candidate_rels()
full={r:hashlib.sha256((stage/r).read_bytes()).hexdigest() for r in rels}
pkg.verify_packaging_source_files(stage,{r:full[r] for r in c.FILES},full,packaging_helper_sha256=full[pkg.PACKAGING_HELPER_REL])
assert len(full)==29
m.verify_evidence()
assert not hasattr(m,'launch')
actual={pathlib.Path(dst).relative_to(stage).as_posix() for src,dst in files
        if pathlib.Path(dst).relative_to(stage).parts[0]=='campaigns'}
assert actual==set(rels),(actual,set(rels))
for name,module in list(sys.modules.items()):
 if name.startswith(('campaigns.elva_20261127.','fibroid.')):
  assert pathlib.Path(module.__file__).is_relative_to(stage),(name,module.__file__)
assert functions['experiment']['retries']==0
print('EXACT29_INERT_WRAPPER_OK_NOT_LAUNCH')
'''
    return subprocess.run([sys.executable,'-B','-c',script,str(stage),str(REPO)],
        cwd=tmp_path,env={**os.environ,'PYTHONPATH':str(stage),'PYTHONDONTWRITEBYTECODE':'1'},
        capture_output=True,text=True,timeout=45)


def test_fresh_exact29_inert_staged_wrapper_import(tmp_path):
    result=staged_inert_import(tmp_path)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'EXACT29_INERT_WRAPPER_OK_NOT_LAUNCH' in result.stdout


@pytest.mark.parametrize('name',['budget_v4.py','audit_pilot.py','dropout_runtime_gate_v2.py','launch_dropout_v2.py'])
def test_missing_actual_stage_dependency_refuses(tmp_path,name):
    result=staged_inert_import(tmp_path,'campaigns/elva_20261127/'+name)
    assert result.returncode!=0
    assert name.removesuffix('.py') in result.stdout+result.stderr


@pytest.mark.parametrize('name',['smoke_complete.json','probe_acceptance.json'])
def test_local_image_requires_all_five_raw_evidence(case,monkeypatch,name):
    m=case['m'];monkeypatch.setattr(m,'REPO',case['source'])
    monkeypatch.setattr(m,'LOCAL_EVIDENCE_DIR',case['evidence'])
    monkeypatch.setattr(sys.modules['modal'],'is_local',lambda:True)
    (case['evidence']/name).unlink()
    with pytest.raises(FileNotFoundError):m.stage_image(_FakeImage())


@pytest.mark.parametrize('entry',['mkdir','child_directory'])
def test_review_directory_swap_during_parent_fsync_is_not_adopted(case,monkeypatch,tmp_path,entry):
    m=case['m'];base=tmp_path/'parent';base.mkdir();owner=m.BoundDirectory(base)
    original=m.os.fsync;fired=[];child=None
    parent_identity=m.gate._identity(owner.fds[-1])
    def fsync(fd):
        original(fd)
        if m.gate._identity(fd)==parent_identity and (base/'child').exists() and not fired:
            fired.append(1);(base/'child').rename(base/'retained_child')
            (base/'child').mkdir();(base/'child/foreign.txt').write_text('foreign')
    monkeypatch.setattr(m.os,'fsync',fsync)
    try:
        with pytest.raises((ValueError,OSError)):
            child=owner.mkdir('child') if entry=='mkdir' else m._child_directory(owner,'child')
        assert fired and (base/'child/foreign.txt').read_text()=='foreign'
        assert sorted(x.name for x in (base/'child').iterdir())==['foreign.txt']
    finally:
        if child is not None:child.close()
        owner.close()


def test_review_nested_ancestor_swap_with_same_file_inode_refused(case,monkeypatch,tmp_path):
    m=case['m'];base=tmp_path/'owned_nested';base.mkdir();owner=m.BoundDirectory(base)
    replacement=tmp_path/'replacement';replacement.mkdir()
    fsync=m.os.fsync;close=m.BoundDirectory.close;linked=[];swapped=[]
    def link_before_file_token(fd):
        fsync(fd)
        target=base/'nested/item.json'
        if target.exists() and not linked:
            linked.append(1);os.link(target,replacement/'item.json')
    def swap_after_child_cleanup(self,primary=None):
        value=close(self,primary)
        if self.path==base/'nested' and linked and not swapped:
            swapped.append(1);self.path.rename(base/'retained_nested');replacement.rename(self.path)
        return value
    monkeypatch.setattr(m.os,'fsync',link_before_file_token)
    monkeypatch.setattr(m.BoundDirectory,'close',swap_after_child_cleanup)
    try:
        with pytest.raises((ValueError,OSError)):
            m._write_relative(owner,'nested/item.json',b'unchanged')
        assert linked and swapped
        assert (base/'nested/item.json').stat().st_ino==(base/'retained_nested/item.json').stat().st_ino
    finally:owner.close()


@pytest.mark.parametrize('commit_number',[1,2,3,4])
def test_review_unknown_commit_forbids_all_later_volume_mutations(case,monkeypatch,commit_number):
    m=case['m'];unknown=[];mutations=[];calls=[];primary=OSError('UNKNOWN_COMMIT')
    for name in ('write','mkdir','replace'):
        original=getattr(m.os,name)
        def operation(*args,_name=name,_original=original,**kwargs):
            if unknown:mutations.append(_name)
            return _original(*args,**kwargs)
        monkeypatch.setattr(m.os,name,operation)
    def commit():
        calls.append(1)
        if len(calls)==commit_number:unknown.append(1);raise primary
    case['volume'].commit=commit
    with pytest.raises(OSError) as caught:invoke(case)
    assert caught.value is primary and primary.ledger_uncertain
    assert len(calls)==commit_number and mutations==[]
    assert ledger(case)['reservations'][-1]['open'] is (commit_number!=4)


@pytest.mark.parametrize('fail_commit',[3,4])
def test_review_unknown_secondary_failure_commit_stops_all_mutation(case,monkeypatch,fail_commit):
    m=case['m'];primary=RuntimeError('PRIMARY_SPAWN');unknown=[];writes=[];calls=[]
    original=m.os.write
    def write(*a,**kw):
        if unknown:writes.append(1)
        return original(*a,**kw)
    monkeypatch.setattr(m.os,'write',write)
    def commit():
        calls.append(1)
        if len(calls)==fail_commit:unknown.append(1);raise OSError('SECONDARY_UNKNOWN_COMMIT')
    case['volume'].commit=commit
    def spawn(*a,**kw):raise primary
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=spawn)
    assert caught.value is primary and 'SECONDARY_UNKNOWN_COMMIT' in str(primary.__notes__)
    assert primary.ledger_uncertain and len(calls)==fail_commit and writes==[]
    assert ledger(case)['reservations'][-1]['open'] is (fail_commit==3)


@pytest.mark.parametrize('kind',['changed','extra','removed'])
def test_review_final_callback_artifact_change_cannot_return_success(case,monkeypatch,kind):
    m=case['m'];closed=[];fired=[];close=m.BoundDirectory.close;prior=m.c.check_prior
    def close_owner(self,primary=None):
        value=close(self,primary)
        if self.path==case['own']:closed.append(1)
        return value
    def mutate_after_last_prior(root):
        value=prior(root)
        if closed and not fired:
            fired.append(1);target=case['own']/'study'/worker.pipe.COMPLETE_NAME
            if kind=='changed':target.write_text('{}')
            elif kind=='extra':(case['own']/'late_extra.txt').write_text('late')
            else:target.unlink()
        return value
    monkeypatch.setattr(m.BoundDirectory,'close',close_owner)
    monkeypatch.setattr(m.c,'check_prior',mutate_after_last_prior)
    with pytest.raises((ValueError,OSError)):invoke(case)
    assert fired
    assert ledger(case)['reservations'][-1]['open'] is False # already confirmed settlement; no reclaim


def test_review_partial_failure_filename_is_not_durable_failure_authority(case,monkeypatch):
    m=case['m'];write=m.BoundDirectory.write_new;primary=RuntimeError('PRIMARY_SPAWN')
    def partial(self,name,raw):
        if name.startswith('WRAPPER_FAILED_attempt_'):
            (self.path/name).write_bytes(b'{')
            raise OSError('PARTIAL_FAILURE_WRITE')
        return write(self,name,raw)
    monkeypatch.setattr(m.BoundDirectory,'write_new',partial)
    def spawn(*a,**kw):raise primary
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=spawn)
    assert caught.value is primary and 'PARTIAL_FAILURE_WRITE' in str(primary.__notes__)
    assert list(case['own'].glob('WRAPPER_FAILED_attempt_*'))
    assert ledger(case)['reservations'][-1]['open'] is True
    assert case['volume'].commits==2


def test_review_failure_receipt_mutation_during_commit_blocks_settlement(case):
    calls=[];primary=RuntimeError('PRIMARY_SPAWN')
    def commit():
        calls.append(1)
        if len(calls)==3:
            receipt=next(case['own'].glob('WRAPPER_FAILED_attempt_*'))
            receipt.write_bytes(b'{"foreign":true}')
    case['volume'].commit=commit
    def spawn(*a,**kw):raise primary
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=spawn)
    assert caught.value is primary and len(calls)==3
    assert ledger(case)['reservations'][-1]['open'] is True


@pytest.mark.parametrize('phase',['reserve','settlement'])
@pytest.mark.parametrize('same_bytes',[False,True])
def test_review_temp_identity_after_last_ledger_read_is_rebound(case,monkeypatch,phase,same_bytes):
    m=case['m'];read=m.pkg.read_bound;fired=[];prior_raw=[];foreign_raw=[]
    def replace_temp_after_read(path,**kw):
        value=read(path,**kw)
        temps=list(case['ledger'].parent.glob(phase+'_*.tmp'))
        if Path(path)==case['ledger'] and temps and not fired:
            fired.append(1);target=temps[0];prior_raw.append(value['raw'])
            raw=target.read_bytes() if same_bytes else b'{"foreign":true}'
            target.rename(target.with_suffix('.retained'))
            target.write_bytes(raw);foreign_raw.append((target,raw))
        return value
    monkeypatch.setattr(m.pkg,'read_bound',replace_temp_after_read)
    with pytest.raises((ValueError,OSError)):invoke(case)
    assert fired and case['ledger'].read_bytes()==prior_raw[0]
    target,raw=foreign_raw[0]
    assert target.read_bytes()==raw # never move/overwrite the foreign temp


@pytest.mark.parametrize('fault',['partial_write','fsync','readback','close'])
def test_failure_receipt_actual_io_failure_cannot_authorize_settlement(case,monkeypatch,fault):
    m=case['m'];tracked=set();fired=[];primary=RuntimeError('PRIMARY_SPAWN_IO')
    real={name:getattr(m.os,name) for name in ('open','write','fsync','read','close')}
    def opened(name,*args,**kwargs):
        fd=real['open'](name,*args,**kwargs)
        if str(name).startswith('WRAPPER_FAILED_attempt_'):tracked.add(fd)
        return fd
    def written(fd,raw):
        if fd in tracked and fault=='partial_write':
            real['write'](fd,raw[:7]);fired.append(fault);raise OSError('FAILURE_PARTIAL_WRITE')
        return real['write'](fd,raw)
    def synced(fd):
        if fd in tracked and fault=='fsync':
            fired.append(fault);raise OSError('FAILURE_FSYNC')
        return real['fsync'](fd)
    def read(fd,size):
        raw=real['read'](fd,size)
        if fd in tracked and fault=='readback' and raw:
            fired.append(fault);return b'x'+raw[1:]
        return raw
    def closed(fd):
        affected=fd in tracked;tracked.discard(fd);result=real['close'](fd)
        if affected and fault=='close':
            fired.append(fault);raise OSError('FAILURE_CLOSE_AFTER_ACTUAL_CLOSE')
        return result
    for name,fn in [('open',opened),('write',written),('fsync',synced),('read',read),('close',closed)]:
        monkeypatch.setattr(m.os,name,fn)
    def spawn(*a,**kw):raise primary
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=spawn)
    assert caught.value is primary and fired and primary.__notes__
    assert case['volume'].commits==2 and ledger(case)['reservations'][-1]['open'] is True
    assert not tracked # actual close attempted even with write/read/fsync/close failures


def test_failure_receipt_replacement_after_ledger_read_blocks_failure_commit(case,monkeypatch):
    m=case['m'];read=m.pkg.read_bound;fired=[];primary=RuntimeError('PRIMARY_SPAWN_BEFORE_COMMIT')
    def swapped(path,**kw):
        value=read(path,**kw)
        records=list(case['own'].glob('WRAPPER_FAILED_attempt_*'))
        if Path(path)==case['ledger'] and records and not fired:
            fired.append(1);target=records[0];target.rename(target.with_suffix('.retained'))
            target.write_bytes(b'{"foreign":true}')
        return value
    monkeypatch.setattr(m.pkg,'read_bound',swapped)
    def spawn(*a,**kw):raise primary
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=spawn)
    assert caught.value is primary and fired
    assert case['volume'].commits==2 and ledger(case)['reservations'][-1]['open'] is True


def test_unknown_periodic_commit_tears_down_child_without_failure_volume_writes(case,monkeypatch):
    m=case['m'];clock=[0.];proc=Proc(hang=True);calls=[];unknown=[];mutations=[]
    primary=OSError('PERIODIC_COMMIT_UNKNOWN')
    for name in ('write','mkdir','replace'):
        original=getattr(m.os,name)
        def operation(*a,_name=name,_original=original,**kw):
            if unknown:mutations.append(_name)
            return _original(*a,**kw)
        monkeypatch.setattr(m.os,name,operation)
    def commit():
        calls.append(1)
        if len(calls)==3:unknown.append(1);raise primary
    def sleep(_):clock[0]+=m.COMMIT_EVERY_SECONDS
    case['volume'].commit=commit
    with pytest.raises(OSError) as caught:
        invoke(case,popen=lambda *a,**kw:proc,monotonic=lambda:clock[0],sleep=sleep)
    assert caught.value is primary and primary.ledger_uncertain
    assert proc.terminated and proc.poll() is not None
    assert len(calls)==3 and mutations==[]
    assert ledger(case)['reservations'][-1]['open'] is True


@pytest.mark.parametrize('same_bytes',[False,True])
@pytest.mark.parametrize('when',['final_read','after_replace','after_commit'])
def test_failure_settlement_retains_receipt_authority_inside_transition(case,monkeypatch,same_bytes,when):
    m=case['m'];primary=RuntimeError('PRIMARY_SPAWN_TRANSITION');calls=[];fired=[];writes=[]
    read=m.pkg.read_bound;replace=m.os.replace;write=m.os.write;foreign=[]
    def swap():
        if fired:return
        fired.append(1);target=next(case['own'].glob('WRAPPER_FAILED_attempt_*.json'))
        raw=target.read_bytes() if same_bytes else b'{"foreign":true}'
        target.rename(target.with_suffix('.retained'));target.write_bytes(raw);foreign.append((target,raw))
    def read_then_swap(path,**kw):
        value=read(path,**kw)
        if (when=='final_read' and Path(path)==case['ledger']
                and list(case['ledger'].parent.glob('failed_settlement_*.tmp'))):swap()
        return value
    def replace_then_swap(src,dst,**kw):
        result=replace(src,dst,**kw)
        if when=='after_replace' and str(src).startswith('failed_settlement_'):swap()
        return result
    def commit():
        calls.append(1)
        if when=='after_commit' and len(calls)==4:swap()
    def write_after_fault(*a,**kw):
        if fired:writes.append(1)
        return write(*a,**kw)
    monkeypatch.setattr(m.pkg,'read_bound',read_then_swap)
    monkeypatch.setattr(m.os,'replace',replace_then_swap)
    monkeypatch.setattr(m.os,'write',write_after_fault)
    case['volume'].commit=commit
    def spawn(*a,**kw):raise primary
    with pytest.raises(RuntimeError) as caught:invoke(case,popen=spawn)
    assert caught.value is primary and fired and primary.__notes__
    assert len(calls)==(4 if when=='after_commit' else 3)
    assert ledger(case)['reservations'][-1]['open'] is (when=='final_read')
    if when!='final_read':assert primary.ledger_uncertain and writes==[]
    target,raw=foreign[0];assert target.read_bytes()==raw


@pytest.mark.parametrize('same_bytes',[False,True])
@pytest.mark.parametrize('when',['final_read','after_replace','after_commit'])
def test_success_settlement_retains_candidate_authority_inside_transition(case,monkeypatch,same_bytes,when):
    m=case['m'];calls=[];fired=[];writes=[];foreign=[]
    read=m.pkg.read_bound;replace=m.os.replace;write=m.os.write
    def swap():
        if fired:return
        fired.append(1);target=case['own']/'study'/worker.pipe.COMPLETE_NAME
        raw=target.read_bytes() if same_bytes else b'{"foreign":true}'
        target.rename(case['root']/'retained_pipeline_complete.json')
        target.write_bytes(raw);foreign.append((target,raw))
    def read_then_swap(path,**kw):
        value=read(path,**kw)
        if (when=='final_read' and Path(path)==case['ledger']
                and list(case['ledger'].parent.glob('settlement_*.tmp'))):swap()
        return value
    def replace_then_swap(src,dst,**kw):
        result=replace(src,dst,**kw)
        if when=='after_replace' and str(src).startswith('settlement_'):swap()
        return result
    def commit():
        calls.append(1)
        if when=='after_commit' and len(calls)==4:swap()
    def write_after_fault(*a,**kw):
        if fired:writes.append(1)
        return write(*a,**kw)
    monkeypatch.setattr(m.pkg,'read_bound',read_then_swap)
    monkeypatch.setattr(m.os,'replace',replace_then_swap)
    monkeypatch.setattr(m.os,'write',write_after_fault)
    case['volume'].commit=commit
    with pytest.raises((ValueError,OSError)) as caught:invoke(case)
    assert fired and len(calls)==(4 if when=='after_commit' else 3)
    assert ledger(case)['reservations'][-1]['open'] is (when=='final_read')
    if when!='final_read':assert caught.value.ledger_uncertain and writes==[]
    target,raw=foreign[0];assert target.read_bytes()==raw


@pytest.mark.parametrize('phase,has_owner,candidate,receipts',[
    ('reserve',True,None,None),('reserve',False,{},None),('reserve',False,None,[]),
    ('settlement',False,{},None),('settlement',True,None,None),('settlement',True,{},[]),
    ('failed_settlement',False,None,[]),('failed_settlement',True,{},[]),
    ('failed_settlement',True,None,None),('unsupported',False,None,None),
])
def test_wrong_transition_authority_refuses_before_transaction_write(case,monkeypatch,phase,has_owner,candidate,receipts):
    m=case['m'];case['own'].mkdir();owner=m.BoundDirectory(case['own']);writes=[]
    before=case['ledger'].read_bytes()
    def forbidden(*a,**kw):writes.append(1);raise AssertionError('transaction must not write')
    monkeypatch.setattr(m.BoundDirectory,'write_new',forbidden)
    try:
        with pytest.raises(ValueError):
            m.replace_ledger(object(),phase,before,before,case['volume'],1,
                owner=owner if has_owner else None,candidate=candidate,failure_receipts=receipts)
        assert writes==[] and case['volume'].commits==0 and case['ledger'].read_bytes()==before
        assert not m.JOURNAL.exists()
    finally:owner.close()


@pytest.mark.parametrize('phase',['reserve','settlement','failed_settlement'])
@pytest.mark.parametrize('when',['after_replace','parent_close','final_output_guard'])
@pytest.mark.parametrize('same_bytes',[False,True])
def test_ledger_destination_keeps_original_inode_through_final_cleanup(case,monkeypatch,phase,when,same_bytes):
    m=case['m'];fired=[];closed=[];calls=[];mutations=[];foreign=[]
    real_replace=m.os.replace;real_close=m.BoundDirectory.close
    real_guard=m.transition_output_guard;primary=RuntimeError('PRIMARY_SPAWN_LEDGER_CLEANUP')
    def swap():
        if fired:return
        fired.append(1);target=case['ledger'];raw=target.read_bytes()
        if not same_bytes:
            value=json.loads(raw);value['foreign_marker']='do not overwrite';raw=json.dumps(value).encode()
        target.rename(case['root']/('retained_'+phase+'_ledger.json'))
        target.write_bytes(raw);foreign.append(raw)
    def replaced(src,dst,**kw):
        result=real_replace(src,dst,**kw)
        if when=='after_replace' and str(src).startswith(phase+'_'):swap()
        return result
    def close(directory,error=None):
        result=real_close(directory,error)
        if (directory.path==case['ledger'].parent
                and (m.JOURNAL/(phase+'_confirmed.json')).exists() and not closed):
            closed.append(1)
            if when=='parent_close':swap()
        return result
    def guard(which,*args):
        result=real_guard(which,*args)
        if when=='final_output_guard' and which==phase and closed:swap()
        return result
    monkeypatch.setattr(m.os,'replace',replaced)
    monkeypatch.setattr(m.BoundDirectory,'close',close)
    monkeypatch.setattr(m,'transition_output_guard',guard)
    for name in ('write','mkdir','replace'):
        original=getattr(m.os,name)
        def tracked(*args,_name=name,_original=original,**kw):
            if fired:mutations.append(_name)
            return _original(*args,**kw)
        monkeypatch.setattr(m.os,name,tracked)
    case['volume'].commit=lambda:calls.append(1)
    def spawn(*args,**kw):raise primary
    with pytest.raises((ValueError,RuntimeError,OSError)) as caught:
        invoke(case,**({'popen':spawn} if phase=='failed_settlement' else {}))
    assert fired and caught.value.ledger_uncertain
    if phase=='failed_settlement':
        assert caught.value is primary and primary.__notes__
    assert len(calls)==((0 if phase=='reserve' else 3)+(when!='after_replace'))
    assert mutations==[] and case['ledger'].read_bytes()==foreign[0]
    assert case['state']['calls']==(1 if phase=='settlement' else 0)

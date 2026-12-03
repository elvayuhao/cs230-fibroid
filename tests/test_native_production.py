import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
import pytest
import torch
from campaigns.elva_20261127 import native_production_contract as c
from campaigns.elva_20261127 import native_production_worker as worker
from campaigns.elva_20261127 import native_resource_smoke as smoke
from test_native_pipeline import fixture


def review():
    files = {f: 'a'*64 for f in c.FILES}
    required = {f: 'b'*64 for f in c.REQUIRED}
    return {'status':'approved_native_detail_pilot','execution':c.NAME,'protocol':c.q.PROTOCOL,
        'arms':list(c.q.patches.ARMS),'training_source_sha256':c.q.TRAINING_SHA,'source_files':files,
        'timeout_seconds':c.TIMEOUT,'startup_seconds':c.STARTUP,'reservation_max_usd':c.RESERVE,
        'resources':{'gpu':'A10G','cpu_max':4,'ram_max_mib':16384,'retries':0},
        'user_authorized_continuation':True,'test_pixels_loaded':0,'include_source':False,
        'invocation':'spawn','wandb_access_required':'PRIVATE','smoke_weights_reused':False,
        'smoke_evidence_relative':'native_smoke_v3/results/SMOKE_COMPLETE.json',
        'smoke_evidence_sha256':'b'*64,'required_evidence':required,
        'tests_passed':500,'tests_failed':0,'tests_skipped':0,'test_report_sha256':'c'*64,
        'resource_review_sha256':'d'*64,'cache_manifest_sha256':'b'*64,'split_file_sha256':'b'*64}


def test_production_exact_identity_and_fixed_budget():
    r=review(); c.check_review(r,r['source_files'],tests=500,junit_sha='c'*64)
    assert c.RESERVE == pytest.approx(37.166666666666664)
    assert len(c.FILES)==len(set(c.FILES))==16
    assert c.TIMEOUT == 65700 and c.STARTUP == 300
    assert 'campaigns/elva_20261127/audit_native.py' in c.FILES


@pytest.mark.parametrize('key,value', [('execution','old'),('status','prepared'),('timeout_seconds',3600),
    ('reservation_max_usd',1),('include_source',True),('invocation','remote'),('smoke_weights_reused',True),
    ('user_authorized_continuation',False),('wandb_access_required','PUBLIC'),('tests_failed',1),
    ('tests_skipped',1),('tests_passed',0),('cache_manifest_sha256','c'*64),
    ('smoke_evidence_relative','other'),('test_pixels_loaded',1)])
def test_contract_rejects_changed_scope_or_authority(key,value):
    r=review();r[key]=value
    with pytest.raises(ValueError):c.check_review(r,r['source_files'])


def test_source_and_test_binding():
    r=review()
    with pytest.raises(ValueError):c.check_review(r,{},tests=500)
    with pytest.raises(ValueError):c.check_review(r,r['source_files'],tests=499)
    with pytest.raises(ValueError):c.check_review(r,r['source_files'],junit_sha='x'*64)
    r['source_files'][next(iter(r['source_files']))]='invalid'
    with pytest.raises(ValueError):c.check_review(r,r['source_files'])


@pytest.mark.parametrize('access',['PUBLIC',None,'OPEN'])
def test_no_mri_upload_to_nonprivate_project(access):
    api=types.SimpleNamespace(client=types.SimpleNamespace(execute=lambda _: {'project':{'name':'umd-fibroid','access':access}}))
    with pytest.raises(RuntimeError,match='Private'):c.private_wandb(api)


def test_private_project_read_only_check():
    api=types.SimpleNamespace(client=types.SimpleNamespace(execute=lambda _: {'project':{'name':'umd-fibroid','access':'PRIVATE'}}))
    assert c.private_wandb(api)['entity']=='elvayu-stanford-university'
    c.check_idle([{'state':'stopped','tasks':'0'}])
    with pytest.raises(RuntimeError):c.check_idle([{'state':'ephemeral (detached)','tasks':'1'}])


def test_real_optimizer_smoke_checkpoint_is_inspected_not_reused(tmp_path,monkeypatch):
    _,_,manifest,tr,va,meta,cutoff,initial,cfg=fixture(tmp_path)
    census=smoke.workload(manifest,size=16,stride=8)
    out=tmp_path/'profile';smoke.profile(tr,va,meta,cutoff,initial,census,out,device='cpu',protocol=cfg[0])
    monkeypatch.setattr(c.q,'PROTOCOL',{k:cfg[0][k] for k in c.q.PROTOCOL})
    split=manifest['split'];initial_before=c.q.parameter_digest(initial)
    for arm in c.q.patches.ARMS:
        path=out/(arm+'_smoke_last.pt');stream=c.q.read(out/(arm+'_streams.json'))
        result=worker.smoke_checkpoint_check(path,initial,stream,split,arm)
        assert result['optimizer_updates']==8 and result['used_to_initialize_production'] is False
        assert c.q.parameter_digest(initial)==initial_before
    original=torch.load(out/'native_detail_smoke_last.pt',weights_only=False)
    for fault in ('step','BN','stream','initial','config','nonfinite'):
        ck=copy.deepcopy(original)
        if fault=='step':next(iter(ck['optimizer']['state'].values()))['step']=torch.tensor(7.)
        if fault=='BN':ck['model'][next(iter(ck['frozen_bn']))]+=1
        if fault=='stream':ck['data_stream']['sha256']='f'*64
        if fault=='initial':ck['initialization_sha256']='f'*64
        if fault=='config':ck['config']['train_ids']=['TEST']
        if fault=='nonfinite':
            key=next(k for k,v in ck['model'].items() if v.is_floating_point());ck['model'][key].fill_(float('nan'))
        path=tmp_path/(fault+'.pt');torch.save(ck,path)
        with pytest.raises(ValueError):worker.smoke_checkpoint_check(path,initial,stream,split,'native_detail')


def test_real_staged_production_import_without_modal_runtime(tmp_path):
    repo=Path(c.__file__).resolve().parents[2];stage=tmp_path/'stage'
    for relative in c.FILES:
        dest=stage/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(repo/relative,dest)
    (stage/'fibroid').mkdir()
    for f in (repo/'fibroid').glob('*.py'):shutil.copyfile(f,stage/'fibroid'/f.name)
    program='''
import sys,importlib.abc,runpy
from pathlib import Path
class NoModal(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=="modal" or fullname.startswith("modal."):raise ModuleNotFoundError("No SDK in worker")
sys.meta_path.insert(0,NoModal())
import campaigns.elva_20261127.native_production_worker as worker
root=Path(sys.argv[1]).resolve()
for name,m in list(sys.modules.items()):
    if (name.startswith('campaigns.elva_20261127.') or name.startswith('fibroid')) and getattr(m,'__file__',None):
        assert Path(m.__file__).resolve().is_relative_to(root),(name,m.__file__)
assert 'modal' not in sys.modules
sys.argv=['native_production_worker','--help']
runpy.run_module('campaigns.elva_20261127.native_production_worker',run_name='__main__')
'''
    res=subprocess.run([sys.executable,'-c',program,str(stage)],cwd=tmp_path,
        env=dict(os.environ,PYTHONPATH=str(stage)),capture_output=True,text=True,timeout=30)
    assert res.returncode==0,res.stdout+res.stderr
    assert '--review' in res.stdout


def test_paid_wrapper_is_scoped_and_requires_full_audit():
    root=Path(c.__file__).parent
    text=(root/'modal_native_detail.py').read_text()
    assert 'include_source=False' in text and 'retries=0' in text
    assert 'read_only=True' in text and 'NATIVE_AUDIT.json' in text
    assert 'native_production_worker' in text
    launch=(root/'launch_native_detail.py').read_text()
    assert "if record.exists(): raise" in launch and "'--detach'" in launch
    assert 'settlement_review' in launch and 'budget.preflight' in launch
    assert '.push(' not in launch

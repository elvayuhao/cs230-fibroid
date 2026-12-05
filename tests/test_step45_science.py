"""Synthetic-only scientific loop tests. No live SDK, MRI or old checkpoints."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import step45_science as m


@pytest.fixture(autouse=True)
def threads():
    before=torch.get_num_threads();torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def fixture():
    settings=m.Settings(True)
    split=dict(train=[f"train{i}" for i in range(4)],validation=["val0","val1"],test_not_loaded=["test0"])
    rng=np.random.default_rng(15); cases={}
    for group in ("train","validation"):
        cases[group]=[]
        for pid in split[group]:
            x=torch.from_numpy(rng.normal(size=(2,16,16)).astype(np.float32))
            labels=(x>.5).to(torch.uint8)*3
            cases[group].append(dict(id=pid,image=x,labels=labels,myoma=labels==3,voxel_ml=.01))
    records={}
    for i,pid in enumerate(settings.cohort):
        for j,method in enumerate(m.METHODS):
            doses={}
            for dose in m.DOSES:
                raw=rng.uniform(.1,2,(4,16));norm=raw/2
                doses[dose]=dict(measured_rms={k:.1 for k in ("lesion","sham0","sham1","sham2")},
                    sensitivity=dict(roles={k:dict(raw_abs_diff=raw[n].tolist(),normalized=norm[n].tolist(),denom=[2.]*16)
                        for n,k in enumerate(("lesion","sham0","sham1","sham2"))},
                        contrast_raw=(raw[0]-np.median(raw[1:],axis=0)).tolist(),
                        contrast_normalized=(norm[0]-np.median(norm[1:],axis=0)).tolist()))
            records[pid,method]=dict(id=pid,method=method,status="complete",dose_results=doses)
    torch.manual_seed(9);model=m.UNet(1,channels=settings.widths)
    initial=copy.deepcopy(model.state_dict())
    return settings,split,cases,records,initial


def sealed(settings,split,records):
    raw=m.json_bytes(m.build_ranking(records,split,settings)); return raw,m.sha(raw)


@pytest.mark.parametrize("arm",m.ARMS)
def test_fixed_exact_12_epoch_schedule(arm):
    expected=([False]*12 if arm=="clean" else [True]*12 if arm.endswith("continuous") else [False]*3+[True]*6+[False]*3)
    assert [m.active(arm,e) for e in range(1,13)]==expected


@pytest.mark.parametrize("arm,epoch",[("fake",4),("clean",0),("cf_schedule",13),("clean",True),("rsc_schedule",4.0)])
def test_bad_schedule_refused(arm,epoch):
    with pytest.raises(ValueError):m.active(arm,epoch)


def test_settings_no_budget_or_epoch_override():
    s=m.Settings();assert (s.steps,s.batch,s.widths,s.count,s.size)==(291,16,(32,64,128,256),13,256)
    with pytest.raises(TypeError):m.Settings(epochs=2)
    with pytest.raises(ValueError):m.Settings(1)


@pytest.mark.parametrize("key",list(m.FLAGS)+["synthetic_only"])
def test_claim_overrides_rejected(key,tmp_path):
    flags={**m.FLAGS,"synthetic_only":True}
    with pytest.raises(ValueError):m.write_json(tmp_path/'bad.json',{key:not flags[key]},m.Settings(True))
    assert not (tmp_path/'bad.json').exists()


def test_loo_and_pooled_ranking_no_global_rng_or_outcome_dependence():
    s,split,cases,records,w0=fixture(); before=np.random.get_state()
    a=m.build_ranking(records,split,s)
    changed=copy.deepcopy(records)
    for method in m.METHODS:
        for d in changed[s.cohort[0],method]["dose_results"].values():
            x=np.array(d['sensitivity']['roles']['lesion']['raw_abs_diff'])
            x+=np.arange(16)*10;d['sensitivity']['roles']['lesion']['raw_abs_diff']=x.tolist()
            d['sensitivity']['roles']['lesion']['normalized']=(x/2).tolist()
            roles=d['sensitivity']['roles'];v=np.array([roles[k]['raw_abs_diff'] for k in ('lesion','sham0','sham1','sham2')])
            d['sensitivity']['contrast_raw']=(v[0]-np.median(v[1:],axis=0)).tolist()
            d['sensitivity']['contrast_normalized']=((v[0]-np.median(v[1:],axis=0))/2).tolist()
    b=m.build_ranking(changed,split,s)
    assert a['plans']['train0']==b['plans']['train0']
    assert a['signs']['train3']['ranking_patients']==list(s.cohort)
    assert a['plans']['train3']['random']==a['plans']['train0']['random']
    assert np.array_equal(before[1],np.random.get_state()[1])


@pytest.mark.parametrize("problem",['missing_editor','extra_patient','missing_dose','wrong_id','nonfinite','energy','normalization','leakage'])
def test_rankings_reject_bad_records(problem):
    s,split,cases,records,w0=fixture(); key=(s.cohort[0],m.METHODS[0]);d=records[key]
    if problem=='missing_editor':records.pop(key)
    if problem=='extra_patient':records['extra',m.METHODS[0]]=d
    if problem=='missing_dose':d['dose_results'].pop('0.5')
    if problem=='wrong_id':d['id']='val0'
    if problem=='nonfinite':d['dose_results']['0.25']['sensitivity']['roles']['lesion']['normalized'][0]=float('nan')
    if problem=='energy':d['dose_results']['0.25']['measured_rms']['sham0']=99
    if problem=='normalization':d['dose_results']['0.25']['sensitivity']['roles']['lesion']['normalized'][0]+=1
    if problem=='leakage':split['train'][0],split['validation'][0]=split['validation'][0],split['train'][0]
    with pytest.raises(ValueError):m.build_ranking(records,split,s)


@pytest.mark.parametrize("problem",['byte','missing_flag','duplicate_channel','outside_channel','kind','loo','synthetic'])
def test_seal_and_schema_failures(problem):
    s,split,cases,records,w0=fixture();raw,h=sealed(s,split,records);d=json.loads(raw)
    if problem=='byte':raw+=b' '
    else:
        if problem=='missing_flag':d.pop('healthy_tissue_verified')
        if problem=='duplicate_channel':d['plans']['train0']['cf']=[1,1]
        if problem=='outside_channel':d['plans']['train0']['cf']=[16]
        if problem=='kind':d['plans']['train0'].pop('random')
        if problem=='loo':d['signs']['train0']['ranking_patients'].append('train0')
        if problem=='synthetic':d['synthetic_only']=False
        raw=m.json_bytes(d);h=m.sha(raw)
    with pytest.raises(ValueError):m.decode_ranking(raw,h,split,s)


@pytest.mark.parametrize("problem",['ids','duplicate','geometry','nan','label','truth','voxel','production'])
def test_case_membership_and_full_study_sizes(problem):
    s,split,cases,records,w0=fixture(); c=cases['train'][0]
    if problem=='ids':c['id']='test0'
    if problem=='duplicate':split['test_not_loaded']=['train0']
    if problem=='geometry':c['image']=c['image'][:,:,:8]
    if problem=='nan':c['image'][0,0,0]=float('nan')
    if problem=='label':c['labels'][0,0,0]=5
    if problem=='truth':c['myoma']=~c['myoma']
    if problem=='voxel':c['voxel_ml']=0
    if problem=='production':s=m.Settings(False)
    with pytest.raises(ValueError):m.validate_cases(cases['train'],cases['validation'],split,s)


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    old=torch.get_num_threads();torch.set_num_threads(2)
    s,split,cases,records,w0=fixture();raw,h=sealed(s,split,records)
    dest=tmp_path_factory.mktemp('step45')/'study'; ih=m.state_hash(w0)
    results=m.run_study(cases['train'],cases['validation'],split,w0,raw,h,dest,settings=s,deadline=time.monotonic()+180)
    torch.set_num_threads(old)
    return s,split,cases,w0,raw,h,dest,results,ih


def test_actual_nine_arm_12_epoch_loop_and_saved_checkpoints(trained):
    s,split,cases,w0,raw,h,dest,results,ih=trained
    assert set(results)==set(m.ARMS) and sum(r['updates'] for r in results.values())==216
    assert m.state_hash(w0)==ih
    for arm,r in results.items():
        assert len(r['history'])==13 and [row['epoch'] for row in r['history']]==list(range(13))
        assert r['initial_state_sha256']==ih and r['history'][-1]['state_sha256']!=ih
        assert r['best_epoch']==int(np.argmax([row['patient_mean_dice'] for row in r['history']]))
        assert r['final_epoch']==12 and r['bn_buffers_unchanged'] and r['optimizer_initially_empty']
        for selection,epoch in [('best',r['best_epoch']),('final',12)]:
            ck=torch.load(dest/arm/f'{selection}.pt',map_location='cpu',weights_only=False)
            assert ck['synthetic_only'] and ck['epoch']==epoch and ck['ranking_sha256']==h
            assert m.state_hash(ck['model'])==r['history'][epoch]['state_sha256']
            assert all(v['step'].item()==epoch*s.steps for v in ck['optimizer']['state'].values())
            assert not ck['scientific_gate_cleared']
            assert len(list((dest/arm/'qualitative'/selection).glob('*.jpg')))==4
            assert len(list((dest/arm/'qualitative'/selection).glob('*.npz')))==2
    complete=json.loads((dest/'TRAINING_COMPLETE_PENDING_AUDIT.json').read_bytes())
    assert not complete['full_study_accepted'] and complete['synthetic_only']


def test_all_scheduled_states_and_outputs_identical_to_clean_epoch0_to3(trained):
    *_,dest,results,ih=trained
    for arm in m.ARMS:
        if not arm.endswith('_schedule'):continue
        for epoch in range(4):
            a=json.loads((dest/arm/'epochs'/f'epoch_{epoch:02d}.json').read_bytes())
            b=json.loads((dest/'clean'/'epochs'/f'epoch_{epoch:02d}.json').read_bytes())
            assert a['report']==b['report'] and a['history']['state_sha256']==b['history']['state_sha256']


def test_all_actual_streams_equal_and_mask_counts_protection_exclusion(trained):
    s,split,cases,w0,raw,h,dest,results,ih=trained;ranking=json.loads(raw)
    for epoch in range(1,13):
        reference=json.loads((dest/'clean'/'streams'/f'epoch_{epoch:02d}.json').read_bytes())['rows']
        for arm in m.ARMS:
            rows=json.loads((dest/arm/'streams'/f'epoch_{epoch:02d}.json').read_bytes())['rows'];assert len(rows)==s.steps
            for a,b in zip(rows,reference):
                m.assert_batch_match(a,b)
                assert a['active']==m.active(arm,epoch)
                for i,(pid,z) in enumerate(a['identities']):
                    assert a['protected'][i]==ranking['plans'][pid][m._kind(arm)]
                    assert len(a['drops'][i])==(s.count if a['active'] and i in a['gate'] else 0)
                    assert not set(a['drops'][i])&set(a['protected'][i])


def test_eval_matches_unmasked_independent_forward_and_all_labels(trained):
    s,split,cases,w0,raw,h,dest,results,ih=trained
    model=m.UNet(1,channels=s.widths)
    ck=torch.load(dest/'cf_schedule/final.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    with torch.no_grad():
        for c in cases['validation']:
            expected=model(c['image'][:,None]).sigmoid()[:,0].numpy()
            with np.load(dest/'cf_schedule/qualitative/final'/f"{c['id']}.npz",allow_pickle=False) as z:
                np.testing.assert_array_equal(expected,z['probability'])
    for path in dest.rglob('*.json'):
        d=json.loads(path.read_bytes())
        assert all(d[k] is v for k,v in m.FLAGS.items()) and d['synthetic_only'] is True


def test_best_includes_epoch_zero_ties(tmp_path):
    s,split,cases,records,w0=fixture();w0['head.bias'].fill_(10)
    for c in cases['validation']:
        c['labels'].fill_(3);c['myoma'].fill_(True)
    raw,h=sealed(s,split,records)
    r=m.run_study(cases['train'],cases['validation'],split,w0,raw,h,tmp_path/'zero',settings=s,deadline=time.monotonic()+180)
    assert all(x['best_epoch']==0 and x['best_dice']==1 for x in r.values())


def test_duplicate_and_expired_deadline_no_training(tmp_path):
    s,split,cases,records,w0=fixture();raw,h=sealed(s,split,records);dest=tmp_path/'exists';dest.mkdir()
    with pytest.raises(FileExistsError):m.run_study(cases['train'],cases['validation'],split,w0,raw,h,dest,settings=s,deadline=time.monotonic()+100)
    assert not list(dest.iterdir())
    with pytest.raises(TimeoutError):m.run_study(cases['train'],cases['validation'],split,w0,raw,h,tmp_path/'never',settings=s,deadline=0)
    assert not (tmp_path/'never').exists()


def test_protected_ordinary_rsc_parity_gradient_flags():
    torch.manual_seed(7);model=m.UNet(1,channels=(2,4,8,16));model.train();m.FrozenBNRunningStats(model)
    x=torch.randn(2,1,16,16);y=(x>0).float()
    from fibroid.rsc_suppress import ChannelRSCSuppressor
    old=ChannelRSCSuppressor('rsc5',mask_seed=0);new=m.ProtectedRSC([[],[]],mask_seed=0,count=1)
    old.set_target(y);new.set_target(y)
    flags=[v.training for v in model.modules()]
    for p in model.parameters():p.grad=torch.ones_like(p)
    grads=[p.grad.clone() for p in model.parameters()]
    torch.testing.assert_close(model(x,suppress_fn=old),model(x,suppress_fn=new),rtol=0,atol=0)
    assert flags==[v.training for v in model.modules()] and all(torch.equal(a,p.grad) for a,p in zip(grads,model.parameters()))


def test_fresh_import_refuses_every_modal_import():
    root=Path(__file__).resolve().parents[1]
    code="""import builtins
old=builtins.__import__
def blocked(name,*args,**kwargs):
 if name=='modal' or name.startswith('modal.'):raise AssertionError('Forbidden Modal import')
 return old(name,*args,**kwargs)
builtins.__import__=blocked
from campaigns.elva_20261127 import step45_science
assert len(step45_science.ARMS)==9
"""
    p=subprocess.run([sys.executable,'-B','-c',code],cwd=root,text=True,capture_output=True,timeout=30)
    assert p.returncode==0,p.stderr


def test_stdout_records_carry_required_labels(tmp_path,monkeypatch,capsys):
    s,split,cases,records,w0=fixture();raw,h=sealed(s,split,records)
    original=m._checkpoint
    def checkpoint(*args,**kwargs):
        if args[3]==1:raise RuntimeError('synthetic stop after epoch0 stdout')
        return original(*args,**kwargs)
    monkeypatch.setattr(m,'_checkpoint',checkpoint)
    with pytest.raises(RuntimeError,match='synthetic stop'):
        m.run_study(cases['train'],cases['validation'],split,w0,raw,h,tmp_path/'stdout',settings=s,deadline=time.monotonic()+60)
    rows=[json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert rows and all(all(r.get(k) is v for k,v in m.FLAGS.items()) and r.get('synthetic_only') is True for r in rows)


def test_mps_checkpoint_records_device_rng(tmp_path,monkeypatch):
    from types import SimpleNamespace
    s,split,cases,records,w0=fixture();model=m.UNet(1,channels=s.widths)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    monkeypatch.setattr(model,'parameters',lambda:iter([SimpleNamespace(device=torch.device('mps'))]))
    state=torch.tensor([7,8,9],dtype=torch.uint8)
    monkeypatch.setattr(torch.mps,'get_rng_state',lambda:state.clone())
    m._checkpoint(tmp_path/'mps.pt',model,optimizer,0,'clean','a'*64,s,0)
    saved=torch.load(tmp_path/'mps.pt',map_location='cpu',weights_only=False)
    assert torch.equal(saved['rng']['mps'],state)


@pytest.mark.parametrize('primary',[KeyboardInterrupt,SystemExit])
def test_baseexception_and_failure_record_error_both_preserved(tmp_path,monkeypatch,primary):
    s,split,cases,records,w0=fixture();raw,h=sealed(s,split,records)
    monkeypatch.setattr(m,'_measure',lambda *a:(_ for _ in ()).throw(primary('primary interruption')))
    original=m.write_json
    def fail_record(path,*a):
        if path.name=='FAILED.json':raise OSError('secondary record error')
        return original(path,*a)
    monkeypatch.setattr(m,'write_json',fail_record)
    with pytest.raises(BaseExceptionGroup) as caught:
        m.run_study(cases['train'],cases['validation'],split,w0,raw,h,tmp_path/'fail',settings=s,deadline=time.monotonic()+60)
    assert [type(e) for e in caught.value.exceptions]==[primary,OSError]

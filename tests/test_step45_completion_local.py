"""Inert review gates and actual small APFS clone/science/audit integration."""
import copy
import io
import inspect
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest
import torch

from campaigns.elva_20261127 import step45_completion_local as m
from campaigns.elva_20261127 import step45_completion as c, step45_science as s, audit_step45 as audit
from tests.test_step45_completion import uninterrupted, tree_copy
from tests.test_step45_local import evidence_fixture


def inventory_for(root):
    files={}
    for p in root.rglob('*'):
        if p.is_file():
            st=p.stat();files[str(p.relative_to(root))]=dict(sha256=s.sha(p.read_bytes()),
                bytes=st.st_size,device=st.st_dev,inode=st.st_ino,mtime_ns=st.st_mtime_ns)
    return dict(files=files)


def donor_fixture(source,root,cases,settings):
    root.mkdir()
    tree_copy(source,root/'study',cases)
    for n in ('ATTEMPT.json','FAILED.json','INPUTS_READY.json','RANKING_SEALED.json','ranking.json'):
        (root/n).write_bytes(b'{}\n')
    s.write_json(root/'study/FAILED.json',dict(error='SYNTHETIC_DISK_STOP_FIXTURE'),settings)
    return inventory_for(root)


def test_actual_apfs_clone_independent_inode_and_exact_bytes(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'original owned bytes')
    dest=tmp_path/'destination';token=m.clone_one(source,dest)
    assert source.stat().st_ino!=dest.stat().st_ino
    assert source.read_bytes()==dest.read_bytes() and token['sha256']==s.sha(source.read_bytes())
    dest.write_bytes(b'new owned bytes')
    assert source.read_bytes()==b'original owned bytes'


@pytest.mark.parametrize('problem',['existing','source_alias','dest_alias','parent_alias','unsupported'])
def test_clone_refuses_unsafe_paths_or_fallback(tmp_path,monkeypatch,problem):
    source=tmp_path/'source';source.write_bytes(b'x');dest=tmp_path/'dest'
    if problem=='existing':dest.write_bytes(b'foreign')
    if problem=='source_alias':
        alias=tmp_path/'alias';alias.symlink_to(source);source=alias
    if problem=='dest_alias':dest.symlink_to(tmp_path/'missing')
    if problem=='parent_alias':
        parent=tmp_path/'alias';parent.symlink_to(tmp_path,target_is_directory=True);dest=parent/'dest'
    if problem=='unsupported':monkeypatch.setattr(m.sys,'platform','linux')
    with pytest.raises((ValueError,FileExistsError,RuntimeError,BaseExceptionGroup)):
        m.clone_one(source,dest)
    if problem=='existing':assert dest.read_bytes()==b'foreign'
    if problem=='dest_alias':assert dest.is_symlink()


def test_clone_late_replacement_retained_and_rejected(tmp_path,monkeypatch):
    source=tmp_path/'source';source.write_bytes(b'original');dest=tmp_path/'dest'
    real=m.os.close;triggered=[]
    def close(fd):
        st=os.fstat(fd)
        if dest.exists() and st.st_ino==dest.stat().st_ino and not triggered:
            triggered.append(True);dest.rename(tmp_path/'retained_clone');dest.write_bytes(b'foreign')
        return real(fd)
    monkeypatch.setattr(m.os,'close',close)
    with pytest.raises((RuntimeError,ValueError,BaseExceptionGroup)):
        m.clone_one(source,dest)
    assert triggered and dest.read_bytes()==b'foreign' and source.read_bytes()==b'original'


def test_clone_primary_and_secondary_cleanup_errors_preserved(tmp_path,monkeypatch):
    source=tmp_path/'source';source.write_bytes(b'x');armed=[];real=m.os.close
    def lib(*args,**kwargs):armed.append(True);raise RuntimeError('primary clone unavailable')
    def close(fd):
        real(fd)
        if armed:raise OSError('secondary close')
    monkeypatch.setattr(m.ctypes,'CDLL',lib);monkeypatch.setattr(m.os,'close',close)
    with pytest.raises(BaseExceptionGroup) as caught:m.clone_one(source,tmp_path/'dest')
    assert 'primary clone unavailable' in str(caught.value.exceptions[0])
    assert any(isinstance(e,OSError) for e in caught.value.exceptions[1:])


@pytest.mark.parametrize('problem',['missing','extra','partial11','alias','samebytes_replace','changed'])
def test_donor_refuses_drift_and_wrong_boundary(uninterrupted,tmp_path,problem):
    settings,split,cases,w0,raw,h,source=uninterrupted
    root=tmp_path/'donor';inventory=donor_fixture(source,root,cases['validation'],settings)
    p=root/'study/cf_schedule/epochs/epoch_10.json'
    if problem=='missing':p.unlink()
    if problem=='extra':(root/'extra').write_text('bad')
    if problem=='partial11':(p.parent/'epoch_11.json').write_text('partial')
    if problem=='alias':(root/'dangling').symlink_to(root/'absent')
    if problem=='samebytes_replace':
        data=p.read_bytes();p.rename(tmp_path/'old');p.write_bytes(data)
    if problem=='changed':p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises((ValueError,RuntimeError)):
        m.Donor(root,inventory,cases['validation'])


def test_actual_clone_completion_and_unchanged_full_auditor_bridge(uninterrupted,tmp_path):
    settings,split,cases,w0,raw,h,source=uninterrupted
    donor_root=tmp_path/'failed';inventory=donor_fixture(source,donor_root,cases['validation'],settings)
    donor=m.Donor(donor_root,inventory,cases['validation'])
    owner=m.old.OwnedDirectory(tmp_path/'new_attempt')
    old_threads=torch.get_num_threads();torch.set_num_threads(2)
    try:
        clones=m.materialize(donor,owner.path/'study',cases['validation'])
        owner.json('DONOR_PROVENANCE.json',dict(synthetic_donor=True,donor_remains_failed=True),settings)
        assert not (owner.path/'study/FAILED.json').exists()
        assert (donor_root/'study/FAILED.json').exists()
        for n in clones:assert (owner.path/'study'/n).stat().st_ino!=(donor_root/'study'/n).stat().st_ino
        c.run_completion(cases['train'],cases['validation'],split,w0,raw,h,owner.path/'study',
            settings=settings,device='cpu',deadline=time.monotonic()+180)
        result=audit.audit(owner.path/'study',cases['train'],cases['validation'],split,w0,raw,h,
            settings=settings,device='cpu',deadline=time.monotonic()+180)
        donor.finish()
        for token in clones.values():m.old.rebind(token)
        assert result['probability_max_abs_error']==0 and result['checkpoints_decoded']==135
    finally:torch.set_num_threads(old_threads);owner.close()


def review_fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    campaign=tmp_path/'campaigns/elva_20261127';monkeypatch.setattr(m,'CAMPAIGN',campaign)
    base=campaign/'run_outputs';base.mkdir(parents=True)
    def put(name,raw):
        p=base/name;p.write_bytes(raw);return dict(path=str(p.relative_to(tmp_path)),sha256=s.sha(raw))
    meta,nodes,xml,current=evidence_fixture();nr=s.json_bytes(nodes);xr=ET.tostring(xml)
    meta['nodes']=put('nodes.json',nr);meta['junit']=put('tests.xml',xr)
    sources={f'campaigns/elva_20261127/{name}':s.sha(name.encode()) for name in ('step45_completion.py','step45_science.py','audit_step45.py')}
    archive=io.BytesIO()
    with tarfile.open(fileobj=archive,mode='w:gz') as tar:
        for path,h in sources.items():
            data=Path(path).name.encode();item=tarfile.TarInfo(path);item.size=len(data);tar.addfile(item,io.BytesIO(data))
    parity=dict(status='CPU_MPS_COMPLETION_PARITY_AND_AUDIT_PASSED',synthetic_only=True,
        new_updates_per_device=52,uninterrupted_updates_per_device=216,devices=['cpu','mps'],
        all_state_optimizer_rng_streams_equal=True,probability_max_abs_error=0,sources=sources)
    d=dict(identity=m.IDENTITY,status='ACCEPT_LOCAL_COMPLETION_EXECUTION',sources=sources,resource=copy.deepcopy(m.RESOURCE),donor_inventory_sha256=m.INVENTORY_SHA,
        full_repository_evidence=put('evidence.json',s.json_bytes(meta)),cpu_mps_parity=put('parity.json',s.json_bytes(parity)),source_archive=put('sources.tar.gz',archive.getvalue()))
    independent=dict(status='ACCEPT_LOCAL_COMPLETION_SOURCE_RESOURCE_EVIDENCE',reviewer='Authorized Cursor Independent review of launch',identity=m.IDENTITY,
        sources=sources,resource=copy.deepcopy(m.RESOURCE),evidence_sha256={k:d[k]['sha256'] for k in ('full_repository_evidence','cpu_mps_parity','source_archive')})
    d['independent_review_receipt']=put('independent.json',s.json_bytes(independent))
    monkeypatch.setattr(m.old,'repository_inventory',lambda:current)
    return d,sources,base,parity,independent


def test_actual_bound_review_verifiers_with_explicit_inert_evidence(tmp_path,monkeypatch):
    d,sources,base,parity,independent=review_fixture(tmp_path,monkeypatch)
    found,tokens=m.require_review(s.json_bytes(d),sources)
    assert found==d and len(tokens)==6
    # This four-node mocked-current fixture is NOT real full-repository evidence.


@pytest.mark.parametrize('problem',['plan','identity','sources','resource','donor','path','hash','parity','parity_source','reviewer','independent_source','independent_hash','independent_resource','fullrepo'])
def test_review_binds_actual_closed_evidence(tmp_path,monkeypatch,problem):
    d,sources,base,parity,independent=review_fixture(tmp_path,monkeypatch)
    if problem=='plan':d['status']='ACCEPT_PLAN'
    if problem=='identity':d['identity']='step45_full_local_v1'
    if problem=='sources':d['sources']={}
    if problem=='resource':d['resource']['paid_usd']=1
    if problem=='donor':d['donor_inventory_sha256']='0'*64
    if problem=='path':d['cpu_mps_parity']['path']='../elsewhere'
    if problem=='hash':d['source_archive']['sha256']='0'*64
    if problem in ('parity','parity_source'):
        if problem=='parity':parity['all_state_optimizer_rng_streams_equal']=False
        else:parity['sources']={}
        raw=s.json_bytes(parity);(base/'parity.json').write_bytes(raw);d['cpu_mps_parity']['sha256']=s.sha(raw)
    if problem in ('reviewer','independent_source','independent_hash','independent_resource'):
        if problem=='reviewer':independent['reviewer']='Main self-review'
        if problem=='independent_source':independent['sources']={}
        if problem=='independent_hash':independent['evidence_sha256']={}
        if problem=='independent_resource':independent['resource']['initial_free_gib']=1
        raw=s.json_bytes(independent);(base/'independent.json').write_bytes(raw);d['independent_review_receipt']['sha256']=s.sha(raw)
    if problem=='fullrepo':
        p=base/'evidence.json';v=json.loads(p.read_bytes());v['args'][0]='tests/test_one.py';raw=s.json_bytes(v);p.write_bytes(raw);d['full_repository_evidence']['sha256']=s.sha(raw)
    with pytest.raises((ValueError,RuntimeError)):
        m.require_review(s.json_bytes(d),sources)


@pytest.mark.parametrize('problem',['branch','battery','other_process'])
def test_actual_preflight_boundaries_inert_only(monkeypatch,problem):
    def run(cmd,**kw):
        if cmd[0]=='git':return SimpleNamespace(stdout='wrong' if problem=='branch' else 'elva/cs230-uterine-fibroid')
        if cmd[0]=='pmset':return SimpleNamespace(stdout="Now drawing from 'Battery Power'" if problem=='battery' else "Now drawing from 'AC Power'")
        return SimpleNamespace(stdout='999999 python -m campaigns.elva_20261127.step45_local' if problem=='other_process' else '')
    monkeypatch.setattr(m.subprocess,'run',run)
    with pytest.raises(RuntimeError):m.ensure_idle_power()


def test_fixed_entry_refuses_plan_before_donor_or_binary_io(monkeypatch):
    monkeypatch.setattr(m,'ensure_idle_power',lambda:'AC')
    monkeypatch.setattr(m.old,'free_bytes',lambda:30*2**30)
    monkeypatch.setattr(m.torch.backends.mps,'is_available',lambda:True)
    monkeypatch.setattr(m,'verify_frozen',lambda:{})
    monkeypatch.setattr(m,'source_inventory',lambda:{})
    calls=[]
    def read(path,*args,**kwargs):calls.append(path);return b'{"status":"ACCEPT_PLAN"}',{}
    monkeypatch.setattr(m.old,'read_bound',read)
    with pytest.raises(ValueError,match='independently accepted'):m.run_local()
    assert calls==[m.REVIEW]
    assert not inspect.signature(m.run_local).parameters


def test_fixed_resource_and_remaining_work():
    assert m.RESOURCE['new_optimizer_updates']==26*291
    assert m.RESOURCE['inherited_optimizer_updates']+m.RESOURCE['new_optimizer_updates']==31428
    assert m.RESOURCE['stop_free_gib']==5.5 and m.RESOURCE['retain_free_gib']==5
    assert m.RESOURCE['paid_usd']==0 and m.IDENTITY!='step45_full_local_v1'


def test_new_worker_import_never_imports_modal():
    code="""import builtins
real=builtins.__import__
def reject(name,*a,**k):
 if name=='modal' or name.startswith('modal.'):raise AssertionError('Modal import')
 return real(name,*a,**k)
builtins.__import__=reject
import campaigns.elva_20261127.step45_completion_local
"""
    subprocess.run([sys.executable,'-B','-c',code],check=True,timeout=30)

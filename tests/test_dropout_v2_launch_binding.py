"""Adversarial offline preparation binding and fresh inert staged imports."""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_launch_dropout_v2 import inputs, prepared, REPO, supplied
from campaigns.elva_20261127 import launch_dropout_v2 as m


SCIENTIFIC = r'''
import sys,pathlib,importlib,importlib.abc
stage=pathlib.Path(sys.argv[1]);repo=pathlib.Path(sys.argv[2])
sys.path=[str(stage)]+[x for x in sys.path if x and pathlib.Path(x).resolve()!=repo]
class NoModal(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name=='modal' or name.startswith('modal.'):raise ImportError('EVERY_MODAL_IMPORT_BLOCKED')
sys.meta_path.insert(0,NoModal())
for name in ['modal','modal.volume']:
 try:importlib.import_module(name)
 except ImportError as exc:assert str(exc)=='EVERY_MODAL_IMPORT_BLOCKED'
 else:raise AssertionError('blocker failed')
for name in ['launch_dropout_v2','dropout_production_worker_v2','dropout_pipeline_v2','audit_dropout_v2','audit_pilot']:
 importlib.import_module('campaigns.elva_20261127.'+name)
for name,mod in list(sys.modules.items()):
 assert name!='modal' and not name.startswith('modal.')
 if name in ('campaigns','fibroid') or name.startswith(('campaigns.','fibroid.')):
  paths=([pathlib.Path(mod.__file__)] if getattr(mod,'__file__',None) else [])+list(map(pathlib.Path,getattr(mod,'__path__',[])))
  assert paths and all(p.is_relative_to(stage) for p in paths),(name,paths)
print('SCIENTIFIC_NO_MODAL_ACTUAL_STAGE_OK')
'''

INERT = r'''
import sys,pathlib,types,importlib,hashlib
stage=pathlib.Path(sys.argv[1]);repo=pathlib.Path(sys.argv[2]);added=[];declarations={};packages=[];volumes=[];options=[];apps=[];secrets=[]
sys.path=[str(stage)]+[x for x in sys.path if x and pathlib.Path(x).resolve()!=repo]
class Image:
 @classmethod
 def debian_slim(cls,**kw):assert kw=={'python_version':'3.11'};return cls()
 def pip_install(self,*a):packages.extend(a);return self
 def env(self,values):assert values['PYTHONDONTWRITEBYTECODE']=='1';return self
 def add_local_file(self,src,dst):
  src=pathlib.Path(src);assert src.is_file() and src.is_relative_to(stage),src
  added.append((src,dst));return self
class App:
 def __init__(self,name,**kw):apps.append((name,kw))
 def function(self,**kw):
  def dec(fn):declarations[fn.__name__]=kw;return fn
  return dec
class Volume:
 @classmethod
 def from_name(cls,name):volumes.append(name);return cls()
 def with_mount_options(self,**kw):options.append(kw);return self
class Secret:
 @classmethod
 def from_name(cls,name):secrets.append(name);return cls()
sdk=types.ModuleType('modal');sdk.is_local=lambda:True
sdk.App=App;sdk.Image=Image;sdk.Volume=Volume;sdk.Secret=Secret
sys.modules['modal']=sdk
w=importlib.import_module('campaigns.elva_20261127.modal_dropout_v2')
assert w.REPO==stage
assert apps==[('umd-fibroid-elva-ordinary-dropout-v2',{'include_source':False})]
assert volumes==['umd-fibroid','umd-fibroid-elva-runs'] and options==[{'read_only':True}] and secrets==['wandb']
assert set(packages)=={'torch==2.5.1','numpy==2.1.3','scipy==1.14.1','wandb==0.19.8','tqdm==4.67.1','pillow==11.0.0'}
d=declarations['experiment']
assert d['gpu']=='A10G' and d['cpu']==(4,4) and d['memory']==(16384,16384)
assert d['timeout']==79740 and d['startup_timeout']==300 and d['retries']==0 and d['max_containers']==1
assert d['include_source'] is False and set(d['volumes'])=={'/data','/runs'}
assert {p.relative_to(stage).as_posix() for p,_ in added if p.suffix=='.py' and p.relative_to(stage).parts[0]=='campaigns'}==set(w.pkg.packaging_candidate_rels())
metadata={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p,_ in added if p.suffix=='.json'}
assert metadata=={name:digest for name,(_,digest) in w.EVIDENCE.items()}
for name,mod in list(sys.modules.items()):
 if name.startswith(('campaigns.elva_20261127.','fibroid.')):assert pathlib.Path(mod.__file__).is_relative_to(stage),(name,mod.__file__)
assert not hasattr(w,'launch') and not hasattr(w,'main')
print('ACTUAL_LOCAL_INERT_STAGE_DECLARATION_ONLY')
'''


def child(script,stage,tmp_path):
    return subprocess.run([sys.executable,'-B','-c',script,str(stage),str(REPO)],cwd=tmp_path,
        env={**os.environ,'PYTHONPATH':str(stage),'PYTHONDONTWRITEBYTECODE':'1'},
        capture_output=True,text=True,timeout=60)


def test_fresh_scientific_stage_rejects_every_modal_import(prepared,tmp_path):
    result=child(SCIENTIFIC,prepared['stage'],tmp_path)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'SCIENTIFIC_NO_MODAL_ACTUAL_STAGE_OK' in result.stdout


def test_actual_local_inert_wrapper_uses_all_five_raw_metadata(prepared,tmp_path):
    result=child(INERT,prepared['stage'],tmp_path)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'ACTUAL_LOCAL_INERT_STAGE_DECLARATION_ONLY' in result.stdout


@pytest.mark.parametrize('name',['budget_v4.py','audit_pilot.py','dropout_runtime_gate_v2.py','launch_dropout_v2.py'])
def test_explicit_missing_actual_dependency_fails(prepared,tmp_path,name):
    (Path(prepared['stage'])/'campaigns/elva_20261127'/name).unlink()
    result=child(INERT,prepared['stage'],tmp_path)
    assert result.returncode!=0 and name.removesuffix('.py') in result.stdout+result.stderr


@pytest.mark.parametrize('name',list(m.EVIDENCE_SHA))
def test_explicit_missing_actual_local_evidence_fails(prepared,tmp_path,name):
    (Path(prepared['stage'])/m.LOCAL_EVIDENCE_REL/name).unlink()
    result=child(INERT,prepared['stage'],tmp_path)
    assert result.returncode!=0 and name in result.stdout+result.stderr


@pytest.mark.parametrize('fault',['partial_write','fsync','readback','close'])
def test_actual_exclusive_io_failures_preserve_files(tmp_path,monkeypatch,fault):
    owner=m.OwnedTree(tmp_path);real={n:getattr(m.os,n) for n in ['open','write','fsync','read','close']};fds=set();fired=[]
    def opened(name,*a,**kw):
        fd=real['open'](name,*a,**kw)
        if str(name)=='evidence':fds.add(fd)
        return fd
    def write(fd,raw):
        if fd in fds and fault=='partial_write':real['write'](fd,raw[:2]);fired.append(1);raise OSError('partial')
        return real['write'](fd,raw)
    def fsync(fd):
        if fd in fds and fault=='fsync':fired.append(1);raise OSError('fsync')
        return real['fsync'](fd)
    def read(fd,n):
        raw=real['read'](fd,n)
        if fd in fds and raw and fault=='readback':fired.append(1);return b'x'+raw[1:]
        return raw
    def close(fd):
        target=fd in fds;fds.discard(fd);result=real['close'](fd)
        if target and fault=='close':fired.append(1);raise OSError('close after actual close')
        return result
    for name,fn in [('open',opened),('write',write),('fsync',fsync),('read',read),('close',close)]:monkeypatch.setattr(m.os,name,fn)
    try:
        with pytest.raises((OSError,ValueError)):owner.write(tmp_path/'evidence',b'original')
        assert fired and not fds and (tmp_path/'evidence').exists()
    finally:owner.close()


def test_created_directory_swap_at_fsync_never_adopted(tmp_path,monkeypatch):
    owner=m.OwnedTree(tmp_path);sync=m.os.fsync;fired=[];target=tmp_path/'new'
    def swapped(fd):
        if target.exists() and not fired:
            fired.append(1);target.rename(tmp_path/'retained');target.mkdir()
        return sync(fd)
    monkeypatch.setattr(m.os,'fsync',swapped)
    try:
        with pytest.raises(ValueError):owner.mkdir(target)
        assert fired and list(target.iterdir())==[]
    finally:owner.close()


@pytest.mark.parametrize('kind',['file','nested_ancestor'])
def test_retained_owned_identity_not_same_byte_or_same_inode_alias(tmp_path,kind):
    owner=m.OwnedTree(tmp_path);owner.mkdir(tmp_path/'a');owner.mkdir(tmp_path/'a/b')
    target=tmp_path/'a/b/one';owner.write(target,b'unchanged')
    if kind=='file':target.rename(target.with_suffix('.retained'));target.write_bytes(b'unchanged')
    else:
        (tmp_path/'a').rename(tmp_path/'retained');(tmp_path/'a').mkdir();(tmp_path/'a/b').mkdir()
        os.link(tmp_path/'retained/b/one',target)
    try:
        with pytest.raises(ValueError):owner.write(tmp_path/'a/b/two',b'forbidden')
        assert not (tmp_path/'a/b/two').exists() and target.read_bytes()==b'unchanged'
    finally:owner.close()


@pytest.mark.parametrize('what',['stage_file','stage_extra','archive','manifest','output_extra'])
def test_final_cleanup_drift_cannot_return_prepared(tmp_path,monkeypatch,what):
    dest=tmp_path/'prep';close=m.OwnedTree.close;fired=[];foreign=[]
    def mutate(owner,primary=None):
        result=close(owner,primary)
        if (dest/'PREPARATION_ONLY.json').exists() and not fired:
            fired.append(1)
            target={'stage_file':dest/'stage'/m.pkg.LAUNCHER_REL,'stage_extra':dest/'stage/new',
                    'archive':dest/'source.tar.gz','manifest':dest/'PREPARATION_ONLY.json',
                    'output_extra':dest/'foreign'}[what]
            raw=target.read_bytes() if target.exists() else b'foreign'
            if target.exists():target.rename(tmp_path/('retained_'+target.name))
            target.write_bytes(raw);foreign.append((target,raw))
        return result
    monkeypatch.setattr(m.OwnedTree,'close',mutate)
    with pytest.raises((ValueError,OSError)) as caught:m.prepare_offline(destination=dest)
    assert caught.value.partial_preparation_not_accepted and fired
    assert all(p.read_bytes()==raw for p,raw in foreign)


def test_primary_error_and_secondary_close_both_retained(tmp_path,monkeypatch):
    write=m.os.write;close=m.os.close;primary=OSError('PRIMARY_WRITE');called=[]
    def failed_write(*args):raise primary
    def failed_close(fd):
        close(fd);called.append(1);raise OSError('SECONDARY_CLOSE')
    owner=m.OwnedTree(tmp_path)
    monkeypatch.setattr(m.os,'write',failed_write);monkeypatch.setattr(m.os,'close',failed_close)
    try:
        with pytest.raises(OSError) as caught:owner.write(tmp_path/'one',b'raw')
        assert caught.value is primary and any('SECONDARY_CLOSE' in n for n in primary.__notes__)
        assert called and (tmp_path/'one').exists()
    finally:owner.close()


def test_supplied_checks_rebind_after_final_output_check(tmp_path,prepared,monkeypatch):
    kw=supplied(tmp_path,prepared);original=m.c.refuse_existing_output;calls=[];foreign=[]
    def swapped(root):
        result=original(root);calls.append(1)
        if len(calls)==2:
            target=kw['source_review_path'];raw=target.read_bytes();target.rename(tmp_path/'retained_review');target.write_bytes(raw);foreign.append(raw)
        return result
    monkeypatch.setattr(m.c,'refuse_existing_output',swapped)
    with pytest.raises(ValueError):m.verify_supplied_facts(**kw)
    assert calls==[1,1] and kw['source_review_path'].read_bytes()==foreign[0]

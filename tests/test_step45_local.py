"""Synthetic-only fixed local orchestration tests. No real cache/W0/network."""
import copy
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from campaigns.elva_20261127 import step45_local as m
from campaigns.elva_20261127 import step45_science as s
from tests.test_step45_science import fixture,sealed


class FullSuiteEvidence:
    """Explicit Main-only plugin; never activated by normal import/collection."""
    def __init__(self,xml_path,base_temp,nodes_path,meta_path):
        self.xml_path=Path(xml_path);self.base_temp=Path(base_temp)
        self.nodes_path=Path(nodes_path);self.meta_path=Path(meta_path)
        self.args=['tests','-q','-p','no:cacheprovider','--junitxml='+str(self.xml_path),'--basetemp='+str(self.base_temp)]
        self.nodes=[];self.outcomes={};self.deselected=0;self.collection_errors=0
        self.historical_ids=[]

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self,item):
        with historical_git_cli(item) as applied:
            if applied:self.historical_ids.append(item.nodeid)
            yield

    def pytest_sessionstart(self,session):
        config=session.config
        self.env={k:os.environ.get(k) for k in ('PYTEST_DISABLE_PLUGIN_AUTOLOAD','PYTEST_ADDOPTS','PYTEST_PLUGINS')}
        assert self.env=={'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':None,'PYTEST_PLUGINS':None}
        assert list(config.invocation_params.args)==self.args
        assert Path(config.rootpath)==m.ROOT and config.inipath is None
        assert not config.option.keyword and not config.option.markexpr and not config.option.collectonly
        assert not config.option.ignore and not config.option.ignore_glob
        self.before=m.repository_inventory();self.pytest_version=pytest.__version__
        self.plugins=sorted(name for name,plugin in config.pluginmanager.list_name_plugin() if plugin is not None and not name.isdigit())

    def pytest_collection_finish(self,session):
        self.nodes=[item.nodeid for item in session.items]
        assert self.nodes and len(self.nodes)==len(set(self.nodes))
        for item in session.items:
            assert not any(k==m.NODE_PROPERTY for k,v in item.user_properties)
            item.user_properties.append((m.NODE_PROPERTY,s.sha(item.nodeid.encode('utf-8'))))

    def pytest_deselected(self,items):self.deselected+=len(items)

    def pytest_collectreport(self,report):
        if report.failed:self.collection_errors+=1

    def pytest_runtest_logreport(self,report):
        h=s.sha(report.nodeid.encode('utf-8'))
        status=report.outcome if not hasattr(report,'wasxfail') else 'xfail_or_xpass'
        self.outcomes.setdefault(h,[]).append(report.when+':'+status)

    def finish(self,exitcode):
        if sorted(self.historical_ids)!=sorted(m.HISTORICAL_GIT_IDS):
            raise ValueError('Historical fixture must execute exactly once for each disclosed test')
        after=m.repository_inventory();nodes_raw=s.json_bytes(self.nodes)
        xml_raw,_=m.read_bound(self.xml_path,maximum=m.EVIDENCE_MAXIMUM)
        meta=dict(schema='step45-fullrepo-v1',status='FULL_REPOSITORY_PASSED_SAME_PROCESS',
            before=self.before,after=after,exitcode=int(exitcode),pytest_version=self.pytest_version,
            root=str(m.ROOT),config_file=None,env=self.env,args=self.args,plugins=self.plugins,
            deselected=self.deselected,collection_errors=self.collection_errors,count=len(self.nodes),
            outcomes=self.outcomes,nodes_sha256=s.sha(nodes_raw),junit_sha256=s.sha(xml_raw),
            historical_git_fixture=dict(nodeids=list(m.HISTORICAL_GIT_IDS),inputs=m.HISTORICAL_GIT_INPUTS),
            nodes=dict(path=str(self.nodes_path.relative_to(m.ROOT)),sha256=s.sha(nodes_raw)),
            junit=dict(path=str(self.xml_path.relative_to(m.ROOT)),sha256=s.sha(xml_raw)))
        raw=s.json_bytes(meta);m.verify_full_repository(raw,nodes_raw,xml_raw,after)
        s._write(self.nodes_path,nodes_raw);s._write(self.meta_path,raw)
        return meta


@contextmanager
def historical_git_cli(item):
    """Historical unit-test input, never current Git ownership/launch evidence.

    Old SDK/volume doubles were inert; their Git check was live. This explicit
    plugin fixture supplies historical CLI inputs without changing that guard,
    old source/test bytes, or actual repository configuration.
    """
    if item.nodeid not in m.HISTORICAL_GIT_IDS:
        yield False
        return
    launch=item.module.live.launch
    if (str(launch.EXPECTED_REPO)!=m.HISTORICAL_GIT_INPUTS['cwd']
            or launch.EXPECTED_BRANCH!=m.HISTORICAL_GIT_INPUTS['branch']
            or launch.EXPECTED_ORIGIN!=m.HISTORICAL_GIT_INPUTS['origin']):
        raise ValueError('Frozen historical Git contract changed')
    original=launch.subprocess.check_output
    def inert(argv,*args,**kwargs):
        first=argv.split()[0] if isinstance(argv,str) and argv.split() else (argv[0] if isinstance(argv,(list,tuple)) and argv else '')
        if Path(str(first)).name!='git':return original(argv,*args,**kwargs)
        if args or kwargs!={'cwd':str(launch.EXPECTED_REPO),'text':True} or type(argv)is not list:
            raise ValueError('Unexpected historical Git CLI signature')
        responses={('git','branch','--show-current'):launch.EXPECTED_BRANCH,
                   ('git','remote','get-url','origin'):launch.EXPECTED_ORIGIN}
        if tuple(argv) not in responses:raise ValueError('Unexpected historical Git argv')
        return responses[tuple(argv)]+'\n'
    launch.subprocess.check_output=inert
    try:yield True
    finally:launch.subprocess.check_output=original


def case_bundle(tmp_path):
    settings,split,cases,records,w0=fixture();raw,h=sealed(settings,split,records)
    owner=m.OwnedDirectory(tmp_path/'owned');seal=owner.write('ranking.json',raw)
    roots={g:tmp_path/g for g in ('train','validation')};rows=[]
    for group in roots:
        roots[group].mkdir()
        for c in cases[group]:
            buff=io.BytesIO();np.savez_compressed(buff,image=c['image'].numpy(),mask=c['labels'].numpy(),voxel_ml=c['voxel_ml'])
            raw=buff.getvalue();(roots[group]/f"{c['id']}.npz").write_bytes(raw)
            rows.append(dict(patient=c['id'],split=group,bytes=len(raw),sha256=s.sha(raw),shape=list(c['image'].shape)))
    return settings,split,cases,w0,owner,seal,roots,dict(files=rows)


def test_hash_same_bounded_bytes_and_inode_rebind(tmp_path):
    p=tmp_path/'a';p.write_bytes(b'abc');raw,t=m.read_bound(p,s.sha(b'abc'),3);assert raw==b'abc'
    assert m.rebind(t)==raw
    p.rename(tmp_path/'old');p.write_bytes(raw)
    with pytest.raises(RuntimeError):m.rebind(t)


@pytest.mark.parametrize('problem',['symlink','ancestor_symlink','overlarge','hash','directory'])
def test_invalid_inputs_refused(tmp_path,problem):
    p=tmp_path/'file';p.write_bytes(b'abc');maximum=3;h=s.sha(b'abc')
    if problem=='symlink':q=tmp_path/'alias';q.symlink_to(p);p=q
    if problem=='ancestor_symlink':
        d=tmp_path/'dir';d.mkdir();p.rename(d/'file');q=tmp_path/'alias';q.symlink_to(d,target_is_directory=True);p=q/'file'
    if problem=='overlarge':maximum=2
    if problem=='hash':h='0'*64
    if problem=='directory':p=tmp_path
    with pytest.raises((ValueError,OSError)):m.read_bound(p,h,maximum)


def test_exclusive_owned_records_refuse_alias_duplicates_and_replacement(tmp_path):
    owner=m.OwnedDirectory(tmp_path/'out');token=owner.write('a.json',b'{}');assert m.rebind(token)==b'{}'
    with pytest.raises(FileExistsError):owner.write('a.json',b'bad')
    with pytest.raises(ValueError):owner.write('../bad',b'bad')
    owner.path.rename(tmp_path/'original');owner.path.mkdir()
    with pytest.raises(RuntimeError):owner.write('foreign.json',b'bad')
    assert not list(owner.path.iterdir())
    with pytest.raises(RuntimeError):owner.close()


def test_seal_verified_before_every_cache_read(tmp_path,monkeypatch):
    settings,split,cases,w0,owner,seal,roots,manifest=case_bundle(tmp_path)
    old=m.read_bound;events=[]
    def observed(path,*a,**k):
        events.append(str(path));return old(path,*a,**k)
    monkeypatch.setattr(m,'read_bound',observed)
    groups,tokens=m.load_sealed_cases(split,manifest,roots,seal,settings)
    seen=set()
    for i,path in enumerate(events):
        if path.endswith('.npz') and path not in seen:
            assert i>0 and events[i-1]==seal['path'];seen.add(path)
    assert len(seen)==6
    firstval=next(i for i,p in enumerate(events) if '/validation/' in p)
    assert events[0]==seal['path'] and events[firstval-1]==seal['path']
    assert len(tokens)==6 and [c['id'] for c in groups['validation']]==split['validation']
    assert all('test0' not in p for p in events);owner.close()


@pytest.mark.parametrize('problem',['missing_seal','changed_seal','samebyte_replaced_seal','missing_cache','hash','size','shape','membership','duplicate','test_in_manifest','labels','nonfinite'])
def test_loader_failures_no_training(tmp_path,problem):
    settings,split,cases,w0,owner,seal,roots,manifest=case_bundle(tmp_path)
    if problem=='missing_seal':Path(seal['path']).rename(owner.path/'held')
    if problem=='changed_seal':Path(seal['path']).write_bytes(b'bad')
    if problem=='samebyte_replaced_seal':
        p=Path(seal['path']);raw=p.read_bytes();p.rename(owner.path/'held');p.write_bytes(raw)
    row=manifest['files'][0];p=roots['train']/f"{row['patient']}.npz"
    if problem=='missing_cache':p.rename(roots['train']/'held')
    if problem=='hash':row['sha256']='a'*64
    if problem=='size':row['bytes']+=1
    if problem=='shape':row['shape'][0]+=1
    if problem=='membership':manifest['files'].pop()
    if problem=='duplicate':manifest['files'][1]=row
    if problem=='test_in_manifest':row['patient']='test0'
    if problem in ('labels','nonfinite'):
        c=cases['train'][0];x=c['image'].numpy().copy();mask=c['labels'].numpy().copy()
        if problem=='labels':mask[0,0,0]=9
        else:x[0,0,0]=np.nan
        buff=io.BytesIO();np.savez_compressed(buff,image=x,mask=mask,voxel_ml=.01);raw=buff.getvalue();p.write_bytes(raw)
        row['sha256']=s.sha(raw);row['bytes']=len(raw)
    with pytest.raises((ValueError,RuntimeError,FileNotFoundError)):
        m.load_sealed_cases(split,manifest,roots,seal,settings)
    assert not (owner.path/'study').exists();owner.close()


def test_missing_seal_prevents_first_binary_read(tmp_path,monkeypatch):
    settings,split,cases,w0,owner,seal,roots,manifest=case_bundle(tmp_path)
    Path(seal['path']).rename(owner.path/'held');old=m.read_bound;opened=[]
    def observe(path,*a,**k):
        opened.append(str(path));return old(path,*a,**k)
    monkeypatch.setattr(m,'read_bound',observe)
    with pytest.raises(FileNotFoundError):m.load_sealed_cases(split,manifest,roots,seal,settings)
    assert not any(p.endswith('.npz') for p in opened);owner.close()


def test_review_rejects_plan_or_synthetic_acceptance():
    for status in ('ACCEPT_PLAN_LOCAL_ONLY','ACCEPT_SOURCE_LOCAL','SYNTHETIC_PASS'):
        with pytest.raises(ValueError):m.require_review(s.json_bytes(dict(status=status)),{})


def test_fixed_production_entry_has_no_injection_parameters():
    import inspect
    assert not inspect.signature(m.run_local).parameters
    assert m.OUTPUT.name=='step45_full_local_v1' and m.SECONDS==172800
    assert set(m.CACHES)=={'train','validation'}
    assert m.CACHES['validation']==m.ROOT/'campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache'


def test_fresh_import_no_modal_or_wandb():
    code="""import builtins
old=builtins.__import__
def block(name,*a,**kw):
 if name.split('.')[0] in ('modal','wandb'):raise AssertionError(name)
 return old(name,*a,**kw)
builtins.__import__=block
from campaigns.elva_20261127 import step45_local,audit_step45
assert step45_local.IDENTITY=='step45_full_local_v1'
"""
    r=subprocess.run([sys.executable,'-B','-c',code],cwd=m.ROOT,capture_output=True,text=True,timeout=30)
    assert r.returncode==0,r.stderr


def test_combined_read_and_close_errors_preserve_primary(tmp_path,monkeypatch):
    p=tmp_path/'input';p.write_bytes(b'abc');old=m.os.close
    def close(fd):old(fd);raise OSError('close error')
    monkeypatch.setattr(m.os,'close',close)
    with pytest.raises(BaseExceptionGroup) as caught:m.read_bound(p,'0'*64)
    assert isinstance(caught.value.exceptions[0],ValueError)
    assert isinstance(caught.value.exceptions[1],OSError)


def test_fixed_entry_refuses_unaccepted_review_before_binary_io(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout='elva/cs230-uterine-fibroid\n'))
    monkeypatch.setattr(m,'free_bytes',lambda:30*2**30)
    monkeypatch.setattr(m.torch.backends.mps,'is_available',lambda:True)
    monkeypatch.setattr(m,'source_inventory',lambda:{})
    calls=[]
    def observe(path,*a,**kw):calls.append(path);return b'{"status":"ACCEPT_PLAN_LOCAL_ONLY"}',{}
    monkeypatch.setattr(m,'read_bound',observe)
    with pytest.raises(ValueError,match='final source review'):m.run_local()
    assert calls==[m.REVIEW]


def test_actual_seal_npz_science_audit_bridge(tmp_path):
    import time,torch
    from campaigns.elva_20261127 import audit_step45
    settings,split,cases,w0,owner,seal,roots,manifest=case_bundle(tmp_path)
    groups,tokens=m.load_sealed_cases(split,manifest,roots,seal,settings)
    before=torch.get_num_threads();torch.set_num_threads(2)
    try:
        raw=m.rebind(seal);deadline=time.monotonic()+180
        s.run_study(groups['train'],groups['validation'],split,w0,raw,seal['sha256'],owner.path/'study',settings=settings,deadline=deadline)
        result=audit_step45.audit(owner.path/'study',groups['train'],groups['validation'],split,w0,raw,seal['sha256'],settings=settings,device='cpu',deadline=deadline)
        assert result['selected_checkpoint_reinferences']==18 and result['arm_mask_rows_checked']==216
        for token in tokens:m.rebind(token)
        owner.check()
    finally:torch.set_num_threads(before);owner.close()


def evidence_fixture():
    nodes=['tests/test_example.py::test_one[long_'+('x'*8192)+']','tests/test_example.py::test_two[time123.456]',*m.HISTORICAL_GIT_IDS]
    current={n.split('::')[0]:'a'*64 for n in nodes};raw=s.json_bytes(nodes);root=ET.Element('testsuites');suite=ET.SubElement(root,'testsuite')
    outcomes={}
    for node in nodes:
        h=s.sha(node.encode());cl,name=m.junit_key(node);case=ET.SubElement(suite,'testcase',classname=cl,name=name)
        props=ET.SubElement(case,'properties');ET.SubElement(props,'property',name=m.NODE_PROPERTY,value=h)
        outcomes[h]=['setup:passed','call:passed','teardown:passed']
    xml=ET.tostring(root)
    meta=dict(schema='step45-fullrepo-v1',status='FULL_REPOSITORY_PASSED_SAME_PROCESS',before=current.copy(),after=current.copy(),
        exitcode=0,pytest_version='8.3.4',root=str(m.ROOT),config_file=None,
        env={'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':None,'PYTEST_PLUGINS':None},
        args=['tests','-q','-p','no:cacheprovider','--junitxml=x','--basetemp=y'],deselected=0,collection_errors=0,
        count=len(nodes),nodes_sha256=s.sha(raw),junit_sha256=s.sha(xml),outcomes=outcomes,
        historical_git_fixture=dict(nodeids=list(m.HISTORICAL_GIT_IDS),inputs=copy.deepcopy(m.HISTORICAL_GIT_INPUTS)))
    return meta,nodes,root,current


def verify_fixture(meta,nodes,root,current):
    raw=s.json_bytes(nodes);xml=ET.tostring(root);meta['nodes_sha256']=s.sha(raw);meta['junit_sha256']=s.sha(xml)
    return m.verify_full_repository(s.json_bytes(meta),raw,xml,current)


def test_exact_long_raw_ids_retained_without_truncation():
    meta,nodes,root,current=evidence_fixture();result=verify_fixture(meta,nodes,root,current)
    assert result['count']==4 and len(nodes[0])>8192
    assert root.find('.//testcase').get('name').endswith('x]')


@pytest.mark.parametrize('problem',['subset_argv','exit','before','after','environment','config','version','deselected','collectionerror','count','missing_node','duplicate_node','phase','duplicate_phase','failed','skip','missing_property','duplicate_property','wrong_property','wrong_name','collision'])
def test_fullrepo_evidence_fail_closed(problem):
    meta,nodes,root,current=evidence_fixture();case=root.find('.//testcase');h=s.sha(nodes[0].encode())
    if problem=='subset_argv':meta['args'][0]='tests/test_example.py'
    if problem=='exit':meta['exitcode']=1
    if problem=='before':meta['before']={}
    if problem=='after':meta['after']={}
    if problem=='environment':meta['env']['PYTEST_ADDOPTS']='-k chosen'
    if problem=='config':meta['config_file']='pytest.ini'
    if problem=='version':meta['pytest_version']='9'
    if problem=='deselected':meta['deselected']=1
    if problem=='collectionerror':meta['collection_errors']=1
    if problem=='count':meta['count']=3
    if problem=='missing_node':nodes.pop()
    if problem=='duplicate_node':nodes[1]=nodes[0]
    if problem=='phase':meta['outcomes'][h][0]='setup:failed'
    if problem=='duplicate_phase':meta['outcomes'][h].append('call:passed')
    if problem=='failed':ET.SubElement(case,'failure')
    if problem=='skip':ET.SubElement(case,'skipped')
    if problem=='missing_property':case.remove(case.find('properties'))
    if problem=='duplicate_property':ET.SubElement(case.find('properties'),'property',name=m.NODE_PROPERTY,value=h)
    if problem=='wrong_property':case.find('.//property').set('value','0'*64)
    if problem=='wrong_name':case.set('name','wrong')
    if problem=='collision':
        nodes=['tests/a.py::b::test','tests/a/b.py::test',*m.HISTORICAL_GIT_IDS];current.update({'tests/a.py':'a','tests/a/b.py':'b'})
        meta['before']=current.copy();meta['after']=current.copy()
        meta['outcomes']={s.sha(n.encode()):['setup:passed','call:passed','teardown:passed'] for n in nodes}
        with pytest.raises(ValueError,match='classname/name collision'):verify_fixture(meta,nodes,root,current)
        return
    with pytest.raises(ValueError):verify_fixture(meta,nodes,root,current)


def test_fullrepo_bound_xml_refuses_oversize_and_doctype(monkeypatch):
    meta,nodes,root,current=evidence_fixture();raw=s.json_bytes(nodes);xml=ET.tostring(root);mr=s.json_bytes(meta)
    monkeypatch.setattr(m,'EVIDENCE_MAXIMUM',len(xml)-1)
    with pytest.raises(ValueError,match='Oversized'):m.verify_full_repository(mr,raw,xml,current)
    monkeypatch.setattr(m,'EVIDENCE_MAXIMUM',32*1024**2)
    with pytest.raises(ValueError,match='unsafe'):m.verify_full_repository(mr,raw,b'<!DOCTYPE unsafe>'+xml,current)


def test_source_archive_exact_bytes_and_members():
    import tarfile
    sources={'a.py':s.sha(b'abc')};buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as t:
        item=tarfile.TarInfo('a.py');item.size=3;t.addfile(item,io.BytesIO(b'abc'))
    m.verify_source_archive(buf.getvalue(),sources)
    with pytest.raises(ValueError):m.verify_source_archive(buf.getvalue(),{'a.py':'f'*64})
    with pytest.raises(ValueError):m.verify_source_archive(buf.getvalue(),{'b.py':s.sha(b'abc')})


def historical_item(nodeid=None):
    from types import SimpleNamespace
    from campaigns.elva_20261127 import launch_dropout
    return SimpleNamespace(nodeid=nodeid or m.HISTORICAL_GIT_IDS[0],
        module=SimpleNamespace(live=SimpleNamespace(launch=launch_dropout)))


def test_historical_cli_uses_original_guard_and_restores(monkeypatch):
    item=historical_item();launch=item.module.live.launch;calls=[]
    def real_boundary(*a,**k):calls.append((a,k));return 'delegated'
    monkeypatch.setattr(launch.subprocess,'check_output',real_boundary)
    original_guard=launch.assert_own_checkout_identity;original_git=launch.git
    with historical_git_cli(item) as used:
        assert used and launch.git is original_git and launch.assert_own_checkout_identity is original_guard
        result=original_guard()
        assert result['origin']==m.HISTORICAL_GIT_INPUTS['origin']
        assert launch.subprocess.check_output(['harmless'])=='delegated'
    assert launch.subprocess.check_output is real_boundary and len(calls)==1


def test_historical_fixture_wrong_origin_still_rejected(monkeypatch):
    item=historical_item();launch=item.module.live.launch
    with historical_git_cli(item):
        inert=launch.subprocess.check_output
        def wrong(argv,*a,**k):
            if argv==['git','remote','get-url','origin']:return 'https://github.com/elvayuhao/cs230-fibroid-elva.git\n'
            return inert(argv,*a,**k)
        monkeypatch.setattr(launch.subprocess,'check_output',wrong)
        with pytest.raises(ValueError,match='Own origin required'):launch.assert_own_checkout_identity()
        monkeypatch.undo()


@pytest.mark.parametrize('problem',['status','absolute_git','wrong_cwd','extra_option','tuple','string'])
def test_historical_cli_refuses_unscoped_git(problem):
    item=historical_item();launch=item.module.live.launch
    argv=['git','branch','--show-current'];kw={'cwd':str(launch.EXPECTED_REPO),'text':True}
    if problem=='status':argv=['git','status']
    if problem=='absolute_git':argv[0]='/usr/bin/git'
    if problem=='wrong_cwd':kw['cwd']='/tmp'
    if problem=='extra_option':kw['shell']=True
    if problem=='tuple':argv=tuple(argv)
    if problem=='string':argv='git branch --show-current'
    with historical_git_cli(item):
        with pytest.raises(ValueError):launch.subprocess.check_output(argv,**kw)


@pytest.mark.parametrize('error',[RuntimeError,KeyboardInterrupt])
def test_historical_cli_restored_on_error_and_never_leaks(error):
    item=historical_item();launch=item.module.live.launch;old=launch.subprocess.check_output;entry=m.run_local
    with pytest.raises(error):
        with historical_git_cli(item):raise error('preserved')
    assert launch.subprocess.check_output is old and m.run_local is entry
    with historical_git_cli(historical_item('tests/test_other.py::test_a')) as used:
        assert used is False and launch.subprocess.check_output is old


@pytest.mark.parametrize('problem',['missing','different_node','live_claim','origin'])
def test_evidence_requires_exact_historical_fixture_disclosure(problem):
    meta,nodes,root,current=evidence_fixture();d=meta['historical_git_fixture']
    if problem=='missing':meta.pop('historical_git_fixture')
    if problem=='different_node':d['nodeids'][0]='tests/test_other.py::test_a'
    if problem=='live_claim':d['inputs']['live_ownership_evidence']=True
    if problem=='origin':d['inputs']['origin']='https://github.com/elvayuhao/cs230-fibroid-elva.git'
    with pytest.raises(ValueError,match='historical Git fixture'):verify_fixture(meta,nodes,root,current)

"""Real tiny interruption/completion parity; no real MRI or provider calls."""
import ast
import copy
import io
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import step45_completion as c
from campaigns.elva_20261127 import step45_science as s, audit_step45 as a
from tests.test_step45_science import fixture, sealed


def tree_copy(source, dest, cases):
    """Explicit synthetic fixture creation, never production clone behavior."""
    dest.mkdir()
    for name in sorted(c.donor_names(cases)):
        p=dest/name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, p)
    return dest


def equal(value, other):
    if torch.is_tensor(value):
        assert torch.equal(value.cpu(), other.cpu())
    elif isinstance(value, np.ndarray):
        assert np.array_equal(value, other)
    elif isinstance(value, dict):
        assert value.keys()==other.keys()
        for k in value: equal(value[k], other[k])
    elif isinstance(value, (list, tuple)):
        assert len(value)==len(other)
        for v,o in zip(value, other): equal(v,o)
    else:
        assert value==other


@pytest.fixture(scope='module')
def uninterrupted(tmp_path_factory):
    settings,split,cases,records,w0=fixture()
    raw,h=sealed(settings,split,records)
    parent=tmp_path_factory.mktemp('uninterrupted')
    old=torch.get_num_threads();torch.set_num_threads(2)
    try:
        s.run_study(cases['train'],cases['validation'],split,w0,raw,h,parent/'study',
                    settings=settings,device='cpu',deadline=time.monotonic()+180)
    finally:torch.set_num_threads(old)
    return settings,split,cases,w0,raw,h,parent/'study'


@pytest.fixture(scope='module')
def completed(uninterrupted,tmp_path_factory):
    settings,split,cases,w0,raw,h,source=uninterrupted
    root=tree_copy(source,tmp_path_factory.mktemp('completion')/'study',cases['validation'])
    donor={n:(root/n).read_bytes() for n in c.donor_names(cases['validation'])}
    old=torch.get_num_threads();torch.set_num_threads(2)
    try:
        result=c.run_completion(cases['train'],cases['validation'],split,w0,raw,h,root,
            settings=settings,device='cpu',deadline=time.monotonic()+180)
        audited=a.audit(root,cases['train'],cases['validation'],split,w0,raw,h,
            settings=settings,device='cpu',deadline=time.monotonic()+180)
    finally:torch.set_num_threads(old)
    assert all((root/n).read_bytes()==value for n,value in donor.items())
    return root,result,audited


def test_actual_completion_matches_uninterrupted_all_state_streams_metrics(uninterrupted,completed):
    settings,split,cases,w0,raw,h,source=uninterrupted
    root,results,audited=completed
    assert set(results)==set(s.ARMS)
    for arm in s.ARMS:
        for epoch in range(13):
            name=f'{arm}/epochs/epoch_{epoch:02d}'
            left=torch.load(root/(name+'.pt'),map_location='cpu',weights_only=False)
            right=torch.load(source/(name+'.pt'),map_location='cpu',weights_only=False)
            equal(left,right)
            left=json.loads((root/(name+'.json')).read_bytes())
            right=json.loads((source/(name+'.json')).read_bytes())
            left['history'].pop('seconds');right['history'].pop('seconds')
            equal(left,right)
            if epoch:
                assert (root/f'{arm}/streams/epoch_{epoch:02d}.json').read_bytes()==(source/f'{arm}/streams/epoch_{epoch:02d}.json').read_bytes()
        for selection in ('best','final'):
            assert (root/f'{arm}/{selection}_metrics.json').read_bytes()==(source/f'{arm}/{selection}_metrics.json').read_bytes()
    assert audited['probability_max_abs_error']==0
    assert audited['checkpoints_decoded']==135 and audited['selected_checkpoint_reinferences']==18
    assert audited['input_batches_replayed']==24 and audited['arm_mask_rows_checked']==216
    assert not audited['full_study_accepted'] and audited['synthetic_only']


@pytest.mark.parametrize('problem',['missing','extra','failure','alias','empty_extra_dir','already_completed'])
def test_exact_donor_prepared_namespace(uninterrupted,tmp_path,problem):
    settings,split,cases,w0,raw,h,source=uninterrupted
    root=tree_copy(source,tmp_path/'study',cases['validation'])
    if problem=='missing':(root/'clean/TRAINED.json').unlink()
    if problem=='extra':(root/'extra.json').write_text('{}')
    if problem=='failure':(root/'FAILED.json').write_text('{}')
    if problem=='alias':(root/'alias').symlink_to(root/'missing')
    if problem=='empty_extra_dir':(root/'extra').mkdir()
    if problem=='already_completed':(root/'sham_schedule').mkdir()
    with pytest.raises((ValueError,RuntimeError)):c.Borrowed(root,cases['validation'])


@pytest.mark.parametrize('problem',['model','optimizer','best','history_best','rank','epoch','rng','claims','common'])
def test_corrupted_continuation_refused(uninterrupted,tmp_path,problem):
    settings,split,cases,w0,raw,h,source=uninterrupted
    root=tree_copy(source,tmp_path/'study',cases['validation'])
    p=root/'cf_schedule/epochs/epoch_10.pt'
    ck=torch.load(p,map_location='cpu',weights_only=False)
    if problem=='model':next(iter(ck['model'].values())).add_(1)
    if problem=='optimizer':next(iter(ck['optimizer']['state'].values()))['step'].add_(1)
    if problem=='best':ck['best_epoch']=99
    if problem=='rank':ck['ranking_sha256']='0'*64
    if problem=='epoch':ck['epoch']=11
    if problem=='rng':ck['rng'].pop('torch')
    if problem=='claims':ck['healthy_tissue_verified']=True
    torch.save(ck,p)
    if problem=='history_best':
        q=p.with_suffix('.json');d=json.loads(q.read_bytes());d['history']['best_dice']+=.1;q.write_bytes(s.json_bytes(d))
    if problem=='common':
        q=root/'clean/streams/epoch_11.json';d=json.loads(q.read_bytes());d['rows'][0]['epoch']=10;q.write_bytes(s.json_bytes(d))
    old=torch.get_num_threads();torch.set_num_threads(2)
    try:
        with pytest.raises((ValueError,RuntimeError,AssertionError)):
            c.run_completion(cases['train'],cases['validation'],split,w0,raw,h,root,
                settings=settings,device='cpu',deadline=time.monotonic()+180)
    finally:torch.set_num_threads(old)
    assert not (root/'TRAINING_COMPLETE_PENDING_AUDIT.json').exists()


@pytest.mark.parametrize('kind',['bytes','inode','ancestor'])
def test_borrowed_late_change_not_adopted(uninterrupted,tmp_path,kind):
    settings,split,cases,w0,raw,h,source=uninterrupted
    root=tree_copy(source,tmp_path/'study',cases['validation'])
    guard=c.Borrowed(root,cases['validation']);p=root/'clean/TRAINED.json'
    if kind=='bytes':p.write_bytes(p.read_bytes()+b' ')
    elif kind=='inode':
        raw=p.read_bytes();p.rename(tmp_path/'retained');p.write_bytes(raw)
    else:
        root.rename(tmp_path/'retained');shutil.copytree(tmp_path/'retained',root)
    with pytest.raises((ValueError,RuntimeError)):guard.finish()


def test_python_random_consumer_allowlist():
    root=Path(__file__).absolute().parents[1]
    paths=['campaigns/elva_20261127/step45_science.py','campaigns/elva_20261127/step45_completion.py',
        'campaigns/elva_20261127/step4_exploratory.py','fibroid/paired_continuation.py',
        'fibroid/paired_augmentation.py','fibroid/rsc_suppress.py','fibroid/model.py','fibroid/losses.py']
    calls=[]
    for name in paths:
        tree=ast.parse((root/name).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module=='random':
                raise AssertionError('Unreviewed Python random alias')
            if isinstance(node,ast.Import):
                assert all(n.name!='random' or n.asname in (None,'random') for n in node.names)
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='random':
                calls.append((name,node.func.attr))
    assert calls==[('campaigns/elva_20261127/step45_science.py','seed'),('campaigns/elva_20261127/step45_completion.py','seed'),
                   ('fibroid/paired_continuation.py','seed')]


def test_explicit_rng_restore_does_not_invent_python_state(uninterrupted):
    ck=torch.load(uninterrupted[-1]/'cf_schedule/epochs/epoch_10.pt',map_location='cpu',weights_only=False)
    torch.manual_seed(999);np.random.seed(999)
    c.restore_checkpoint_rng(ck,'cpu')
    assert torch.equal(torch.get_rng_state(),ck['rng']['torch'])
    equal(np.random.get_state(),ck['rng']['numpy'])
    ck['rng']['python']='fabricated'
    with pytest.raises(ValueError):c.restore_checkpoint_rng(ck,'cpu')


def test_no_modal_import_in_fresh_scientific_process():
    import subprocess,sys
    code="""import builtins
real=builtins.__import__
def reject(name,*a,**k):
 if name=='modal' or name.startswith('modal.'): raise AssertionError('Modal import')
 return real(name,*a,**k)
builtins.__import__=reject
import campaigns.elva_20261127.step45_completion
"""
    subprocess.run([sys.executable,'-B','-c',code],check=True,timeout=30)

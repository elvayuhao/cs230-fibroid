"""Actual tiny nine-arm loop then independent audit, plus corruption tests."""
import copy
import json
import shutil
import time

import numpy as np
import pytest
import torch

from campaigns.elva_20261127 import audit_step45 as a
from campaigns.elva_20261127 import step45_science as s
from tests.test_step45_science import fixture,sealed


@pytest.fixture(scope='module')
def study(tmp_path_factory):
    settings,split,cases,records,w0=fixture();raw,h=sealed(settings,split,records)
    root=tmp_path_factory.mktemp('audit_parent')/'study';old=torch.get_num_threads();torch.set_num_threads(2)
    s.run_study(cases['train'],cases['validation'],split,w0,raw,h,root,settings=settings,deadline=time.monotonic()+180)
    result=a.audit(root,cases['train'],cases['validation'],split,w0,raw,h,settings=settings,device='cpu',deadline=time.monotonic()+180)
    torch.set_num_threads(old)
    return settings,split,cases,w0,raw,h,root,result


def test_actual_nine_arm_audit_all_checkpoints_streams_panels(study):
    settings,split,cases,w0,raw,h,root,result=study
    assert result['input_batches_replayed']==24 and result['arm_mask_rows_checked']==216
    assert result['selected_checkpoint_reinferences']==18 and result['checkpoints_decoded']==135
    assert result['probability_max_abs_error']==0 and result['synthetic_only']
    assert not result['full_study_accepted'] and not result['independent_reviewer_binary_inference']
    assert len(result['artifact_sha256'])==len(a.expected_files(cases['validation']))
    assert len(result['paired']['comparisons'])==36
    prim=[r for r in result['paired']['comparisons'] if r['endpoint']=='PRIMARY_FINAL_EPOCH12']
    assert [(r['arm'],r['reference']) for r in prim]==list(s.PRIMARY)
    assert all(r['selection']=='final' for r in prim)
    assert len([r for r in result['paired']['comparisons'] if r['suppression_dose_confounded']])==8


def test_bootstrap_prespecified_patient_units_and_negative_results(study):
    result=study[-1];reports=copy.deepcopy(result['arms']);ids=study[1]['validation']
    for arm in reports:
        for phase in ('best','final'):
            for i,p in enumerate(reports[arm][phase]['patients']):p['dice']=.5
    for phase in ('best','final'):
        for p in reports['cf_continuous'][phase]['patients']:p['dice']=.2
    out=a.paired_statistics(reports,ids);first=out['comparisons'][0]
    assert first['mean_difference']==pytest.approx(-.3)
    assert first['exploratory_unadjusted_bootstrap95']==pytest.approx([-.3,-.3])
    assert out['draws']==10000 and out['seed']==20261203 and out['resampling_unit']=='patient'
    assert out==a.paired_statistics(reports,ids)


@pytest.mark.parametrize('problem',['missing_arm','missing_final','reordered_patient','duplicate_patient','nan','range'])
def test_paired_rejects_incomplete_or_invalid(study,problem):
    reports=copy.deepcopy(study[-1]['arms']);ids=copy.deepcopy(study[1]['validation'])
    if problem=='missing_arm':reports.pop('clean')
    if problem=='missing_final':reports['clean'].pop('final')
    if problem=='reordered_patient':reports['clean']['final']['patients'].reverse()
    if problem=='duplicate_patient':ids[1]=ids[0]
    if problem=='nan':reports['clean']['final']['patients'][0]['dice']=float('nan')
    if problem=='range':reports['clean']['final']['patients'][0]['dice']=2
    with pytest.raises(ValueError):a.paired_statistics(reports,ids)


@pytest.mark.parametrize('problem',['missing','extra_failure','dangling_alias','changed_after_read','samebyte_replacement'])
def test_artifact_inventory_and_live_rebinding(study,tmp_path,problem):
    root=tmp_path/'copy';shutil.copytree(study[-2],root);cases=study[2]['validation']
    if problem=='missing':(root/'STARTED.json').unlink()
    if problem=='extra_failure':(root/'FAILED.json').write_text('{}')
    if problem=='dangling_alias':(root/'FAILED.alias').symlink_to(root/'absent')
    if problem in ('missing','extra_failure','dangling_alias'):
        with pytest.raises(ValueError):a.Artifacts(root,cases)
    else:
        guard=a.Artifacts(root,cases);guard.raw('STARTED.json');p=root/'STARTED.json';raw=p.read_bytes()
        if problem=='changed_after_read':p.write_bytes(raw+b' ')
        else:p.rename(tmp_path/'held');p.write_bytes(raw)
        with pytest.raises(RuntimeError):guard.raw('STARTED.json')


@pytest.mark.parametrize('problem',['mask','metric','probability','checkpoint','panel','selection'])
def test_actual_audit_rejects_corruption(study,tmp_path,problem):
    settings,split,cases,w0,raw,h,source,_=study;root=tmp_path/'corrupt';shutil.copytree(source,root)
    if problem=='mask':
        p=root/'clean/streams/epoch_01.json';d=json.loads(p.read_bytes());d['rows'][0]['active']=True;p.write_bytes(s.json_bytes(d))
    if problem=='metric':
        p=root/'clean/final_metrics.json';d=json.loads(p.read_bytes());d['report']['patients'][0]['dice']=-1;p.write_bytes(s.json_bytes(d))
    if problem=='probability':
        p=root/'clean/qualitative/best/val0.npz'
        with np.load(p) as z:values=z['probability'].copy()
        values[0,0,0]=1-values[0,0,0];np.savez_compressed(p,probability=values)
    if problem=='checkpoint':
        p=root/'clean/final.pt';ck=torch.load(p,weights_only=False);ck['epoch']=11;torch.save(ck,p)
    if problem=='panel':(root/'clean/qualitative/best/val0_000.jpg').write_bytes(b'bad')
    if problem=='selection':
        p=root/'clean/TRAINED.json';d=json.loads(p.read_bytes());d['best_epoch']=99;p.write_bytes(s.json_bytes(d))
    old=torch.get_num_threads();torch.set_num_threads(2)
    try:
        with pytest.raises((ValueError,AssertionError,OSError)):
            a.audit(root,cases['train'],cases['validation'],split,w0,raw,h,settings=settings,device='cpu',deadline=time.monotonic()+120)
    finally:torch.set_num_threads(old)


def test_independent_error_counts_small_proxy_and_fp_components():
    image=torch.zeros(2,4,4);lab=torch.zeros(2,4,4,dtype=torch.uint8);lab[0,0,0]=3;lab[0,3,3]=1
    case=dict(id='p',image=image,labels=lab,myoma=lab==3,voxel_ml=.01)
    p=np.zeros((2,4,4),np.float32);p[0,0,0]=.8;p[0,3,3]=.9;p[1,3,3]=.7
    row=a.numeric_metrics(p,case,1)
    assert row['tp']==1 and row['fp']==2 and row['fn']==0
    assert row['false_positives']==1 and row['fp_wall']==1 and row['fp_background']==1
    assert row['lesions'][0]['detected'] and row['lesions'][0]['small_voxel_proxy']

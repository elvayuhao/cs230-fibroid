import json
import numpy as np
import pytest
import torch
from campaigns.elva_20261127 import native_runner as r
from campaigns.elva_20261127 import native_artifact_audit as a
from fibroid.experiment import atomic_write_json
from test_native_runner import fixture, Sink


def completed(tmp_path, *, both=False):
    tr,va,metadata,initial,cfg=fixture()
    root=tmp_path/'reduced'
    r.train_arm(tr,va,metadata,20,initial,root,cfg,sink_factory=Sink)
    if both:
        r.train_arm(tr,va,metadata,20,initial,tmp_path/'native',{**cfg,'arm':'native_detail'},
                    reference=root,sink_factory=Sink)
    return root,va,metadata,initial,cfg


def test_independent_actual_two_arm_artifact_checks(tmp_path):
    root,va,metadata,initial,cfg=completed(tmp_path,both=True)
    left=a.audit_arm(root,initial,cfg,metadata,va,20)
    right=a.audit_arm(tmp_path/'native',initial,{**cfg,'arm':'native_detail'},metadata,va,20,reference=root)
    assert left['complete']['completed_epochs']==right['complete']['completed_epochs']==2
    assert left['results']['final']['epoch']==right['results']['final']['epoch']==2
    assert not (root.parent/'NATIVE_AUDIT.json').exists()  # helpers cannot authorize publication


@pytest.mark.parametrize('fault',['stream','updates','bn','probability','slice','config','missing','failed','input_view'])
def test_native_artifact_corruption_fails_closed(tmp_path,fault):
    root,va,meta,initial,cfg=completed(tmp_path)
    if fault=='stream':
        path=root/'streams/epoch_01.json';rows=json.loads(path.read_text());rows[0]['plan'][0]['patient']='TEST'
        atomic_write_json(path,rows)
    elif fault in ('updates','bn'):
        ck=torch.load(root/'last.pt',weights_only=False)
        if fault=='updates':next(iter(ck['optimizer']['state'].values()))['step']+=1
        else:ck['model']['encoders.0.1.running_mean'][0]+=1
        torch.save(ck,root/'last.pt')
    elif fault=='probability':
        path=root/'qualitative/final/VAL.npz';prob=np.load(path)['probability'];prob[0,0,0]=np.nan
        np.savez_compressed(path,probability=prob)
    elif fault=='slice':
        path=root/'qualitative_final.json';d=json.loads(path.read_text());d['rows'][0]['fn']+=1;atomic_write_json(path,d)
    elif fault=='config':cfg={**cfg,'small_voxel_cutoff_training_only':5}
    elif fault=='missing':(root/'qualitative/final/VAL_000.jpg').unlink()
    elif fault=='input_view':
        path=root/'model_input_views/VAL.npz'
        with np.load(path) as data:values={k:data[k] for k in data.files}
        values['model_input_tile'][0,0]+=1;np.savez_compressed(path,**values)
    else:atomic_write_json(root/'FAILED.json',{'error':'test retained failure'})
    with pytest.raises((AssertionError,KeyError)):
        a.audit_arm(root,initial,cfg,meta,va,20)


def test_independent_plan_replay_detects_rehashed_plan_tamper(tmp_path):
    from fibroid.paired_continuation import json_sha
    root,va,meta,initial,cfg=completed(tmp_path)
    path=root/'streams/epoch_01.json';rows=json.loads(path.read_text())
    rows[0]['plan'][0]['z']=1-rows[0]['plan'][0]['z']
    rows[0]['plan_sha256']=json_sha(rows[0]['plan']);atomic_write_json(path,rows)
    history=json.loads((root/'history.json').read_text());history[0]['stream_sha256']=json_sha(rows)
    atomic_write_json(root/'history.json',history)
    with pytest.raises(AssertionError,match='Independent native patch replay'):
        a.audit_arm(root,initial,cfg,meta,va,20)

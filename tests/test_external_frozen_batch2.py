import numpy as np
import pytest
from campaigns.elva_20261127.external_frozen_batch2 import preprocess, select_cases

def row(pid,h,i=1,mod='T2WI',size=(256,256)):
    return dict(patient=pid,sha256=h,index=i,modality=mod,size=size)

def test_excludes_previous_and_duplicate_images_before_selection():
    inv={'images':[row('001','old'),row('002','old'),row('003','x'),row('004','x'),row('005','y')]}
    old={'patient_ids':['001'],'rows':[{'source_sha256':'old'}]}
    got=select_cases(inv,old,2)
    assert [r['patient'] for r in got]==['003','005']

def test_excludes_within_case_duplicates_bad_geometry_wrong_modality():
    inv={'images':[row('001','a',1),row('001','a',2),row('002','b',1),row('002','c',2,size=(300,300)),row('003','d',mod='CE'),row('004','e')]}
    assert select_cases(inv,{'patient_ids':[],'rows':[]},1)[0]['patient']=='004'

def test_selection_is_order_independent_and_fails_insufficient():
    rows=[row('003','c'),row('001','a'),row('002','b')]
    old={'patient_ids':[],'rows':[]}
    assert select_cases({'images':rows},old,2)==select_cases({'images':rows[::-1]},old,2)
    with pytest.raises(ValueError): select_cases({'images':rows},old,4)

def test_preprocess_dtype_and_shape_and_finite():
    a=np.random.default_rng(1).normal(size=(3,180,240))
    b=preprocess(a)
    assert b.shape==(3,1,256,256) and str(b.dtype)=='torch.float32'
    assert np.isfinite(b.numpy()).all()

@pytest.mark.parametrize('a',[np.zeros((3,20,20)),np.full((3,20,20),np.nan),np.ones((20,20))])
def test_preprocess_rejects_bad_input(a):
    with pytest.raises(ValueError):preprocess(a)

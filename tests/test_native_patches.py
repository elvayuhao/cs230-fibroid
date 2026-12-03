import inspect
import numpy as np
import pytest
import torch
from campaigns.elva_20261127 import native_patches as n


def sample():
    image = np.arange(9*11*2,dtype=np.float32).reshape(9,11,2)
    labels = np.zeros_like(image,dtype=np.uint8);labels[3:6,4:7,0]=3
    case=n.normalize_native(image,labels,(.5,.6,4));case['id']='TRAIN'
    return case


def test_native_detail_and_geometry():
    case=sample()
    assert case['image'].shape==(2,11,9) and int((case['labels']==3).sum())==9
    assert case['voxel_ml']==pytest.approx(.0012)
    x=case['image'][:,None]
    assert torch.equal(x,n.detail_view(x,'native_detail'))
    assert n.detail_view(x,'reduced_detail').shape==x.shape
    assert not torch.equal(x,n.detail_view(x,'reduced_detail'))


@pytest.mark.parametrize('fault',['shape','label','nan','spacing'])
def test_invalid_native_fails(fault):
    im=np.ones((4,4,2));mask=np.zeros_like(im);spacing=(1,1,1)
    if fault=='shape':mask=mask[:2]
    if fault=='label':mask[0,0,0]=3.5
    if fault=='nan':im[0,0,0]=np.nan
    if fault=='spacing':spacing=(0,1,1)
    with pytest.raises(ValueError):n.normalize_native(im,mask,spacing)


def test_patient_gate_before_io(tmp_path):
    with pytest.raises(ValueError,match='allowlist'):n.raw_pair(tmp_path,'TEST',{'TRAIN'})
    with pytest.raises(ValueError):n.raw_pair(tmp_path,'../TRAIN',{'../TRAIN'})


def test_patch_pair_and_padding():
    c=sample();r={'patient':'TRAIN','z':0,'y':0,'x':0,'size':16}
    x,y=n.crop_patch(c,r)
    assert x.shape==y.shape==(1,16,16) and y.sum()==9
    assert not y[:,11:].any() and not y[:,:,9:].any()
    original=y.clone()
    n.detail_view(x[None],'reduced_detail')
    assert torch.equal(original,y)
    with pytest.raises(ValueError):n.crop_patch(c,{**r,'patient':'TEST'})
    with pytest.raises(ValueError):n.crop_patch(c,{**r,'z':-1})


def test_patch_stream_deterministic_and_shared():
    cases=[{'id':'TRAIN','shape':(2,512,512),'positive_centers':{0:[(10,20),(400,400)]}}]
    a=n.plan_training_patches(cases,seed=0,epoch=1,steps=4,batch_size=16)
    b=n.plan_training_patches(cases,seed=0,epoch=1,steps=4,batch_size=16)
    c=n.plan_training_patches(cases,seed=0,epoch=2,steps=4,batch_size=16)
    assert a==b and a!=c and len(a)==64
    assert {r['patient'] for r in a}=={'TRAIN'}
    assert 0<sum(r['positive_center'] for r in a)<64
    assert all(0<=r['y']<=256 and 0<=r['x']<=256 for r in a)


class Identity(torch.nn.Module):
    def forward(self,x):return x


@pytest.mark.parametrize('shape',[(1,7,11),(2,16,16),(2,23,29)])
def test_sliding_full_coverage_and_no_gt(shape):
    x=torch.linspace(-2,2,int(np.prod(shape))).reshape(shape)
    out=n.sliding_predict(Identity(),x,'native_detail',size=16,stride=8,batch_size=3)
    np.testing.assert_allclose(out,x.sigmoid().numpy(),rtol=1e-6,atol=1e-7)
    assert 'labels' not in inspect.signature(n.sliding_predict).parameters
    assert 'targets' not in inspect.signature(n.sliding_predict).parameters


@pytest.mark.parametrize('size,stride',[(0,1),(8,9),(8,0)])
def test_gaps_rejected(size,stride):
    with pytest.raises(ValueError):n.axis_starts(19,size,stride)


def test_nested_subsets_no_leakage():
    split={'train':[f'T{i:03}' for i in range(204)],'validation':[f'V{i}' for i in range(36)],
           'test_not_loaded':[f'E{i}' for i in range(60)]}
    a=n.nested_training_subsets(split);b=n.nested_training_subsets(split)
    assert a==b and [len(v) for v in a['subsets'].values()]==[21,51,102,204]
    prev=set()
    for ids in a['subsets'].values():
        assert prev<=set(ids)<=set(split['train']);prev=set(ids)
    assert 'no UMD-trained W0' in a['initialization']


def test_real_optimizer_through_each_detail_arm():
    x=torch.randn(2,1,16,16);y=(torch.rand_like(x)>.7).float()
    torch.manual_seed(4);base=torch.nn.Conv2d(1,1,3,padding=1).state_dict()
    for arm in n.ARMS:
        m=torch.nn.Conv2d(1,1,3,padding=1);m.load_state_dict(base)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(m(n.detail_view(x,arm)),y)
        loss.backward();opt.step()
        assert torch.isfinite(loss) and not torch.equal(m.weight,base['weight'])

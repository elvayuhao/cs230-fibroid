import copy
import json
import random
import numpy as np
import pytest
import torch
from campaigns.elva_20261127 import native_runner as r
from campaigns.elva_20261127 import native_training_core as c
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from fibroid.model import UNet
from fibroid.frozen_bn import FrozenBNRunningStats


class Sink:
    def __init__(self,out,cfg):pass
    def log(self,row):torch.rand(4);np.random.random(4);random.random()
    def finish(self,*args):torch.rand(4);random.random()
    def fail(self):pass


def fixture():
    torch.manual_seed(45)
    def case(pid):
        im=torch.randn(2,23,29);lab=torch.zeros(2,23,29,dtype=torch.uint8)
        lab[:,5:12,8:15]=3
        return {'id':pid,'image':im,'labels':lab,'myoma':lab==3,'voxel_ml':.001}
    train={'TRAIN':case('TRAIN')};val={'VAL':case('VAL')}
    metadata=[{'id':'TRAIN','shape':[2,23,29],
               'positive_centers':{z:np.argwhere(train['TRAIN']['labels'][z].numpy()==3) for z in range(2)}}]
    torch.manual_seed(0);initial=copy.deepcopy(UNet(1,channels=(2,4)).state_dict())
    cfg={'execution':r.EXECUTION,'arm':'reduced_detail','train_ids':['TRAIN'],
         'validation_ids':['VAL'],'test_not_loaded':['TEST'],'seed':0,'epochs':2,
         'steps_per_epoch':2,'batch_size':2,'patch_size':16,'stride':8,'model_channels':[2,4],
         'threshold':.5,'small_voxel_cutoff_training_only':20,
         'initialization':'raw_w0','initialization_sha256':parameter_digest(initial),
         'frozen_bn_running_stats':True,'bn_affine_trainable':True,'lr':1e-4,'weight_decay':1e-4}
    return train,val,metadata,initial,cfg


def test_real_two_arm_training_best_final_views_and_resume(tmp_path):
    tr,va,meta,initial,cfg=fixture()
    a=tmp_path/'a';b=tmp_path/'b'
    aa=r.train_arm(tr,va,meta,20,initial,a,cfg,sink_factory=Sink)
    native={**cfg,'arm':'native_detail'}
    bb=r.train_arm(tr,va,meta,20,initial,b,native,reference=a,sink_factory=Sink)
    assert aa['completed_epochs']==bb['completed_epochs']==2
    assert aa['initialization_sha256']==bb['initialization_sha256']
    assert parameter_digest(initial)==cfg['initialization_sha256']
    for folder,config in [(a,cfg),(b,native)]:
        assert not (folder/'FAILED.json').exists()
        for phase in ('best','final'):
            q=json.loads((folder/f'qualitative_{phase}.json').read_text())
            assert q['n_slices']==2 and 'source MRI' in q['panel_order'][0]
            assert all((folder/item['image']).exists() for item in q['rows'])
            assert np.load(folder/f'qualitative/{phase}/VAL.npz')['probability'].shape==(2,23,29)
        model=UNet(1,channels=(2,4));model.load_state_dict(initial);bn=FrozenBNRunningStats(model)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
        ck=c.restore_checkpoint(folder/'last.pt',model,opt,bn,config)
        assert ck['epoch']==2 and all(int(x['step'])==4 for x in opt.state.values())
        bn.assert_unchanged(model)
        assert json.loads((folder/'final_metrics.json').read_text())['phase']=='final'
    for epoch in (1,2):
        left=json.loads((a/'streams'/f'epoch_{epoch:02d}.json').read_text())
        right=json.loads((b/'streams'/f'epoch_{epoch:02d}.json').read_text())
        for l,rr in zip(left,right):c.assert_pair(l,rr)
    av=np.load(a/'model_input_views/VAL.npz');bv=np.load(b/'model_input_views/VAL.npz')
    np.testing.assert_array_equal(av['native_tile'],bv['native_tile'])
    assert not np.array_equal(av['native_tile'],av['model_input_tile'])
    np.testing.assert_array_equal(bv['native_tile'],bv['model_input_tile'])
    assert parameter_digest(torch.load(a/'last.pt',weights_only=False)['model'])!=parameter_digest(initial)


@pytest.mark.parametrize('fault',['test','initial','threshold','bn','reference','bad_reference'])
def test_pretraining_gates(tmp_path,fault):
    tr,va,meta,initial,cfg=fixture();reference=None
    if fault=='test':cfg['test_not_loaded']=['TRAIN']
    if fault=='initial':cfg['initialization_sha256']='wrong'
    if fault=='threshold':cfg['threshold']=.4
    if fault=='bn':cfg['frozen_bn_running_stats']=False
    if fault=='reference':cfg['arm']='native_detail'
    if fault=='bad_reference':
        reference=tmp_path/'a'
        r.train_arm(tr,va,meta,20,initial,reference,cfg,sink_factory=Sink)
        cfg={**cfg,'arm':'native_detail','lr':1e-3}
    with pytest.raises(ValueError):
        r.train_arm(tr,va,meta,20,initial,tmp_path/'bad',cfg,reference=reference,sink_factory=Sink)
    assert not (tmp_path/'bad').exists()


def test_epoch_zero_eligible_and_logging_rng_isolated(tmp_path):
    tr,va,meta,initial,cfg=fixture();cfg['lr']=0.
    class Quiet(Sink):
        def log(self,row):pass
        def finish(self,*args):pass
    noisy=r.train_arm(tr,va,meta,20,initial,tmp_path/'noisy',cfg,sink_factory=Sink)
    quiet=r.train_arm(tr,va,meta,20,initial,tmp_path/'quiet',cfg,sink_factory=Quiet)
    assert noisy['best_epoch']==quiet['best_epoch']==0
    for folder in ('noisy','quiet'):
        ck=torch.load(tmp_path/folder/'best.pt',weights_only=False)
        assert ck['epoch']==0 and not ck['optimizer']['state']
        assert parameter_digest(ck['model'])==cfg['initialization_sha256']
    a=torch.load(tmp_path/'noisy/last.pt',weights_only=False)
    b=torch.load(tmp_path/'quiet/last.pt',weights_only=False)
    assert parameter_digest(a['model'])==parameter_digest(b['model'])
    assert torch.equal(a['rng']['torch'],b['rng']['torch'])
    assert a['rng']['python']==b['rng']['python']


def test_logging_failure_preserved_and_no_reuse(tmp_path):
    tr,va,meta,initial,cfg=fixture()
    class Fails(Sink):
        def log(self,row):raise RuntimeError('logging unavailable')
    with pytest.raises(RuntimeError,match='logging unavailable'):
        r.train_arm(tr,va,meta,20,initial,tmp_path/'failed',cfg,sink_factory=Fails)
    ck=torch.load(tmp_path/'failed/best.pt',weights_only=False)
    assert ck['epoch']==0 and not ck['optimizer']['state']
    assert not (tmp_path/'failed/COMPLETE.json').exists()
    assert json.loads((tmp_path/'failed/FAILED.json').read_text())['history_epochs']==0
    with pytest.raises(RuntimeError,match='overwrite'):
        r.train_arm(tr,va,meta,20,initial,tmp_path/'failed',cfg,sink_factory=Sink)


def test_qualitative_probe_selection_is_annotation_independent(tmp_path):
    _,va,_,_,cfg=fixture()
    (tmp_path/'a').mkdir();(tmp_path/'b').mkdir()
    r.export_views(tmp_path/'a',va,cfg)
    va['VAL']['labels'].zero_()
    r.export_views(tmp_path/'b',va,cfg)
    assert json.loads((tmp_path/'a/model_input_views.json').read_text())==json.loads((tmp_path/'b/model_input_views.json').read_text())
    a=np.load(tmp_path/'a/model_input_views/VAL.npz');b=np.load(tmp_path/'b/model_input_views/VAL.npz')
    np.testing.assert_array_equal(a['model_input_tile'],b['model_input_tile'])

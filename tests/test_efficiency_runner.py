import copy
import json
import numpy as np
import pytest
import torch
from campaigns.elva_20261127 import efficiency_runner as e


class Sink:
    def __init__(self,out,cfg):pass
    def log(self,row):
        # Logging is deliberately allowed to consume RNG; loop must isolate it.
        torch.rand(8);np.random.random(8)
    def finish(self,*args):pass
    def fail(self):pass


def fixture():
    torch.manual_seed(91)
    def case(pid):
        image=torch.randn(2,16,16);labels=torch.zeros(2,16,16,dtype=torch.uint8)
        labels[:,5:10,6:11]=3
        return {'id':pid,'image':image,'labels':labels,'myoma':labels==3,'voxel_ml':.01}
    tr=[case('train')];va=[case('val')]
    torch.manual_seed(0);initial=copy.deepcopy(e.UNet(1,channels=(2,4)).state_dict())
    cfg={'train_ids':['train'],'validation_ids':['val'],'test_not_loaded':['test'],
         'unused_training_ids':['unused'],'pretrained':False,'initialization':'random',
         'initialization_sha256':e.parameter_digest(initial),'seed':0,'model_channels':[2,4],
         'lr':1e-3,'weight_decay':1e-4,'epochs':2,'batch_size':2,'steps_per_epoch':2}
    return tr,va,initial,cfg


def test_actual_training_bn_export_and_resume(tmp_path):
    tr,va,init,cfg=fixture();out=tmp_path/'arm'
    result=e.train_arm(tr,va,init,out,cfg,sink_factory=Sink)
    assert result['completed_epochs']==2 and result['test_pixels_loaded']==0
    assert (out/'qualitative/final/val.npz').is_file()
    assert len(json.loads((out/'qualitative_best.json').read_text())['rows'])==2
    last=torch.load(out/'last.pt',weights_only=False)
    assert last['model']['encoders.0.1.num_batches_tracked']==4
    assert not torch.equal(last['model']['encoders.0.1.running_mean'],init['encoders.0.1.running_mean'])
    assert e.parameter_digest(init)==cfg['initialization_sha256']
    m=e.UNet(1,channels=(2,4));opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    ck=e.restore_checkpoint(out/'last.pt',m,opt,cfg)
    assert ck['next_epoch']==3 and e.parameter_digest(m.state_dict())==e.parameter_digest(last['model'])
    for key,value in last['optimizer']['state'].items():
        for k,v in value.items():assert torch.equal(opt.state_dict()['state'][key][k],v)
    with pytest.raises(RuntimeError):e.train_arm(tr,va,init,out,cfg,sink_factory=Sink)


@pytest.mark.parametrize('fault',['pretrained','unused','validation','init'])
def test_leakage_and_init_fails_before_output(tmp_path,fault):
    tr,va,init,cfg=fixture()
    if fault=='pretrained':cfg['pretrained']=True
    elif fault=='unused':cfg['unused_training_ids']=['train']
    elif fault=='validation':cfg['validation_ids']=['train']
    elif fault=='init':cfg['initialization_sha256']='wrong'
    with pytest.raises(RuntimeError):e.train_arm(tr,va,init,tmp_path/'arm',cfg,sink_factory=Sink)
    assert not (tmp_path/'arm').exists()


def test_eval_bn_guard_does_not_freeze_training():
    m=e.UNet(1,channels=(2,4));m.train()
    guard=e.EvalGuard(m)
    with pytest.raises(RuntimeError):guard.enforce(m)
    m(torch.randn(2,1,16,16));m.eval()
    with pytest.raises(RuntimeError):guard.assert_unchanged(m)
    guard=e.EvalGuard(m);guard.enforce(m);m(torch.randn(2,1,16,16));guard.assert_unchanged(m)


def test_identical_initialization_and_logging_rng_isolation(tmp_path):
    tr,va,init,cfg=fixture()
    class Quiet(Sink):
        def log(self,row):pass
    e.train_arm(tr,va,init,tmp_path/'a',cfg,sink_factory=Sink)
    e.train_arm(tr,va,init,tmp_path/'b',cfg,sink_factory=Quiet)
    a=torch.load(tmp_path/'a/last.pt',weights_only=False)
    b=torch.load(tmp_path/'b/last.pt',weights_only=False)
    assert e.parameter_digest(a['model'])==e.parameter_digest(b['model'])
    for epoch in (1,2):
        assert json.loads((tmp_path/f'a/streams/epoch_{epoch:02d}.json').read_text())==json.loads((tmp_path/f'b/streams/epoch_{epoch:02d}.json').read_text())

import copy
import pytest
import torch
from campaigns.elva_20261127 import inspect_native_completion as q


@pytest.fixture
def case(monkeypatch):
    initial={'conv.weight':torch.ones(2,2),'bn.weight':torch.ones(2),
             'bn.running_mean':torch.zeros(2),'bn.running_var':torch.ones(2),
             'bn.num_batches_tracked':torch.tensor(4)}
    digest=q.parameter_digest(initial);monkeypatch.setattr(q.gate,'W0',digest)
    model={k:v.clone() for k,v in initial.items()};model['conv.weight']*=1.1
    cfg={'initialization_sha256':digest,'lr':1e-4,'weight_decay':1e-4}
    states={i:{'step':torch.tensor(3492.),'exp_avg':torch.zeros(2),'exp_avg_sq':torch.ones(2)} for i in range(2)}
    ck={'config':cfg,'epoch':12,'next_epoch':13,'initialization_sha256':digest,'model':model,
        'frozen_bn':{k:v.clone() for k,v in initial.items() if 'running_' in k or 'num_batches' in k},
        'data_stream':{'next_epoch':13,'sha256':'stream'},'rng':{'torch':0,'numpy':0,'python':0},
        'optimizer':{'state':states,'param_groups':[{'params':[0,1],'lr':1e-4,'weight_decay':1e-4,'betas':(.9,.999),'eps':1e-8,'amsgrad':False}]}}
    expected={'epoch':12,'checkpoint_model_sha256':q.parameter_digest(model)}
    return ck,initial,cfg,{},[{'stream_sha256':'stream'}]*12,expected


def test_complete_actual_tensor_checks(case):
    assert q.inspect_tensor_checkpoint(*case)['optimizer_updates']==3492


@pytest.mark.parametrize('drift',['epoch','w0','bn','nonfinite','state_count','step','hyperparameter','stream','modelhash','rng'])
def test_checkpoint_corruption_rejected(case,drift):
    ck,initial,cfg,done,hist,expected=case
    if drift=='epoch':ck['epoch']=11
    if drift=='w0':ck['initialization_sha256']='wrong'
    if drift=='bn':ck['model']['bn.running_mean'][0]=2
    if drift=='nonfinite':ck['model']['conv.weight'][0,0]=float('nan')
    if drift=='state_count':ck['optimizer']['state'].pop(1)
    if drift=='step':ck['optimizer']['state'][0]['step']=torch.tensor(3491)
    if drift=='hyperparameter':ck['optimizer']['param_groups'][0]['betas']=(.8,.999)
    if drift=='stream':ck['data_stream']['sha256']='wrong'
    if drift=='modelhash':expected['checkpoint_model_sha256']='wrong'
    if drift=='rng':ck['rng'].pop('torch')
    with pytest.raises(ValueError):q.inspect_tensor_checkpoint(*case)

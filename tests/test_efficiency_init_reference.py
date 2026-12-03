import copy
import pytest
import torch
from campaigns.elva_20261127.efficiency_init_reference import validate_reference
from campaigns.elva_20261127.efficiency_runner import parameter_digest


def fixture():
    model={'weight':torch.tensor([.1,.2])};sha=parameter_digest(model)
    init={'model':model,'seed':0,'pretrained':False,'sha256':sha}
    review={'training_source_sha256':'a'*64,'runner_files':{'efficiency_runner.py':'b'*64}}
    launch={'app_id':'ap-test','function_call_id':'fc-test'}
    proof={'status':'fresh_cpu_reference_verified','command_exit_code':0,'app_id':'ap-test',
        'function_call_id':'fc-test','container_id':'ta-test','reference':{
        'check':'fresh_random_initialization_reference_no_data_no_optimizer','seed':0,
        'cuda_initialized':False,'source_sha256':'a'*64,'runner_sha256':'b'*64,
        'environment':{'machine':'x86_64','torch':'2.5.1+cu124'},'model_sha256':sha}}
    return init,proof,review,launch


def test_exact_reference_passes():
    a,p,r,l=fixture();assert validate_reference(a,p,r,l)==a['sha256']


@pytest.mark.parametrize('fault',['weight','hash','pretrained','seed','app','call','source','runner','cuda','environment','failed'])
def test_reference_drift_fails(fault):
    a,p,r,l=fixture()
    if fault=='weight':a['model']['weight'][0]+=.000001
    elif fault=='hash':p['reference']['model_sha256']='c'*64
    elif fault=='pretrained':a['pretrained']=True
    elif fault=='seed':p['reference']['seed']=1
    elif fault=='app':p['app_id']='ap-other'
    elif fault=='call':p['function_call_id']='fc-other'
    elif fault=='source':p['reference']['source_sha256']='c'*64
    elif fault=='runner':p['reference']['runner_sha256']='c'*64
    elif fault=='cuda':p['reference']['cuda_initialized']=True
    elif fault=='environment':p['reference']['environment']['machine']='arm64'
    else:p['command_exit_code']=1
    with pytest.raises(AssertionError):validate_reference(a,p,r,l)

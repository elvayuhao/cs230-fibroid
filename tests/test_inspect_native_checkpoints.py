"""Actual tiny CPU optimizer states and bounded synthetic retrieval; no cloud."""
import copy
from pathlib import Path
import pytest
import torch
from fibroid.model import UNet
from fibroid.frozen_bn import is_bn_running_buffer_name
from campaigns.elva_20261127 import inspect_native_checkpoints as n
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from test_native_result_gate import fixture


def state_fixture():
    model = UNet(1, channels=(2,4)); model.eval()
    initial = copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    model(torch.randn(2,1,16,16)).square().mean().backward(); opt.step()
    cfg = {'initialization_sha256': parameter_digest(initial), 'lr':1e-4,
           'weight_decay':1e-4, 'steps_per_epoch':1}
    hist = [{'stream_sha256': 'd'*64}]
    ck = {'model':copy.deepcopy(model.state_dict()), 'optimizer':opt.state_dict(),
          'config':cfg, 'epoch':1, 'next_epoch':2, 'best_epoch':1,
          'initialization_sha256':parameter_digest(initial),
          'frozen_bn':{k:v for k,v in initial.items() if is_bn_running_buffer_name(k)},
          'data_stream':{'next_epoch':2,'sha256':'d'*64},
          'rng':{'torch':torch.get_rng_state(),'numpy':None,'python':None}}
    expected = {'epoch':1,'checkpoint_model_sha256':parameter_digest(ck['model'])}
    return ck, initial, cfg, {'best_epoch':1}, hist, expected


def test_actual_cpu_checkpoint_inspection_has_no_parameter_updates():
    args = state_fixture(); before = parameter_digest(args[0]['model'])
    result = n.inspect_state(*args)
    assert result == {'model_sha256':before,'epoch':1}
    assert parameter_digest(args[0]['model']) == before


@pytest.mark.parametrize('fault', ['epoch','config','w0','schema','nan','digest','bn',
    'buffer_inventory','stream','rng','param_duplicate','lr','optimizer_missing','step','moment','best'])
def test_actual_checkpoint_rejects_mismatches(fault):
    ck, ini, cfg, done, hist, exp = state_fixture()
    ck['config'] = copy.deepcopy(cfg)
    first = next(iter(ck['optimizer']['state']))
    weight = next(k for k in ck['model'] if k.endswith('weight'))
    if fault=='epoch': ck['epoch']=0
    elif fault=='config': ck['config']['lr']=.5
    elif fault=='w0': ck['initialization_sha256']='x'
    elif fault=='schema': ck['model'].pop(weight)
    elif fault=='nan': ck['model'][weight].flatten()[0]=float('nan')
    elif fault=='digest': exp['checkpoint_model_sha256']='x'
    elif fault=='bn':
        key=next(k for k in ck['frozen_bn'] if 'running_mean' in k)
        ck['model'][key].add_(1)
        exp['checkpoint_model_sha256']=parameter_digest(ck['model'])
    elif fault=='buffer_inventory': ck['frozen_bn']={}
    elif fault=='stream': ck['data_stream']['sha256']='x'
    elif fault=='rng': ck['rng'].pop('python')
    elif fault=='param_duplicate': ck['optimizer']['param_groups'][0]['params'][0]=1
    elif fault=='lr': ck['optimizer']['param_groups'][0]['lr']=.5
    elif fault=='optimizer_missing': ck['optimizer']['state'].pop(first)
    elif fault=='step': ck['optimizer']['state'][first]['step']=torch.tensor(2.)
    elif fault=='moment': ck['optimizer']['state'][first]['exp_avg']=torch.zeros(1)
    elif fault=='best': ck['best_epoch']=2
    with pytest.raises((ValueError,KeyError)):n.inspect_state(ck,ini,cfg,done,hist,exp)


def test_epoch_zero_w0_remains_eligible():
    ck, ini, cfg, done, hist, exp = state_fixture()
    ck.update(model=ini, epoch=0, next_epoch=1, best_epoch=0,
              data_stream={'next_epoch':1,'sha256':n.g.json_sha([])})
    ck['optimizer']['state']={}; exp={'epoch':0,'checkpoint_model_sha256':parameter_digest(ini)}
    assert n.inspect_state(ck,ini,cfg,done,hist,exp)['epoch']==0


def test_plan_existing_four_files_no_acceptance(tmp_path):
    root,a,app,ledger,inv=fixture(tmp_path)
    plan=n.plan(tmp_path,app,ledger,inv,n.BUFFER+1024)
    assert plan['missing_bytes']==0 and len(plan['rows'])==4
    assert not (root/'supervisor_acceptance.json').exists()


@pytest.mark.parametrize('fault',['active','reservation','oversize','space','changed_existing','path'])
def test_plan_rejects_unsafe_retrieval(tmp_path,fault):
    root,a,app,ledger,inv=fixture(tmp_path);free=n.BUFFER+1024
    if fault=='active':app['state']='ephemeral (detached)'
    elif fault=='reservation':ledger['reservations'][0]['open']=True
    elif fault=='oversize':inv[n.KEYS[0]]=n.SINGLE+1
    elif fault=='space':free=n.BUFFER-1
    elif fault=='changed_existing':(root/'results'/n.KEYS[0]).write_bytes(b'changed')
    elif fault=='path':
        with pytest.raises(ValueError):n.target(root,'../other.pt')
        return
    with pytest.raises((ValueError,RuntimeError)):n.plan(tmp_path,app,ledger,inv,free)


def test_fetch_checks_hash_and_never_overwrites(tmp_path):
    root,a,app,ledger,inv=fixture(tmp_path)
    # Synthetic copies moved aside, not deleted; simulate absent local cache.
    bytes_by_path={}
    for key in n.KEYS:
        p=root/'results'/key;bytes_by_path[key]=p.read_bytes();p.rename(p.with_suffix('.fixture'))
    plan=n.plan(tmp_path,app,ledger,inv,n.BUFFER+1024)
    class Volume:
        def read_file(self,path):
            key=path.removeprefix(n.PREFIX+'results/')
            assert key in n.KEYS
            yield bytes_by_path[key]
    result=n.fetch(tmp_path,plan,Volume(),disk_free=lambda:n.BUFFER+1024)
    assert result['downloaded_checkpoints']==4
    with pytest.raises(ValueError,match='overwrite'):n.fetch(tmp_path,plan,Volume(),disk_free=lambda:n.BUFFER+1024)
    assert not (root/'supervisor_acceptance.json').exists()


def test_bad_download_retains_partial_not_checkpoint(tmp_path):
    root,a,app,ledger,inv=fixture(tmp_path)
    p=root/'results'/n.KEYS[0];p.rename(p.with_suffix('.fixture'))
    plan=n.plan(tmp_path,app,ledger,inv,n.BUFFER+1024)
    class Bad:
        def read_file(self,path):yield b'wrong'
    with pytest.raises(ValueError,match='bytes mismatch'):
        n.fetch(tmp_path,plan,Bad(),disk_free=lambda:n.BUFFER+1024)
    assert not p.exists() and p.with_suffix('.pt.download.partial').read_bytes()==b'wrong'

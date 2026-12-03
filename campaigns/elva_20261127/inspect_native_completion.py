"""Bounded four-checkpoint final inspection; never writes supervisor acceptance."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from campaigns.elva_20261127 import native_result_gate as gate
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from fibroid.frozen_bn import is_bn_running_buffer_name
from fibroid.paired_continuation import source_digest

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent/'run_outputs'
ROOT = OUT/'remote/native_detail_v1'
PREFIX = '/elva_campaign_20261127/native_detail_v1/'
W0 = REPO/'campaigns/elva_20261116/run_outputs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'


def inspect_tensor_checkpoint(ck, initial, cfg, done, history, expected):
    require = gate.require
    require(ck['config']==cfg and ck['epoch']==expected['epoch'] and ck['next_epoch']==ck['epoch']+1,'Checkpoint config/epoch')
    require(ck['initialization_sha256']==cfg['initialization_sha256']==parameter_digest(initial)==gate.W0,'Original W0 binding')
    require(set(ck['model'])==set(initial),'Checkpoint tensor inventory')
    buffers={k for k in initial if is_bn_running_buffer_name(k)}
    require(set(ck['frozen_bn'])==buffers,'BN inventory')
    for key,value in ck['model'].items():
        require(value.shape==initial[key].shape and value.dtype==initial[key].dtype and bool(torch.isfinite(value).all()),'Finite shape/dtype: '+key)
        if key in buffers:require(torch.equal(value,initial[key]) and torch.equal(ck['frozen_bn'][key],initial[key]),'BN running buffer changed')
    require(parameter_digest(ck['model'])==expected['checkpoint_model_sha256'],'Audited checkpoint tensor hash')
    require(any(not torch.equal(v,initial[k]) for k,v in ck['model'].items() if k not in buffers),'Trained weights unchanged')
    require(ck['data_stream']=={'next_epoch':ck['epoch']+1,'sha256':history[ck['epoch']-1]['stream_sha256']},'Actual stream cursor')
    require({'torch','numpy','python'}<=set(ck['rng']),'RNG state coverage')
    optimizer=ck['optimizer']; states=optimizer['state'];groups=optimizer['param_groups']
    require(len(states)==len(initial)-len(buffers)>0,'All parameter optimizer states')
    require(len(groups)==1 and set(groups[0]['params'])==set(states),'Optimizer parameter coverage')
    require(groups[0]['lr']==cfg['lr']==1e-4 and groups[0]['weight_decay']==cfg['weight_decay']==1e-4,'LR/weight decay')
    require(tuple(groups[0]['betas'])==(.9,.999) and groups[0]['eps']==1e-8 and not groups[0]['amsgrad'],'AdamW fixed settings')
    for state in states.values():
        require(set(state)=={'step','exp_avg','exp_avg_sq'},'AdamW state schema')
        require(int(state['step'])==ck['epoch']*291 and all(bool(torch.isfinite(v).all()) for v in state.values()),'Finite optimizer / exact updates')
    return {'epoch':ck['epoch'],'model_sha256':parameter_digest(ck['model']),
            'optimizer_updates':ck['epoch']*291,'parameter_states':len(states),'frozen_bn_buffers':len(buffers)}


def snapshots(volume):
    apps=json.loads(subprocess.run([str(REPO/'.conda-env/bin/modal'),'app','list','--env','main','--json'],cwd=REPO,check=True,capture_output=True,text=True,timeout=45).stdout)
    app=next(a for a in apps if a['app_id']==gate.read(OUT/'native_detail_v1_launch.json')['app_id'])
    ledger=json.loads(b''.join(volume.read_file('/elva_campaign_20261116/BUDGET_LEDGER_runtime.json')))
    audit_bytes=b''.join(volume.read_file(PREFIX+'NATIVE_AUDIT.json'))
    require=gate.require
    import hashlib
    require(len(audit_bytes)<20*1024**2 and hashlib.sha256(audit_bytes).hexdigest()==gate.sha(ROOT/'NATIVE_AUDIT.json'),'Remote final audit binding')
    inventory={}
    for entry in volume.listdir(PREFIX,recursive=True):
        path='/'+str(entry.path).lstrip('/')
        require(path.startswith(PREFIX) and Path(path).name!='FAILED.json','Own nonfailed output only')
        rel=path[len(PREFIX):]
        if rel.startswith('results/'):inventory[rel[len('results/'):]]=entry.size
    return app,ledger,inventory


def main():
    report=ROOT/'checkpoint_inspection.json'
    if report.exists():raise RuntimeError('Inspection report exists; no overwrite')
    review=gate.read(ROOT/'review.json')
    gate.require(source_digest()==review['training_source_sha256'],'Frozen training source')
    for path,digest in review['source_files'].items():gate.require(gate.sha(REPO/path)==digest,'Frozen production source')
    import modal
    volume=modal.Volume.from_name('umd-fibroid-elva-runs',environment_name='main')
    app,ledger,inventory=snapshots(volume)
    checked=gate.inspect(OUT,app,ledger,inventory)
    audit=gate.read(ROOT/'NATIVE_AUDIT.json')
    names=[a+'/'+f for a in gate.ARMS for f in ('best.pt','last.pt')]
    size=sum(inventory[n] for n in names)
    gate.require(size<=256*1024**2 and shutil.disk_usage(OUT).free-size>=5*1024**3,'Bounded four-checkpoint plan')
    print(json.dumps({'plan_bytes':size,'checkpoints':4,'no_arrays_or_raw':True}),flush=True)
    for name in names:
        path=ROOT/'results'/name
        gate.require(path.resolve().is_relative_to(ROOT.resolve()) and not path.is_symlink(),'Own checkpoint path')
        if path.exists():
            gate.require(gate.sha(path)==audit['artifact_inventory'][name],'Retain changed checkpoint, do not overwrite');continue
        partial=path.with_suffix('.pt.download.partial')
        count=0
        with partial.open('xb') as handle:
            for chunk in volume.read_file(PREFIX+'results/'+name):
                count+=len(chunk)
                gate.require(count<=inventory[name] and shutil.disk_usage(OUT).free-len(chunk)>=5*1024**3,'Checkpoint download bound')
                handle.write(chunk)
        gate.require(count==inventory[name] and gate.sha(partial)==audit['artifact_inventory'][name],'Actual checkpoint file hash')
        os.link(partial,path);partial.unlink()
    gate.require(gate.sha(W0)==gate.W0_FILE,'Original W0 file hash')
    torch.set_num_threads(4)
    initial=torch.load(W0,map_location='cpu',weights_only=False)['model']
    bindings={};details={}
    for item in audit['results']:
        arm=item['arm'];cfg=gate.read(ROOT/'results'/arm/'config.json');hist=gate.read(ROOT/'results'/arm/'history.json')
        for phase,filename in [('best','best.pt'),('final','last.pt')]:
            name=arm+'/'+filename;path=ROOT/'results'/name
            ck=torch.load(path,map_location='cpu',weights_only=False)
            details[name]=inspect_tensor_checkpoint(ck,initial,cfg,item['complete'],hist,item['results'][phase])
            bindings[name]={'file_sha256':gate.sha(path),'model_sha256':details[name]['model_sha256'],'epoch':details[name]['epoch']}
    result={**checked,'status':'completed_metadata_and_actual_checkpoints_verified_not_acceptance',
            'checkpoint_bindings':bindings,'actual_inspection':details,'app':app,
            'ledger_spent':ledger['estimated_spent_usd'],'ledger_reserved':ledger['reserved_usd'],
            'inspection_source_sha256':gate.sha(__file__)}
    with report.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__':main()

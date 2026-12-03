"""Unlaunched native-artifact checks, separate from optimization implementation.

No acceptance marker is written by these helpers. A reviewed production wrapper
must bind raw/cache/source/W0 hashes, resource limits, complete two-arm identity,
and this auditor before it can certify an actual cloud pilot.
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from campaigns.elva_20261127 import native_patches as n
from fibroid.paired_augmentation import tensor_digest
from campaigns.elva_20261127.native_training_core import SHARED_KEYS
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from campaigns.elva_20261127.audit_pilot import check, read, check_aggregate
from fibroid.paired_continuation import json_sha
from fibroid.validation_report import patient_record
from fibroid.frozen_bn import is_bn_running_buffer_name


def replay_plan(metadata,cfg,epoch):
    """Independent NumPy sampling replay, not the training planner function."""
    rng=np.random.default_rng(cfg['seed']*100000+epoch);rows=[]
    for _ in range(cfg['steps_per_epoch']*cfg['batch_size']):
        patient=metadata[int(rng.integers(0,len(metadata)))];shape=patient['shape']
        positive=bool(rng.random()<.5 and len(patient['positive_centers'])>0)
        if positive:
            z=int(rng.choice(sorted(patient['positive_centers'])))
            candidates=patient['positive_centers'][z]
            cy,cx=candidates[int(rng.integers(0,len(candidates)))]
        else:
            z=int(rng.integers(0,shape[0]));cy=int(rng.integers(0,shape[1]));cx=int(rng.integers(0,shape[2]))
        size=cfg['patch_size']
        y=max(0,min(int(cy)-size//2,max(shape[1]-size,0)))
        x=max(0,min(int(cx)-size//2,max(shape[2]-size,0)))
        rows.append({'patient':patient['id'],'z':z,'y':y,'x':x,'positive_center':positive,'size':size})
    return rows


def audit_streams(folder,cfg,metadata,reference=None):
    histories=read(folder/'history.json')
    check([r['epoch'] for r in histories]==list(range(1,cfg['epochs']+1)),'Native completed epochs')
    for epoch,h in enumerate(histories,1):
        rows=read(folder/'streams'/f'epoch_{epoch:02d}.json')
        check(len(rows)==h['steps']==cfg['steps_per_epoch'],'Native actual update count')
        check(h['stream_sha256']==json_sha(rows),'Native actual stream hash')
        check(all(np.isfinite(v) for v in h.values() if isinstance(v,(int,float))),'Finite native history')
        replay=replay_plan(metadata,cfg,epoch)
        other=None if reference is None else read(Path(reference)/'streams'/f'epoch_{epoch:02d}.json')
        if other is not None:check(len(other)==len(rows),'Complete native reference stream')
        for step,row in enumerate(rows):
            plan=replay[step*cfg['batch_size']:(step+1)*cfg['batch_size']]
            check(row['epoch']==epoch and row['step']==step and row['plan']==plan,'Independent native patch replay')
            check(row['plan_sha256']==json_sha(plan),'Patch plan fingerprint')
            check(row['augmentation_seed']==cfg['seed']*1000000+epoch*10000+step,'Native augmentation key')
            check(row['detail_arm']==cfg['arm'],'Native view identity')
            if other is not None:
                for key in SHARED_KEYS:check(row[key]==other[step][key],'Native matched '+key)
    return histories


def audit_checkpoint(folder,phase,initial,cfg,complete):
    ck=torch.load(folder/('best.pt' if phase=='best' else 'last.pt'),map_location='cpu',weights_only=False)
    epoch=complete['best_epoch'] if phase=='best' else cfg['epochs']
    check(ck['epoch']==epoch and ck['next_epoch']==epoch+1 and ck['config']==cfg,'Native checkpoint provenance')
    check(ck['initialization_sha256']==parameter_digest(initial)==cfg['initialization_sha256'],'Native identical W0')
    check(set(ck['model'])==set(initial),'Native checkpoint model inventory')
    for key,value in ck['model'].items():
        check(value.shape==initial[key].shape and value.dtype==initial[key].dtype,'Native tensor shape/dtype')
        check(bool(torch.isfinite(value).all()),'Finite native model tensor')
    buffers={k:v for k,v in initial.items() if is_bn_running_buffer_name(k)}
    check(set(ck['frozen_bn'])==set(buffers),'Native frozen BN inventory')
    for key,value in buffers.items():
        check(torch.equal(value,ck['model'][key]) and torch.equal(value,ck['frozen_bn'][key]),'Native BN unchanged')
    rows=[] if epoch==0 else read(folder/'streams'/f'epoch_{epoch:02d}.json')
    check(ck['data_stream']=={'next_epoch':epoch+1,'sha256':json_sha(rows)},'Native resume stream cursor')
    check({'torch','numpy','python'}<=set(ck['rng']),'Native RNG resume evidence')
    state=ck['optimizer']['state']
    check(all(g['lr']==cfg['lr'] and g['weight_decay']==cfg['weight_decay'] for g in ck['optimizer']['param_groups']),
          'Native optimizer hyperparameters')
    if epoch==0:
        check(not state and parameter_digest(ck['model'])==parameter_digest(initial),'Native epoch0 eligible best')
    else:
        check(len(state)==len(initial)-len(buffers),'Every native parameter optimizer state')
        for item in state.values():
            check(int(item['step'])==epoch*cfg['steps_per_epoch'],'Native actual optimizer updates')
            check(all(torch.isfinite(v).all() for v in item.values() if torch.is_tensor(v)),'Finite native optimizer')
    return {'epoch':epoch,'checkpoint_model_sha256':parameter_digest(ck['model'])}


def audit_metrics(folder,phase,val,cfg,cutoff):
    report=read(folder/f'{phase}_metrics.json');manifest=read(folder/f'qualitative_{phase}.json')
    check(report['patient_ids']==cfg['validation_ids'] and report['phase']==phase,'Native evaluation scope')
    check(report['grid'].startswith('native') and report['split']=='validation','Native metric grid')
    check(manifest['threshold']==.5 and manifest['model_view']==cfg['arm'],'Native montage identity')
    check('source MRI' in manifest['panel_order'][0],'Source panel not mislabeled as degraded model tile')
    check(manifest['n_patients']==len(cfg['validation_ids']),'Native qualitative patient count')
    rows={(r['patient'],r['slice']):r for r in manifest['rows']}
    check(len(rows)==len(manifest['rows'])==manifest['n_slices'],'Unique native qualitative rows')
    expected=set();records=[]
    for pid in cfg['validation_ids']:
        case=val[pid];truth=case['labels'].numpy()==3
        with np.load(folder/f'qualitative/{phase}/{pid}.npz',allow_pickle=False) as saved:
            prob=saved['probability']
        check(prob.shape==truth.shape and prob.dtype==np.float32,'Native probability shape/dtype')
        check(np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1,'Finite probability range')
        record=patient_record(pid,prob,truth,cutoff)
        record.update(foreground_fraction_gt=float(truth.mean()),foreground_fraction_pred=float((prob>=.5).mean()))
        records.append(record);pred=prob>=.5
        for z in range(len(truth)):
            expected.add((pid,z));row=rows[(pid,z)]
            tp=int((pred[z]&truth[z]).sum());fn=int((~pred[z]&truth[z]).sum());fp=int((pred[z]&~truth[z]).sum())
            check((row['tp'],row['fn'],row['fp'])==(tp,fn,fp),'Native slice pixel counts')
            denominator=2*tp+fn+fp;dice=2*tp/denominator if denominator else 1.
            check(abs(row['slice_dice']-dice)<1e-12,'Native slice Dice')
            image=(folder/row['image']).resolve()
            check(image.is_relative_to(folder.resolve()) and image.is_file(),'Native montage exists in own arm')
    check(set(rows)==expected,'All native slices, no extra test/other rows')
    check(records==report['patients'],'Native probability-derived patient metrics')
    check_aggregate(report['summary'],records,cutoff,phase)
    return report


def audit_views(folder,val,cfg):
    manifest=read(folder/'model_input_views.json')
    check(manifest['arm']==cfg['arm'],'Native input-view identity')
    check([row['patient'] for row in manifest['rows']]==cfg['validation_ids'],'All native input-view patients')
    for row in manifest['rows']:
        image=val[row['patient']]['image'];size=cfg['patch_size']
        ys=n.axis_starts(image.shape[1],size,cfg['stride']);xs=n.axis_starts(image.shape[2],size,cfg['stride'])
        z,y,x=len(image)//2,ys[len(ys)//2],xs[len(xs)//2]
        check((row['slice'],row['y'],row['x'],row['patch_size'])==(z,y,x,size),'Image-only inference probe selection')
        tile=image[z:z+1,y:y+size,x:x+size].float()
        tile=F.pad(tile,(0,size-tile.shape[-1],0,size-tile.shape[-2]),mode='replicate')[None]
        view=n.detail_view(tile,cfg['arm'])
        check(row['native_tile_sha256']==tensor_digest(tile) and row['model_input_sha256']==tensor_digest(view),
              'Actual native model-input probe hash')
        path=(folder/row['arrays']).resolve();picture=(folder/row['image']).resolve()
        check(path.is_relative_to(folder.resolve()) and picture.is_relative_to(folder.resolve()) and picture.is_file(),
              'Input-view evidence remains in own arm')
        with np.load(path,allow_pickle=False) as data:
            check(np.array_equal(data['native_tile'],tile[0,0].numpy()) and np.array_equal(data['model_input_tile'],view[0,0].numpy()),
                  'Input-view arrays match inference preprocessing')


def audit_arm(folder,initial,cfg,metadata,val,cutoff,reference=None):
    folder=Path(folder)
    check(not (folder/'FAILED.json').exists(),'Native arm has retained failure')
    done=read(folder/'COMPLETE.json')
    check(done['status']=='complete' and done['completed_epochs']==cfg['epochs'] and done['test_pixels_loaded']==0,
          'Native completion identity')
    check(read(folder/'config.json')==cfg and done['config_sha256']==json_sha(cfg),'Native config binding')
    check(done['initialization_sha256']==parameter_digest(initial),'Native initialization binding')
    check(done['small_voxel_cutoff_training_only']==cfg['small_voxel_cutoff_training_only']==cutoff,'Native training size cutoff')
    hist=audit_streams(folder,cfg,metadata,reference)
    zero=read(folder/'epoch_zero.json');initial_dice=float(np.mean([x['dice'] for x in zero['patients']]))
    check(abs(initial_dice-done['initial_native_view_dice'])<1e-12,'Native view initial Dice binding')
    candidates=[initial_dice]+[x['val/dice'] for x in hist]
    check(done['best_epoch']==int(np.argmax(candidates)) and abs(done['best_dice']-max(candidates))<1e-12,
          'Native initial eligible best checkpoint')
    check(abs(done['final_dice']-hist[-1]['val/dice'])<1e-12,'Native final endpoint')
    result={}
    for phase in ('best','final'):
        checkp=audit_checkpoint(folder,phase,initial,cfg,done)
        report=audit_metrics(folder,phase,val,cfg,cutoff)
        check(abs(float(np.mean([x['dice'] for x in report['patients']]))-done[phase+'_dice'])<1e-12,
              'Native checkpoint metric completion binding')
        result[phase]={**report,**checkp}
    audit_views(folder,val,cfg)
    return {'arm':cfg['arm'],'complete':done,'results':result,
            'scope':'artifact helper only; full source/raw-cache/launch review still required'}

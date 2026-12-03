"""Independent LR-only artifact acceptance; no remote writes or training."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from campaigns.elva_20261127.lr_runner_v2 import EXECUTION,RATES,SOURCE,check_config,verify_files,verify_streams
from campaigns.elva_20261127.audit_pilot import (check,read,check_slice_coverage,
    metric_prefix,check_aggregate,paired_dice_summary)
from campaigns.elva_20261127.audit_paired import check_inventory_coverage
from fibroid.paired_continuation import json_sha,assert_batch_match,validate_split
from fibroid.paired_augmentation import MATCHED_KEYS
from fibroid.continuation import load_labeled_cases
from fibroid.validation_report import patient_record,training_size_cutoff
from fibroid.experiment import file_sha256,atomic_write_json

OUT=Path(__file__).resolve().parent/'run_outputs'


def require_complete(root):
    check(not (root/'FAILED.json').exists(),'LR pilot failed; no acceptance')
    for path in (root/'LR_COMPLETE.json',root/'results/LR_COMPLETE.json'):
        done=read(path)
        check(done.get('status')=='complete' and done.get('execution')==EXECUTION,'LR pilot incomplete')
    execution=read(root/'results/EXECUTION.json')
    check(execution.get('arms')==list(RATES) and execution.get('rates')==RATES,'wrong LR execution')
    check(execution.get('primary_endpoint')=='final_epoch_12' and execution.get('test_pixels_loaded')==0,
          'wrong endpoint/test access')
    check(execution.get('same_container_between_new_arms') is True,'same container required')
    for arm in RATES:
        folder=root/'results'/arm
        check(not (folder/'FAILED.json').exists(),'failed arm')
        done=read(folder/'COMPLETE.json')
        check(done.get('status')=='complete' and done.get('completed_epochs')==12,'incomplete LR arm')
    return execution


def audit():
    root=OUT/'remote'/EXECUTION;results=root/'results'
    execution=require_complete(root)
    launch=read(OUT/f'{EXECUTION}_launch.json');review=read(OUT/f'{EXECUTION}_review.json')
    check(file_sha256(OUT/f'{EXECUTION}_review.json')==launch['review_sha256'],'review hash')
    check(read(root/'review.json')==review,'remote review drift')
    check(review['training_source_sha256']==launch['source_sha256']==SOURCE,'training source binding')
    check(execution['training_source_sha256']==SOURCE and execution['runner_sha256']==review['runner_sha256'],
          'execution binding')
    check(file_sha256(root/'lr_runner_v2.py')==review['runner_sha256'],'saved runner hash')
    parent=OUT/'remote/paired_repair_v2'
    verify_files(parent,review['parent_files'])
    check(execution['parent_files']==review['parent_files'],'reference binding')
    split=read(results/'split_ids.json');validate_split(split,(204,36,60))
    proof=read(results/'cache_inventory.json');check_inventory_coverage(proof,split)
    check(proof==read(parent/'results/cache_inventory.json'),'data inventory changed')
    check(split==read(parent/'results/split_ids.json'),'split changed')
    gate=read(results/'CPU_STREAM_GATE.json');pre=read(results/'ALL_EPOCH_STREAM_GATE.json')
    check(gate['status']=='passed' and len(gate['rows'])==291 and gate['batches']==291,'CPU gate incomplete')
    oldgate=read(parent/'results/CPU_STREAM_GATE.json')
    check(gate['environment']==oldgate['environment'],'CPU environment')
    check(pre['status']=='passed' and pre['epochs']==12 and pre['batches']==3492 and
          pre['test_pixels_loaded']==pre['validation_pixels_loaded']==0,'all-epoch gate incomplete')
    for a,b in zip(gate['rows'],oldgate['rows']):assert_batch_match(a,b)
    train_cache=OUT/'paired_preflight/train_cache'
    val_cache=REPO/'campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache'
    for row in proof['files']:
        cache=train_cache if row['split']=='train' else val_cache
        check(file_sha256(cache/f"{row['patient']}.npz")==row['sha256'],'local cache hash')
    tr=load_labeled_cases(train_cache,split['train']);cases=load_labeled_cases(val_cache,split['validation'])
    cutoff=training_size_cutoff(tr)
    w0path=REPO/'artifacts/w0_best.pt'
    check(file_sha256(w0path)=='b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3','W0 hash')
    w0=torch.load(w0path,map_location='cpu',weights_only=False)['model']
    reference=parent/'results/control';base=read(reference/'config.json');summaries=[]
    for arm,rate in RATES.items():
        folder=results/arm;cfg=read(folder/'config.json');done=read(folder/'COMPLETE.json')
        history=read(folder/'history.json');check_config(cfg,base)
        check(cfg['comparison_arm']==arm and cfg['source_commit']==review['source_commit'],'arm/source identity')
        check(read(folder/'split_ids.json')==split and read(folder/'cache_inventory.json')==proof,'arm data')
        check(read(folder/'preflight_binding.json')['gate_sha256']==json_sha(gate),'gate binding')
        check(done['config_sha256']==json_sha(cfg) and done['test_pixels_loaded']==0,'completion binding')
        check(abs(done['w0_parity_dice']-.5170988943)<1e-4,'W0 predictions')
        check([h['epoch'] for h in history]==list(range(1,13)),'epochs')
        check(all(np.isfinite(v) for h in history for v in h.values() if isinstance(v,(int,float))),'finite metrics')
        actual=verify_streams(folder,reference)
        check(read(folder/'LR_STREAM_VERIFIED.json')==actual,'actual stream marker')
        if arm!='lr1e4':verify_streams(folder,results/'lr1e4')
        for epoch,h in enumerate(history,1):
            rows=read(folder/'streams'/f'epoch_{epoch:02d}.json')
            check(h['steps']==291 and h['suppressed_batches']==0,'updates/no RSC')
            check(h['center_stream_sha256']==json_sha([{k:r[k] for k in MATCHED_KEYS} for r in rows]),'input digest')
            check(h['index_stream_sha256']==json_sha([r['indices'] for r in rows]),'index digest')
            for row in rows:
                check(len(row['identities'])==16 and all(pid in split['train'] for pid,z in row['identities']),'train-only streams')
        check(abs(max([done['w0_parity_dice']]+[h['val/dice'] for h in history])-done['best_dice'])<1e-9,
              'W0 eligible best')
        for name in ('best','last'):
            ckpt=torch.load(folder/f'{name}.pt',map_location='cpu',weights_only=False)
            check(ckpt['config']==cfg,'checkpoint config')
            check({'optimizer','rng','mask_stream','data_stream','frozen_bn','next_epoch'}<=ckpt.keys(),'resume fields')
            check(all(torch.isfinite(x).all() for x in ckpt['model'].values()),'finite model tensors')
            check(ckpt['epoch']==(done['best_epoch'] if name=='best' else 12) and ckpt['next_epoch']==ckpt['epoch']+1,'checkpoint epoch')
            check(all(g['lr']==rate and g['weight_decay']==1e-4 for g in ckpt['optimizer']['param_groups']),'actual optimizer LR/decay')
            for state in ckpt['optimizer']['state'].values():
                check(all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)),'finite optimizer')
            stream=[] if ckpt['epoch']==0 else read(folder/'streams'/f"epoch_{ckpt['epoch']:02d}.json")
            check(ckpt['data_stream']['completed_epoch_stream_sha256']==json_sha(stream),'resume stream')
            check(ckpt['data_stream']['next_epoch']==ckpt['next_epoch'],'resume cursor')
            for key,value in w0.items():
                if 'running_' in key or 'num_batches_tracked' in key:
                    check(torch.equal(ckpt['model'][key],value) and torch.equal(ckpt['frozen_bn'][key],value),'BN buffers')
        phase_results={}
        for phase in ('best','final'):
            metrics=read(folder/f'{phase}_metrics.json');qual=read(folder/f'qualitative_{phase}.json')
            check(metrics['patient_ids']==split['validation'] and [r['id'] for r in metrics['patients']]==split['validation'],'evaluation coverage')
            check_slice_coverage(qual,cases,folder);qrows={(r['patient'],r['slice']):r for r in qual['rows']}
            prefix=metric_prefix(metrics['summary'],phase)
            check(metrics['summary'][f'{prefix}/small_voxel_cutoff_from_training_q25']==cutoff,'training-only cutoff')
            for case,saved in zip(cases,metrics['patients']):
                with np.load(folder/'qualitative'/phase/f"{case['id']}.npz",allow_pickle=False) as data:prob=data['probability']
                gt=case['myoma'].numpy();labels=case['labels'].numpy();pred=prob>=.5
                check(prob.shape==gt.shape and np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1,'probability validity')
                actual=patient_record(case['id'],prob,gt,cutoff)
                check(abs(actual['dice']-saved['dice'])<1e-9 and actual['lesions']==saved['lesions'] and actual['false_positives']==saved['false_positives'],'recomputed metrics')
                check(abs(saved['foreground_fraction_gt']-gt.mean())<1e-9 and abs(saved['foreground_fraction_pred']-pred.mean())<1e-9,'foreground')
                for z in range(len(gt)):
                    counts={'tp':int((gt[z]&pred[z]).sum()),'fn':int((gt[z]&~pred[z]).sum()),'fp':int((~gt[z]&pred[z]).sum()),
                            'fp_wall':int((pred[z]&~gt[z]&(labels[z]==1)).sum()),'fp_background':int((pred[z]&~gt[z]&(labels[z]==0)).sum())}
                    check(all(qrows[(case['id'],z)][k]==v for k,v in counts.items()),'per-slice counts')
            check_aggregate(metrics['summary'],metrics['patients'],cutoff,phase)
            mean=float(np.mean([p['dice'] for p in metrics['patients']]))
            check(abs(mean-done[f'{phase}_dice'])<1e-8,'completion metric')
            phase_results[phase]={'patient_dice':mean,'patients':metrics['patients'],'summary':metrics['summary']}
        check(abs(done['final_dice']-history[-1]['val/dice'])<1e-9,'final history')
        summaries.append({'arm':arm,'complete':done,'results':phase_results,'wandb':read(folder/'wandb.json')})
    paired=[paired_dice_summary(summaries[0],summaries[1],p) for p in ('final','best')]
    paired[0]['note']='Prespecified epoch12 checkpoints; one fold/seed, repeated validation reuse; exploratory interval only'
    return {'status':'lr_artifacts_passed','execution':EXECUTION,'arms':summaries,
        'primary_endpoint':'final_epoch_12','paired':paired,
        'test_pixels_loaded':0,'same_container_between_new_arms':True,
        'limitations':['One fold/seed and repeated validation selection','Best is secondary; final epoch primary',
                       'Small voxel proxy is not clinical size','No clinical or external-generalization conclusion']}


if __name__=='__main__':
    dest=OUT/'remote'/EXECUTION/'LR_AUDIT.json'
    if dest.exists():raise RuntimeError('Audit exists; inspect, do not overwrite')
    result=audit();atomic_write_json(dest,result)
    print(json.dumps({'status':result['status'],'paired':result['paired']},indent=2))


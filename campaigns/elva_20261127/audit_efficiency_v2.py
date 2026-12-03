"""Platform-bound independent acceptance; original launch auditor stays archived.

The fresh seed-0 reference is constructed in the reviewed x86_64 CPU runtime,
not assumed bit-identical to a different arm64 PyTorch build. All other guards
from audit_efficiency.py are retained, including EXACT cross-arm init parity.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from campaigns.elva_20261127 import efficiency_runner as e
from campaigns.elva_20261127.native_patches import nested_training_subsets
from campaigns.elva_20261127.efficiency_init_reference import validate_reference
from campaigns.elva_20261127.audit_pilot import check,read,check_slice_coverage,check_aggregate,metric_prefix
from fibroid.continuation import load_labeled_cases
from fibroid.validation_report import patient_record,training_size_cutoff
from fibroid.experiment import file_sha256,atomic_write_json
from fibroid.paired_continuation import json_sha

OUT=Path(__file__).resolve().parent/'run_outputs'


def check_stream_exposure(stream, cases, epoch, steps=291, batch_size=16, seed=0):
    """Recreate sampler indices independently, without reusing saved identities.

    Across label budgets the augmentation keys match, but patient streams must
    differ because their allowed populations differ. This verifies that the
    intended slice-uniform, with-replacement sampling was actually recorded.
    """
    from torch.utils.data import WeightedRandomSampler
    index=[(c['id'], z) for c in cases for z in range(len(c['image']))]
    generator=torch.Generator().manual_seed(seed*100000+epoch)
    weights=torch.ones(len(index),dtype=torch.float64)/len(index)
    sampled=list(WeightedRandomSampler(weights,steps*batch_size,True,generator=generator))
    check(len(stream)==steps,'Complete exposure stream')
    for step,row in enumerate(stream):
        ids=sampled[step*batch_size:(step+1)*batch_size]
        check(row['epoch']==epoch and row['step']==step and row['indices']==ids,
              'Independent sampler replay')
        check(row['identities']==[list(index[i]) for i in ids], 'Independent patient/slice replay')
        check(row['indices_sha256']==json_sha(ids),'Index fingerprint')


def require_complete(root):
    check(not (root/'FAILED.json').exists(),'Failed pilot')
    for path in (root/'EFFICIENCY_COMPLETE.json',root/'results/EFFICIENCY_COMPLETE.json'):
        done=read(path);check(done['status']=='complete' and done['execution']==e.EXECUTION,'Incomplete pilot')
    for percent in e.PERCENTAGES:
        folder=root/'results'/f'labels{percent}'
        check(not (folder/'FAILED.json').exists(),'Failed arm')
        complete=read(folder/'COMPLETE.json')
        check(complete.get('status')=='complete' and complete.get('completed_epochs')==12
              and complete.get('test_pixels_loaded')==0,'Incomplete/wrong-budget arm')


def audit(output=OUT):
    root=output/'remote'/e.EXECUTION;results=root/'results'
    require_complete(root)
    launch=read(output/f'{e.EXECUTION}_launch.json');review=read(output/f'{e.EXECUTION}_review.json')
    check(file_sha256(output/f'{e.EXECUTION}_review.json')==launch['review_sha256'],'Review binding')
    check(read(root/'review.json')==review,'Remote review changed')
    for name,sha in review['runner_files'].items():check(file_sha256(root/name)==sha,'Archived helper changed')
    for relative,sha in review['required_evidence'].items():
        check(file_sha256(output/'remote'/relative)==sha,'Preceding evidence binding')
    split=read(results/'parent_split.json');subsets=nested_training_subsets(split)
    check(split==read(output/'remote/paired_repair_v2/results/split_ids.json'),'Reviewed parent split')
    check(read(results/'subsets.json')==subsets,'Subset identity/order')
    init=torch.load(results/'random_initialization.pt',map_location='cpu',weights_only=False)
    reference_path=output/f'{e.EXECUTION}_cpu_init_reference.json'
    reference=read(reference_path)
    amendment=read(output/f'{e.EXECUTION}_audit_v2_review.json')
    check(amendment.get('status')=='approved_platform_reference_audit_only'
          and amendment.get('execution')==e.EXECUTION
          and amendment.get('original_launch_review_sha256')==launch['review_sha256']
          and amendment.get('initialization_reference_sha256')==file_sha256(reference_path)
          and amendment.get('training_protocol_changed') is False,
          'Explicit initialization-auditor amendment required')
    for relative,sha in amendment['auditor_files'].items():
        check(file_sha256(REPO/relative)==sha,'Reviewed replacement auditor hash')
    check(set(amendment['auditor_files'])=={
        'campaigns/elva_20261127/audit_efficiency_v2.py',
        'campaigns/elva_20261127/efficiency_init_reference.py'},'Auditor amendment scope')
    digest=validate_reference(init,reference,review,launch)
    va_cache=REPO/'campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache'
    tr_cache=output/'paired_preflight/train_cache';va=load_labeled_cases(va_cache,split['validation'])
    arms=[];initial_dices=[];common_config=None
    for percent in e.PERCENTAGES:
        arm=f'labels{percent}';folder=results/arm;cfg=read(folder/'config.json');complete=read(folder/'COMPLETE.json')
        check(not (folder/'FAILED.json').exists(),'Failed arm')
        ids=subsets['subsets'][str(percent)];tr=load_labeled_cases(tr_cache,ids)
        e.check_membership(tr,va,cfg)
        excluded={'arm','label_percent','train_ids','unused_training_ids','cache_inventory'}
        common={k:v for k,v in cfg.items() if k not in excluded}
        if common_config is None:common_config=common
        check(common==common_config,'Non-label-budget configuration drift')
        check(cfg['environment']==reference['reference']['environment'],'Initialization reference runtime')
        check(cfg['model_channels']==[32,64,128,256] and cfg['compute']['mixed_precision'] is False,'Model/precision changed')
        check(cfg['initialization_sha256']==digest and cfg['source_sha256']==review['training_source_sha256'],'Initialization/source binding')
        check(cfg['runner_sha256']==review['runner_files']['efficiency_runner.py'],'Runner binding')
        check(cfg['execution']==e.EXECUTION and cfg['arm']==arm and cfg['label_percent']==percent,'Arm identity')
        check(cfg['train_ids']==ids and cfg['unused_training_ids']==sorted(set(split['train'])-set(ids)),'Unused labels isolated')
        for key,value in {'epochs':12,'steps_per_epoch':291,'batch_size':16,'lr':1e-3,'weight_decay':1e-4,
                          'threshold':.5,'seed':0,'fold':0,'primary_endpoint':'final_epoch_12'}.items():
            check(cfg[key]==value,'Fixed protocol '+key)
        check(complete['config_sha256']==json_sha(cfg) and complete['completed_epochs']==12 and complete['test_pixels_loaded']==0,'Completion binding')
        inv=cfg['cache_inventory']['files']
        check([r['patient'] for r in inv if r['split']=='train']==ids,'Only labeled training inventory')
        check([r['patient'] for r in inv if r['split']=='validation']==split['validation'],'Validation inventory')
        for r in inv:check(file_sha256((tr_cache if r['split']=='train' else va_cache)/f"{r['patient']}.npz")==r['sha256'],'Input hash')
        hist=read(folder/'history.json');check([r['epoch'] for r in hist]==list(range(1,13)),'Equal epochs')
        check(all(np.isfinite(v) for r in hist for v in r.values() if isinstance(v,(int,float))),'Finite curves')
        for epoch,row in enumerate(hist,1):
            stream=read(folder/'streams'/f'epoch_{epoch:02d}.json')
            check(row['steps']==len(stream)==291 and row['stream_sha256']==json_sha(stream),'Actual update stream')
            check_stream_exposure(stream,tr,epoch)
            for step,b in enumerate(stream):
                check(b['epoch']==epoch and b['step']==step and len(b['identities'])==16
                      and all(pid in ids for pid,z in b['identities']),'Train-only exposure/order')
        zero=read(folder/'epoch_zero.json');d0=float(np.mean([r['dice'] for r in zero['patients']]))
        initial_dices.append(d0)
        check(abs(d0-complete['initial_random_dice'])<1e-9,'Epoch-zero binding')
        check(abs(max([d0]+[r['val/dice'] for r in hist])-complete['best_dice'])<1e-9,'Random init eligible best')
        for phase,name in [('best','best'),('final','last')]:
            ck=torch.load(folder/f'{name}.pt',map_location='cpu',weights_only=False)
            epoch=complete['best_epoch'] if phase=='best' else 12
            check(ck['config']==cfg and ck['epoch']==epoch and ck['next_epoch']==epoch+1,'Checkpoint provenance')
            check(ck['initialization_sha256']==digest and {'optimizer','rng','data_stream'}<=ck.keys(),'Resume provenance')
            if epoch==0:check(e.parameter_digest(ck['model'])==digest,'Epoch-zero checkpoint remains random init')
            check(all(torch.isfinite(v).all() for v in ck['model'].values()),'Finite model')
            check(all(g['lr']==1e-3 and g['weight_decay']==1e-4 for g in ck['optimizer']['param_groups']),'Optimizer LR/decay')
            for k,v in ck['model'].items():
                if 'num_batches_tracked' in k:check(int(v)==epoch*291,'BN actual train updates')
            for state in ck['optimizer']['state'].values():
                check(all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)),'Finite optimizer')
                check(int(state['step'])==epoch*291,'Optimizer actual updates')
            s=[] if epoch==0 else read(folder/'streams'/f'epoch_{epoch:02d}.json')
            check(ck['data_stream']['sha256']==json_sha(s),'Resume stream')
        cutoff=training_size_cutoff(tr);phase_results={}
        for phase in ('best','final'):
            m=read(folder/f'{phase}_metrics.json');q=read(folder/f'qualitative_{phase}.json')
            check(m['patient_ids']==split['validation'] and [r['id'] for r in m['patients']]==split['validation'],'Evaluation identities')
            check_slice_coverage(q,va,folder);rows={(r['patient'],r['slice']):r for r in q['rows']}
            for case,saved in zip(va,m['patients']):
                with np.load(folder/'qualitative'/phase/f"{case['id']}.npz",allow_pickle=False) as f:prob=f['probability']
                gt=case['myoma'].numpy();check(prob.shape==gt.shape and np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1,'Valid probabilities')
                actual=patient_record(case['id'],prob,gt,cutoff)
                check(abs(actual['dice']-saved['dice'])<1e-9 and actual['lesions']==saved['lesions'] and actual['false_positives']==saved['false_positives'],'Independent patient metrics')
                pred=prob>=.5
                check(abs(saved['foreground_fraction_gt']-gt.mean())<1e-9
                      and abs(saved['foreground_fraction_pred']-pred.mean())<1e-9,'Foreground burden')
                labels=case['labels'].numpy()
                for z in range(len(gt)):
                    r=rows[(case['id'],z)]
                    check(r['tp']==int((gt[z]&pred[z]).sum()) and r['fp']==int((~gt[z]&pred[z]).sum()) and r['fn']==int((gt[z]&~pred[z]).sum()),'Slice counts')
                    check(r['fp_wall']==int((pred[z]&~gt[z]&(labels[z]==1)).sum())
                          and r['fp_background']==int((pred[z]&~gt[z]&(labels[z]==0)).sum()),'FP location counts')
            check_aggregate(m['summary'],m['patients'],cutoff,phase)
            mean=float(np.mean([r['dice'] for r in m['patients']]))
            check(abs(mean-complete[f'{phase}_dice'])<1e-8,'Summary binding')
            if phase=='final':check(abs(mean-hist[-1]['val/dice'])<1e-8,'Final history')
            phase_results[phase]={'patient_dice':mean,'patients':m['patients'],'summary':m['summary']}
        arms.append({'arm':arm,'label_percent':percent,'train_patients':len(ids),'complete':complete,
                     'results':phase_results,'small_voxel_cutoff_subset_specific':cutoff,'wandb':read(folder/'wandb.json')})
    check(max(initial_dices)-min(initial_dices)<1e-9,'All four arms start identical predictions')
    return {'status':'efficiency_artifacts_passed','execution':e.EXECUTION,'arms':arms,
        'initialization_reference':reference,'initialization_reference_sha256':file_sha256(reference_path),
        'auditor_amendment_sha256':file_sha256(output/f'{e.EXECUTION}_audit_v2_review.json'),
        'auditor':'audit_efficiency_v2.py (explicit platform-bound initialization reference)',
        'primary_endpoint':'final_epoch_12','test_pixels_loaded':0,'initialization_sha256':digest,
        'limitations':['Baseline label efficiency, not counterfactual/RSC efficacy','One fold/seed, reused validation',
                       'Small-proxy subgroup cutoff differs across labeled subsets','Equal updates imply different repeats per patient']}


if __name__=='__main__':
    path=OUT/'remote'/e.EXECUTION/'EFFICIENCY_AUDIT.json'
    if path.exists():raise RuntimeError('Audit exists; do not overwrite')
    result=audit();atomic_write_json(path,result)
    print(json.dumps({'status':result['status'],'arms':[{k:r[k] for k in ('arm','train_patients')} for r in result['arms']]}))

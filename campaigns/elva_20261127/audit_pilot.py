"""Independent post-run artifact audit. Does not train or touch outer test pixels."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import torch

REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from fibroid.data import load_cases
from fibroid.experiment import file_sha256,atomic_write_json
from fibroid.validation_report import patient_record, summarize_records

HERE=Path(__file__).resolve().parent;OUT=HERE/'run_outputs'
PILOTS={'sampling_v1':['slice_uniform','patient_uniform','lesion_balanced'],
        'anatomy_context_v1':['anatomy','context3'],'adaptive_v1':['rsc_continuous','rsc_schedule']}

def read(path):return json.loads(path.read_text())
def check(condition,msg):
    if not condition:raise AssertionError(msg)

def check_slice_coverage(qual, cases, root):
    expected={(c['id'],z) for c in cases for z in range(len(c['image']))}
    rows=qual['rows']
    check(qual['n_patients']==len(cases),'qualitative patient count')
    check(qual['n_slices']==len(expected)==len(rows),'qualitative row count')
    check({(r['patient'],r['slice']) for r in rows}==expected,'qualitative exact slice coverage')
    for row in rows:
        path=(root/row['image']).resolve()
        check(path.is_relative_to(root.resolve()),'qualitative path escape')
        check(path.is_file(),'missing montage')

def metric_prefix(summary, phase):
    # final_metrics is the final epoch's unchanged evaluation report; its keys
    # are val/*, while checkpoint/export filenames use final. Do not mutate
    # original evidence or silently replace a missing cutoff with None.
    candidates=[phase]+(['val'] if phase=='final' else [])
    matches=[p for p in candidates if f'{p}/patient_dice' in summary]
    check(len(matches)==1,f'{phase}: missing or ambiguous metric namespace')
    return matches[0]

def check_aggregate(summary, records, cutoff, phase):
    prefix=metric_prefix(summary,phase)
    expected=summarize_records(records,cutoff)
    for key,value in expected.items():
        if not (value is None or isinstance(value,(int,float))):continue
        suffix=key.removeprefix('val_best/')
        actual=summary[f'{prefix}/{suffix}']
        check(actual is None if value is None else actual is not None and abs(actual-value)<1e-9,
              f'{phase}: aggregate {suffix} mismatch')
    for suffix in ['foreground_fraction_gt','foreground_fraction_pred']:
        expected_mean=float(np.mean([r[suffix] for r in records]))
        check(abs(summary[f'{prefix}/mean_{suffix}']-expected_mean)<1e-9,f'{phase}: {suffix} mismatch')

def paired_dice_summary(reference, other, phase):
    left=reference['results'][phase]['patients'];right=other['results'][phase]['patients']
    check([p['id'] for p in left]==[p['id'] for p in right],'paired patient identity mismatch')
    delta=np.array([p['dice'] for p in right])-np.array([p['dice'] for p in left])
    check(len(delta)>0 and np.isfinite(delta).all(),'invalid paired values')
    rng=np.random.default_rng(42)
    boot=np.mean(rng.choice(delta,(10000,len(delta)),replace=True),axis=1)
    return {'control':reference['arm'],'method':other['arm'],'phase':phase,
        'mean_paired_dice_delta':float(delta.mean()),'n_patients':len(delta),
        'exploratory_patient_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),
        'improved_patients':int((delta>0).sum()),'worse_patients':int((delta<0).sum()),
        'note':'Same validation-selected checkpoints, one fold/seed, no confirmatory p-value'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',choices=PILOTS,required=True);p.add_argument('--upload-marker',action='store_true');args=p.parse_args()
    root=OUT/'remote'/args.pilot
    launch=read(OUT/f'{args.pilot}_launch.json')
    expected_w0_sha='b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3'
    check(file_sha256(REPO/'artifacts/w0_best.pt')==expected_w0_sha,'immutable local W0 SHA')
    w0=torch.load(REPO/'artifacts/w0_best.pt',map_location='cpu',weights_only=False)['model']
    summaries=[];configs=[];splits=[];histories=[]
    for arm in PILOTS[args.pilot]:
        r=root/arm;done=read(r/'COMPLETE.json');cfg=read(r/'config.json');split=read(r/'split_ids.json');history=read(r/'history.json')
        check(done['status']=='complete' and cfg['arm']==arm,f'{arm}: identity/status')
        for key in ['source_sha256','source_commit']:
            check(cfg[key]==launch[key],f'{arm}: launch provenance {key}')
        check(cfg['w0_sha256']==expected_w0_sha,f'{arm}: W0 SHA')
        check(cfg['validation_only'] and cfg['threshold']==.5 and cfg['steps_per_epoch']==291,
              f'{arm}: evaluation/update protocol')
        check(cfg['frozen_bn_running_stats'] and cfg['bn_affine_trainable'],f'{arm}: BN protocol')
        check(done['completed_epochs']==12 and [h['epoch'] for h in history]==list(range(1,13)),f'{arm}: epochs')
        check(done['test_pixels_loaded']==0,f'{arm}: test access')
        check(abs(done['w0_parity_dice']-.5170988943)<1e-4,f'{arm}: W0 parity')
        check([len(split[k]) for k in ['train','validation','test_not_loaded']]==[204,36,60],f'{arm}: counts')
        check(len(set(sum(split.values(),[])))==300,f'{arm}: overlap')
        check(all(h['steps']==cfg['steps_per_epoch'] for h in history),f'{arm}: steps')
        check(all(np.isfinite(v) for h in history for v in h.values() if isinstance(v,(int,float))),f'{arm}: finite metrics')
        for name in ['best','last']:
            ck=torch.load(r/f'{name}.pt',map_location='cpu',weights_only=False)
            check(ck['config']==cfg,f'{arm}: checkpoint config mismatch')
            check({'optimizer','torch_rng','numpy_rng','python_rng','loader_rng','mask_stream','frozen_bn'}<=ck.keys(),f'{arm}: resume provenance')
            check(all(torch.isfinite(v).all() for v in ck['model'].values()),f'{arm}: finite checkpoint')
            for key,val in w0.items():
                if 'running_' in key or 'num_batches_tracked' in key:
                    check(torch.equal(ck['model'][key],val),f'{arm}: changed BN {key}')
                    check(torch.equal(ck['frozen_bn'][key],val),f'{arm}: stored BN mismatch {key}')
            check(ck['epoch']==(done['best_epoch'] if name=='best' else 12),f'{arm}: checkpoint epoch')
        expected=max([done['w0_parity_dice']]+[h['val/dice'] for h in history])
        check(abs(expected-done['best_dice'])<1e-9,f'{arm}: best must include W0')
        # Existing validation cache is all 36 held-out validation cases, not tests.
        cases=load_cases(REPO/'campaigns/elva_20261116/run_outputs/results_browser_20261124/validation_cache',split['validation'])
        results={}
        for phase in ['best','final']:
            metrics=read(r/f'{phase}_metrics.json');qual=read(r/f'qualitative_{phase}.json')
            check(metrics['patient_ids']==split['validation'],f'{arm}: patient order')
            check([x['id'] for x in metrics['patients']]==split['validation'],f'{arm}: complete patient records')
            check_slice_coverage(qual,cases,r)
            prefix=metric_prefix(metrics['summary'],phase)
            cutoff=metrics['summary'][f'{prefix}/small_voxel_cutoff_from_training_q25']
            recomputed=[]
            for case,saved in zip(cases,metrics['patients']):
                with np.load(r/'qualitative'/phase/f"{case['id']}.npz") as z:prob=z['probability']
                check(prob.shape==case['myoma'].shape and np.isfinite(prob).all(),f'{arm}: probability shape/finite')
                check(prob.min()>=0 and prob.max()<=1,f'{arm}: probability range')
                actual=patient_record(case['id'],prob,case['myoma'].numpy(),cutoff)
                check(abs(actual['dice']-saved['dice'])<1e-9,f'{arm}: saved Dice mismatch')
                check(actual['false_positives']==saved['false_positives'],f'{arm}: saved FP mismatch')
                check(actual['lesions']==saved['lesions'],f'{arm}: component records mismatch')
                check(abs(saved['foreground_fraction_gt']-float(case['myoma'].numpy().mean()))<1e-9,f'{arm}: GT burden')
                check(abs(saved['foreground_fraction_pred']-float((prob>=.5).mean()))<1e-9,f'{arm}: predicted burden')
                recomputed.append(actual['dice'])
            check_aggregate(metrics['summary'],metrics['patients'],cutoff,phase)
            results[phase]={'patient_dice':float(np.mean(recomputed)),'patients':metrics['patients'],'summary':metrics['summary']}
        check(abs(results['best']['patient_dice']-done['best_dice'])<1e-8,f'{arm}: best aggregate mismatch')
        check(abs(results['final']['patient_dice']-done['final_dice'])<1e-8,f'{arm}: final aggregate mismatch')
        check(abs(done['final_dice']-history[-1]['val/dice'])<1e-8,f'{arm}: final history mismatch')
        configs.append(cfg);splits.append(split);histories.append(history)
        summaries.append({'arm':arm,'complete':done,'results':results,'wandb':read(r/'wandb.json')})
    check(all(s==splits[0] for s in splits),"Between-arm split mismatch")
    for key in ['w0_sha256','source_commit','source_sha256','steps_per_epoch','batch_size','lr','weight_decay','seed','fold']:
        check(len({c[key] for c in configs})==1,f'Between-arm {key} mismatch')
    if args.pilot!='sampling_v1':
        control=read(OUT/'remote/sampling_v1/slice_uniform/history.json')
        # Context necessarily changes channel count/digest; same sampling uniforms
        # and center-slice identities are established in implementation/tests.
        for arm,h in zip(PILOTS[args.pilot],histories):
            if arm!='context3':check([x['stream_digest'] for x in h]==[x['stream_digest'] for x in control],f'{arm}: augmented stream mismatch')
    pairs=[]
    if args.pilot=='sampling_v1':
        reference=summaries[0];comparators=summaries[1:]
    else:
        prior=read(OUT/'remote/sampling_v1/AUDIT_PASSED.json')
        check(prior['status']=='passed','sampling control not audited')
        reference=next(x for x in prior['arms'] if x['arm']=='slice_uniform');comparators=summaries
        check(read(OUT/'remote/sampling_v1/slice_uniform/split_ids.json')==splits[0],'historical matched control split')
        reference_config=read(OUT/'remote/sampling_v1/slice_uniform/config.json')
        for key in ['w0_sha256','steps_per_epoch','batch_size','lr','weight_decay','seed','fold']:
            check(configs[0][key]==reference_config[key],f'matched control {key}')
    if reference:
        for other in comparators:
            for phase in ['best','final']:
                pairs.append(paired_dice_summary(reference,other,phase))
    if args.pilot=='sampling_v1':
        # Main lesion-specific comparison must also isolate patient balancing.
        for phase in ['best','final']:
            pairs.append(paired_dice_summary(summaries[1],summaries[2],phase))
    audit={'status':'passed','pilot':args.pilot,'arms':summaries,'paired':pairs,'test_pixels_loaded':0,
        'limitations':['Single development fold/seed','Repeated validation selection','Small size is resized-voxel proxy, not clinical size']}
    atomic_write_json(root/'AUDIT_PASSED.json',audit)
    if args.upload_marker:
        import modal
        v=modal.Volume.from_name('umd-fibroid-elva-runs')
        with v.batch_upload(force=False) as batch:
            batch.put_file(root/'AUDIT_PASSED.json',f'/elva_campaign_20261127/{args.pilot}/AUDIT_PASSED.json')
    print(json.dumps({'status':'passed','pilot':args.pilot,'paired':pairs},indent=2))

if __name__=='__main__':main()

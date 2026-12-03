"""Read-only analysis of saved validation outputs, with local-only review pages.

Never changes training, thresholds, predictions, audits or source data. The
cross-method matrix is descriptive, not a matched causal comparison.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE/'run_outputs'
OLD=HERE.parent/'elva_20261116/run_outputs'
HIST=OLD/'results_browser_20261124'
DEST=OUT/'qualitative_review_v1/dist'

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rel(p): return os.path.relpath(p,DEST)
def pixel_counts(pred,gt):
    if pred.shape!=gt.shape: raise ValueError('Mismatched grid')
    tp=int((pred & gt).sum());fp=int((pred & ~gt).sum());fn=int((~pred & gt).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'dice':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.}

def failure_type(c):
    if c['tp']==0 and c['fn']>0:return 'complete miss'
    if c['fn']>2*c['fp']:return 'under-segmentation'
    if c['fp']>2*c['fn']:return 'over-segmentation / false positives'
    return 'mixed / boundary errors'

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for f in ['index.html','review.js','review.css']:
        shutil.copyfile(HERE/'review_dashboard'/f,DEST/f)
    hist=read(HIST/'browser_data.json')['full_validation']
    audit=read(HIST/'browser_audit.json')
    if audit['status']!='passed':raise RuntimeError('Historical export not audited')
    export=read(HIST/'full_validation_export.json')
    if not export['complete'] or export['test_pixels_loaded']: raise RuntimeError('Invalid validation export')
    ids=[p['id'] for p in hist['patients']]
    methods=[];evidence=[]
    for arm in ['control','random5','rsc5']:
        root=next((OLD/'stage2_downloads'/arm).glob('*/fold0'))
        d=read(root/'validation_diagnostics.json'); phases={}
        for phase in ['best','final']:
            phases[phase]={'metrics':d[phase]['summary'],'patients':d[phase]['patients'],'rows':[]}
        for p in hist['patients']:
            for i,s in enumerate(p['slices']):
                pr=p['models'][arm]['slices'][i]
                phases['best']['rows'].append(dict(patient=p['id'],slice=s['z'],gt_pixels=s['gt_pixels'],
                    slice_dice=pr['slice_dice'],panels=[rel(HIST/'dist'/s['input']),rel(HIST/'dist'/s['truth_color']),
                    rel(HIST/'dist'/pr['prediction_color']),rel(HIST/'dist'/pr['error'])]))
        methods.append({'id':'stage2_'+arm,'name':'Stage2 '+arm,'group':'Matched Stage2', 'phases':phases,
            'url':f'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/{export["models"][arm]["run_id"]}',
            'note':'Original saved patient metrics; local display predictions have ≤0.000738 patient-Dice backend difference. Best images only here; final stats retained.'})
        evidence.append({'path':str(root/'validation_diagnostics.json'),'sha256':sha(root/'validation_diagnostics.json')})
    specs=[('sampling_v1',['slice_uniform','patient_uniform','lesion_balanced'],'AUDIT_PASSED.json','passed',False),
           ('lr_diagnostic_v2',['lr1e4','lr3e5'],'LR_AUDIT.json','lr_artifacts_passed',True),
           ('rsc_recovery_v2',['rsc_continuous','rsc_schedule'],'RECOVERY_AUDIT.json','recovery_artifacts_passed',True),
           ('efficiency_random_v1',['labels10','labels25','labels50','labels100'],'EFFICIENCY_AUDIT.json','efficiency_artifacts_passed',True)]
    for pilot,arms,af,status,results in specs:
        pr=OUT/'remote'/pilot
        a=read(pr/af)
        if a['status']!=status:raise RuntimeError('Audit not accepted')
        evidence.append({'path':str(pr/af),'sha256':sha(pr/af)})
        for arm in arms:
            root=pr/'results'/arm if results else pr/arm
            phases={}
            for phase in ['best','final']:
                d=read(root/f'{phase}_metrics.json');q=read(root/f'qualitative_{phase}.json')
                if set(d['patient_ids'])!=set(ids) or len(q['rows'])!=824:raise RuntimeError('Patient/coverage mismatch')
                rows=[]
                for r in q['rows']:
                    path=root/r['image']
                    if not path.is_file():raise RuntimeError('Missing displayed montage')
                    rows.append({**r,'montage':rel(path)})
                phases[phase]={'metrics':d['summary'],'patients':d['patients'],'rows':rows}
            methods.append({'id':pilot+'_'+arm,'name':arm,'group':pilot,'phases':phases,'url':read(root/'wandb.json')['url'],
                'note':'Different protocols are descriptive, not a matched efficacy ranking.'+(' Random initialization; no full-data W0.' if 'efficiency' in pilot else '')})
    # Individually audited surviving parent arms, never manufacture parent completion.
    for arm in ['anatomy','context3']:
        check=OUT/f'paired_{arm}_artifact_checks.json'
        if not check.exists():continue
        proof=read(check)
        if len(proof['arms'])!=1 or proof['arms'][0]['arm']!=arm or proof['arms'][0]['complete']['completed_epochs']!=12:
            raise RuntimeError('Invalid individual parent artifact check')
        evidence.append({'path':str(check),'sha256':sha(check)})
        root=OUT/'remote/paired_repair_v2/results'/arm;phases={}
        for phase in ['best','final']:
            d=read(root/f'{phase}_metrics.json');q=read(root/f'qualitative_{phase}.json')
            if d['patients']!=proof['arms'][0]['results'][phase]['patients']:
                raise RuntimeError('Parent metrics differ from individual artifact audit')
            rows=[{**r,'montage':rel(root/r['image'])} for r in q['rows'] if (root/r['image']).is_file()]
            phases[phase]={'metrics':d['summary'],'patients':d['patients'],'rows':rows}
        methods.append({'id':'parent_'+arm,'name':arm,'group':'Cancelled parent: surviving individual arms','phases':phases,
            'url':read(root/'wandb.json')['url'],'note':'Individual artifact checks retained; five-arm parent remains incomplete. No fabricated whole-pilot audit.'})
    anchor=methods[0]['phases']['best'];saved={p['id']:p for p in anchor['patients']}
    cohort=[];counts={'tp':0,'fp':0,'fn':0};positive_slices=empty_positive=0
    for p in hist['patients']:
        pid=p['id'];tot={'tp':0,'fp':0,'fn':0};positive=missed=0;fp_bg=fp_wall=0
        gt_vol=[];pred_vol=[]
        cache=HIST/'validation_cache'/f'{pid}.npz'
        expected=next(r['sha256'] for r in export['cache'] if r['id']==pid)
        if sha(cache)!=expected:raise RuntimeError('Validation cache changed')
        with np.load(cache,allow_pickle=False) as z: labels=z['mask']
        for i,s in enumerate(p['slices']):
            gt=np.asarray(Image.open(HIST/'dist'/s['truth']))>0
            pred=np.asarray(Image.open(HIST/'dist'/p['models']['control']['slices'][i]['prediction']))>0
            if not np.array_equal(gt,labels[i]==3):raise RuntimeError('Display GT mismatch')
            c=pixel_counts(pred,gt)
            for key in tot:tot[key]+=c[key]
            positive+=int(gt.any());missed+=int(gt.any() and c['tp']==0)
            fp_bg+=int((pred & (labels[i]==0)).sum());fp_wall+=int((pred & (labels[i]==1)).sum())
        for key in counts:counts[key]+=tot[key]
        positive_slices+=positive;empty_positive+=missed
        metrics={m['id']:{phase:next(r['dice'] for r in data['patients'] if r['id']==pid)
                         for phase,data in m['phases'].items()} for m in methods}
        # Exclude from-scratch label budgets from the pretrained continuation persistence criterion.
        pretrained=[v['best'] for k,v in metrics.items() if not k.startswith('efficiency_')]
        cohort.append({'id':pid,'anchor_dice':saved[pid]['dice'],'largest_gt_slice':p['largest_gt_slice'],
            'display_counts':tot,'failure_type':failure_type(tot),'gt_voxels':tot['tp']+tot['fn'],
            'positive_slices':positive,'zero_overlap_positive_slices':missed,'fp_background':fp_bg,'fp_wall':fp_wall,
            'metrics':metrics,'persistent_low':max(pretrained)<.2,'pretrained_best_max':max(pretrained),
            'lesions':saved[pid]['lesions'],'saved_fp_components':saved[pid]['false_positives']})
    cohort.sort(key=lambda p:(p['anchor_dice'],p['id']))
    all_lesions=[l for p in anchor['patients'] for l in p['lesions']]
    small=[l for l in all_lesions if l['small_voxel_proxy']]
    data={'updated':datetime.now(timezone.utc).isoformat(),'methods':methods,'patients':cohort,
        'anchor':'stage2_control','anchor_dice':anchor['metrics']['best/patient_dice'],
        'anchor_final':methods[0]['phases']['final']['metrics']['final/patient_dice'],
        'low_cutoff':.2,'n_low':sum(p['anchor_dice']<.2 for p in cohort),
        'persistent_low':[p['id'] for p in cohort if p['persistent_low']],
        'positive_slices':positive_slices,'zero_overlap_positive_slices':empty_positive,
        'lesion_detected':sum(l['detected'] for l in all_lesions),'n_lesions':len(all_lesions),
        'small_detected':sum(l['detected'] for l in small),'n_small':len(small),'small_cutoff':24.5,
        'counts':counts,'evidence':evidence,'atlas':rel(OUT/'dashboard/dist/index.html'),
        'external_url':'external.html',
        'threshold_diagnostic':read(DEST.parent/'frozen_threshold_diagnostic.json') if (DEST.parent/'frozen_threshold_diagnostic.json').exists() else None,
        'status':'Interim consolidated review, NOT completion of all research steps',
        'limitations':['36 reused validation patients; one fold/seed; no new test pixels',
            'LowDice<0.2 is a posthoc exploratory flag, not a clinical threshold',
            'Connected components can fragment one anatomical lesion; voxel size is not physical size',
            'Persistent failure does not establish an anatomical or causal explanation',
            'Cross-method table is not a matched ranking; many arms share W0/streams and are correlated']}
    (DEST/'review-data.js').write_text('window.REVIEW='+json.dumps(data,allow_nan=False)+';')
    (DEST.parent/'analysis.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print(json.dumps({k:data[k] for k in ['n_low','persistent_low','positive_slices','zero_overlap_positive_slices','lesion_detected','n_lesions','small_detected','n_small']}))

if __name__=='__main__':main()

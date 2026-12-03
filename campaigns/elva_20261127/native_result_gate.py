"""Post-completion metadata/number checks, with NO training or publication API.

This does not replace the launch-bound CUDA tensor/output auditor. It checks that
the completed audit, downloaded metadata and actual remote file inventory agree.
The returned report is NOT a supervisor acceptance marker: actual checkpoint
inspection and final human/agent review remain separate before publication.
"""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from campaigns.elva_20261127.budget_v2 import validate_authority, totals

EXECUTION='native_detail_v1'
JOB='20261130_'+EXECUTION
ARMS=('reduced_detail','native_detail')
W0='83fb6e5d50dad8c072ce41987bdda9643711bfc44c670b6a1459400c7ac096a6'
W0_FILE='b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3'
METRICS=('patient_dice','lesion_recall','small_voxel_proxy_recall',
         'false_positives_per_patient','mean_foreground_fraction_pred','mean_foreground_fraction_gt')


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def json_sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def average(values):return math.fsum(values)/len(values)


def metric_check(report,phase,ids,cutoff):
    require(report['phase']==phase and report['split']=='validation'
            and report['grid'].startswith('native'),'Native-grid validation report required')
    patients=report['patients'];s=report['summary']
    require(report['patient_ids']==ids==[r['id'] for r in patients],'Paired validation identity')
    lesions=[x for r in patients for x in r['lesions']]
    for p in patients:
        require(math.isfinite(p['dice']) and 0<=p['dice']<=1,'Finite patient Dice')
        require(isinstance(p['false_positives'],int) and p['false_positives']>=0,'Nonnegative FP count')
        require(all(math.isfinite(p[k]) and 0<=p[k]<=1 for k in
                    ('foreground_fraction_pred','foreground_fraction_gt')),'Finite foreground fractions')
    for x in lesions:
        require(isinstance(x['voxels'],int) and x['voxels']>0 and isinstance(x['detected'],bool),
                'Lesion record counts/types')
        require(x['small_voxel_proxy']==(x['voxels']<=cutoff),'TRAIN cutoff membership')
    small=[x for x in lesions if x['small_voxel_proxy']]
    expected=dict(zip(METRICS,[average([p['dice'] for p in patients]),
        average([x['detected'] for x in lesions]) if lesions else None,
        average([x['detected'] for x in small]) if small else None,
        average([p['false_positives'] for p in patients]),
        average([p['foreground_fraction_pred'] for p in patients]),
        average([p['foreground_fraction_gt'] for p in patients])]))
    expected.update(n_lesions=len(lesions),n_small_voxel_proxy=len(small),
                    small_voxel_cutoff_from_training_q25=cutoff,threshold=.5)
    for key,value in expected.items():
        actual=s[f'{phase}/{key}']
        require(actual is None if value is None else isinstance(actual,(int,float)) and
                math.isfinite(actual) and abs(actual-value)<1e-9,'Aggregate mismatch: '+key)
    return expected


def inspect(output, app, ledger, remote_inventory):
    """All arguments are read-only snapshots. remote_inventory maps result paths to byte sizes."""
    output=Path(output);root=output/'remote'/EXECUTION;results=root/'results'
    launch=read(output/f'{EXECUTION}_launch.json');review=read(root/'review.json')
    audit=read(root/'NATIVE_AUDIT.json');inv=audit.get('artifact_inventory',{})
    require(app['app_id']==launch['app_id'] and app['state']=='stopped' and int(app['tasks'])==0
            and app.get('stopped_at'),'Actual matching stopped app required')
    validate_authority(ledger);spent,reserved=totals(ledger)
    require(spent<=90+1e-8 and abs(spent-ledger['estimated_spent_usd'])<1e-6 and reserved==ledger['reserved_usd']==0
            and abs(ledger['remaining_operating_usd']-(90-spent))<1e-6,'Settled same-ledger totals')
    entries=[e for e in ledger['entries'] if e['job']==JOB]
    holds=[e for e in ledger['reservations'] if e['job']==JOB]
    require(len(entries)==len(holds)==1 and entries[0]['status']==holds[0]['status']=='complete'
            and holds[0]['open'] is False and abs(entries[0]['estimated_usd']-launch['reservation_max_usd'])<1e-6
            and abs(holds[0]['reserved_usd']-launch['reservation_max_usd'])<1e-6,
            'Exact existing job reservation settlement')
    require(not any(root.rglob('FAILED.json')),'Failure retained; do not accept')
    require(audit['status']=='native_artifacts_passed' and audit['execution']==launch['execution']==EXECUTION
            and review['status']=='approved_native_detail_pilot' and review['execution']==EXECUTION,
            'Bound completed native audit required')
    require(audit['test_pixels_loaded']==0 and sha(root/'review.json')==launch['review_sha256']==audit['review_sha256']
            and audit['source_files_sha256']==json_sha(review['source_files'])
            and audit['cache_manifest_sha256']==review['cache_manifest_sha256']
            and audit['w0_file_sha256']==W0_FILE,'Review/cache/source/W0 bindings')
    require(inv and audit['artifact_inventory_sha256']==json_sha(inv),'Artifact inventory digest')
    for path,value in inv.items():
        rel=PurePosixPath(path)
        require(not rel.is_absolute() and '..' not in rel.parts and len(value)==64,'Safe bound artifact path/hash')
        require(path in remote_inventory and remote_inventory[path]>0,'Missing remote output: '+path)
    require(not any(PurePosixPath(p).name=='FAILED.json' for p in remote_inventory),'Remote failure retained')
    split=audit['split'];ids=split['validation']
    require([len(split[k]) for k in ('train','validation','test_not_loaded')]==[204,36,60]
            and len(set(sum((split[k] for k in ('train','validation','test_not_loaded')),[])))==300,
            'Disjoint204/36/60split')

    def bound(relative):
        path=results/relative
        require(relative in inv and sha(path)==inv[relative],'Changed metadata: '+relative)
        return read(path)

    configs=bound('configs.json');done=bound('TWO_ARMS_COMPLETE.json')
    require([c['arm'] for c in configs]==list(ARMS)==[r['arm'] for r in audit['results']], 'Two ordered native arms')
    require({k:v for k,v in configs[0].items() if k!='arm'}=={k:v for k,v in configs[1].items() if k!='arm'},
            'Matched native configuration')
    require(done['status']=='training_complete_audit_pending' and done['execution']==EXECUTION
            and done['initialization_sha256']==W0 and done['test_pixels_loaded']==0,'Complete two-arm marker')
    rows=[];paired={}
    for index,item in enumerate(audit['results']):
        arm=item['arm'];cfg=configs[index];complete=bound(arm+'/COMPLETE.json')
        require(complete==item['complete']==done['arms'][index] and complete['status']=='complete'
                and complete['completed_epochs']==12 and complete['test_pixels_loaded']==0,'12 completed epochs per arm')
        require(bound(arm+'/config.json')==cfg and complete['config_sha256']==json_sha(cfg)
                and cfg['initialization_sha256']==complete['initialization_sha256']==W0,'Exact W0/config')
        require(cfg['train_ids']==split['train'] and cfg['validation_ids']==ids
                and cfg['test_not_loaded']==split['test_not_loaded'],'Actual split configuration')
        require(all(cfg[k]==v for k,v in review['protocol'].items()) and cfg['steps_per_epoch']==291
                and item['replayed_tensor_batches']==3492,'Reviewed protocol and every-batch replay')
        cutoff=cfg['small_voxel_cutoff_training_only'];require(math.isfinite(cutoff) and cutoff>0,'TRAIN cutoff')
        hist=bound(arm+'/history.json');zero=bound(arm+'/epoch_zero.json')
        require([h['epoch'] for h in hist]==list(range(1,13)) and all(h['steps']==291 for h in hist),'Equal epoch/update counts')
        initial=metric_check(zero,'val',ids,cutoff)['patient_dice']
        candidates=[initial]+[h['val/dice'] for h in hist]
        require(all(math.isfinite(v) for h in hist for v in h.values() if isinstance(v,(int,float))), 'Finite full history')
        require(complete['best_epoch']==candidates.index(max(candidates))
                and abs(complete['best_dice']-max(candidates))<1e-9
                and abs(complete['initial_native_view_dice']-initial)<1e-9
                and abs(complete['final_dice']-candidates[-1])<1e-9,'Initial W0 eligible best/final selection')
        for phase in ('final','best'):
            report=bound(arm+f'/{phase}_metrics.json');audited=item['results'][phase]
            require(all(audited[k]==v for k,v in report.items()),'Audited metric report unchanged')
            values=metric_check(report,phase,ids,cutoff)
            require(abs(values['patient_dice']-complete[phase+'_dice'])<1e-9,'Completion metric parity')
            phase_epoch=12 if phase=='final' else complete['best_epoch']
            require(audited['epoch']==phase_epoch,'Checkpoint epoch evidence')
            infer=item['model_output_verification'][phase]
            require(infer['patients']==36 and infer['atol']==2e-6
                    and math.isfinite(infer['max_absolute_error']) and 0<=infer['max_absolute_error']<=2e-6,
                    'All saved checkpoint outputs re-inferred')
            manifest=bound(arm+f'/qualitative_{phase}.json')
            keys=[(r['patient'],r['slice']) for r in manifest['rows']]
            require(manifest['n_patients']==36 and manifest['n_slices']==len(keys)==len(set(keys))
                    and sorted({pid for pid,z in keys})==sorted(ids),'All unique validation montage rows')
            require(manifest['model_view']==arm and manifest['threshold']==.5
                    and 'source MRI' in manifest['panel_order'][0],'Source-vs-model-input labeling')
            for r in manifest['rows']:require(arm+'/'+r['image'] in inv,'Montage inventory coverage')
            for pid in ids:require(f'{arm}/qualitative/{phase}/{pid}.npz' in inv,'Probability inventory coverage')
            require(f'{arm}/'+('last.pt' if phase=='final' else 'best.pt') in inv,'Saved checkpoint inventory')
            rows.append({'arm':arm,'phase':phase,'epoch':phase_epoch,**values})
            paired[(arm,phase)]=report['patients']
        probes=bound(arm+'/model_input_views.json')
        require([r['patient'] for r in probes['rows']]==ids and probes['arm']==arm,'All actual-input probes')
        for r in probes['rows']:
            for k in ('image','arrays'):require(arm+'/'+r[k] in inv,'Input probe inventory coverage')
    require([r['phase'] for r in audit['paired']]==['best','final'],'Both checkpoint comparisons')
    for row in audit['paired']:
        phase=row['phase'];delta=[b['dice']-a['dice'] for a,b in zip(paired[(ARMS[0],phase)],paired[(ARMS[1],phase)])]
        require(row['control']==ARMS[0] and row['method']==ARMS[1] and row['n_patients']==36
                and abs(row['mean_paired_dice_delta']-average(delta))<1e-9,'Paired Dice arithmetic')
    return {'status':'completed_metadata_verified_not_supervisor_acceptance','execution':EXECUTION,
        'audit_sha256':sha(root/'NATIVE_AUDIT.json'),'artifact_count':len(inv),'metric_rows':rows,
        'app_stopped':True,'reservation_settled':True,'primary_endpoint':'final_epoch12',
        'scope':'Downloaded JSON and cloud output inventory checked. CUDA replay/re-inference remains the bound cloud auditor evidence; actual checkpoints and final acceptance reviewed separately.',
        'limitations':'Native voxel grid; one fold/seed and reused validation; no clinical/generalization claim.'}

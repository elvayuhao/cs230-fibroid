"""One numerical-only own-private W&B publication, after artifact acceptance."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from campaigns.elva_20261127.texture_presentation import load_evidence, OUTPUT

RUN_ID = hashlib.sha256(b'elva_counterfactual_texture_diagnostic_20261201_v1').hexdigest()[:12]
PROJECT = 'elvayu-stanford-university/umd-fibroid'


def tables(evidence):
    s = evidence['summary']
    patient = [[r['patient'],r['dose'],r['mean_raw_contrast'],r['mean_normalized_contrast']]
               for r in s['rows']]
    dispositions = [[c['patient'],c['status'], '; '.join(f"{role}: {v['ineligible']}" for role,v in c['decisions'].items() if 'ineligible' in v)] for c in s['cases']]
    donors = [[c['patient'],role,'ineligible' not in d,d.get('candidate_count'),d.get('dy'),d.get('dx'),d.get('context_mae'),d.get('boundary_before'),d.get('boundary_after')]
              for c in s['cases'] for role,d in c['decisions'].items()]
    compare = [[r['method'],r['dose'],r['n'],r['positive'],r['median_raw_contrast'],r['median_normalized_contrast']] for r in evidence['same_eight_comparison']]
    return {
        'diagnostic/patient_dose': (['patient','dose','raw_contrast','normalized_contrast'],patient),
        'diagnostic/dispositions': (['patient','status','exclusion_reason'],dispositions),
        'diagnostic/donor_metadata': (['patient','role','eligible','candidates','dy','dx','context_MAE','boundary_before','boundary_after'],donors),
        'diagnostic/same_eight_comparison': (['method','dose','n','positive','median_raw_contrast','median_normalized_contrast'],compare)}


def verify_remote(api, evidence):
    run = api.run(PROJECT+'/'+RUN_ID)
    summary = dict(run.summary)
    if run.state != 'finished' or summary.get('audit_sha256') != evidence['audit_sha256'] or summary.get('protected_training_allowed') is not False:
        raise RuntimeError('Remote run state/binding differs')
    counts = {}
    for key,(cols,rows) in tables(evidence).items():
        info = summary[key]
        if (info.get('nrows'),info.get('ncols')) != (len(rows),len(cols)):
            raise RuntimeError('Remote numerical table coverage differs: '+key)
        counts[key] = len(rows)
    history = list(run.scan_history(keys=['dose','contrast/median_raw','contrast/positive_cases']))
    if len(history) != 3:
        raise RuntimeError('Remote dose curve coverage differs')
    for row, expected in zip(sorted(history,key=lambda r:r['dose']),evidence['summary']['aggregates']):
        if row['dose'] != expected['dose'] or abs(row['contrast/median_raw']-expected['median_raw_contrast']) > 1e-12 or row['contrast/positive_cases'] != expected['positive']:
            raise RuntimeError('Remote curve values differ')
    return dict(state=run.state,table_rows=counts,curve_rows=len(history),audit_sha256=evidence['audit_sha256'])


def main():
    evidence = load_evidence()
    receipt = OUTPUT/'publication.json'
    if receipt.exists(): raise RuntimeError('Existing publication intent: inspect, never republish')
    import wandb
    from campaigns.elva_20261127.mean_teacher_wandb import private_project
    private_project()
    os.environ['WANDB_BASE_URL'] = 'https://api.forge.coreweave.com'
    api = wandb.Api(overrides={'base_url':os.environ['WANDB_BASE_URL']},timeout=60)
    if list(api.runs(PROJECT,filters={'name':RUN_ID})):
        raise RuntimeError('Existing remote run identity; no publication')
    record = dict(id=RUN_ID,url=f'https://forge.coreweave.com/wandb/{PROJECT}/runs/{RUN_ID}',status='starting',
                  audit_sha256=evidence['audit_sha256'],medical_images_uploaded=False,new_training=False)
    with receipt.open('x') as stream: json.dump(record,stream,indent=2)
    run = None
    try:
        run = wandb.init(entity='elvayu-stanford-university',project='umd-fibroid',id=RUN_ID,resume='never',
            name='TRAIN texture diagnostic — validity gate remains closed',group='elva_20261201_texture_diagnostic',
            job_type='frozen-diagnostic',dir=str(OUTPUT),config={
                'TRAIN_patients':12,'eligible_patients':8,'excluded_patients':4,'optimizer_updates':0,
                'medical_images_uploaded':False,'test_pixels_loaded':0,'validation_pixels_loaded':0,
                'w0_sha256':evidence['summary']['w0_sha256'],'audit_sha256':evidence['audit_sha256'],
                'protected_training_allowed':False,'limitation':evidence['summary']['caveat']})
        for row in evidence['summary']['aggregates']:
            run.log({'dose':row['dose'],'contrast/median_raw':row['median_raw_contrast'],
                     'contrast/median_normalized':row['median_normalized_contrast'],'contrast/positive_cases':row['positive']})
        run.log({key:wandb.Table(columns=cols,data=rows) for key,(cols,rows) in tables(evidence).items()})
        run.summary.update({'audit_sha256':evidence['audit_sha256'],'protected_training_allowed':False,
                            'medical_images_uploaded':False,'optimizer_updates':0,'full_model_audit_forwards':112})
        run.finish(); run = None
        record['status'] = 'uploaded_pending_readback';receipt.write_text(json.dumps(record,indent=2))
        checked = None
        for attempt in range(3):
            try:
                checked = verify_remote(wandb.Api(overrides={'base_url':os.environ['WANDB_BASE_URL']},timeout=60),evidence);break
            except Exception:
                if attempt == 2: raise
                time.sleep(2)
        with (OUTPUT/'publication_readback.json').open('x') as stream:json.dump(checked,stream,indent=2)
        record['status']='finished_readback_verified';receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record))
    except BaseException as exc:
        record.update(status='failed_no_automatic_retry',error=f'{type(exc).__name__}: {exc}')
        receipt.write_text(json.dumps(record,indent=2))
        if run is not None:run.finish(exit_code=1)
        raise


def readback_only():
    """Inspect an existing run after eventual consistency; never call init/log."""
    evidence=load_evidence()
    prior=json.loads((OUTPUT/'publication.json').read_text())
    if prior['id']!=RUN_ID or prior['audit_sha256']!=evidence['audit_sha256']:
        raise RuntimeError('Existing publication identity differs')
    import wandb
    checked=verify_remote(wandb.Api(overrides={'base_url':'https://api.forge.coreweave.com'},timeout=60),evidence)
    checked.update(status='finished_readback_verified',prior_attempt=prior,
                   note='Original failed immediate readback receipt preserved; no republishing.')
    with (OUTPUT/'publication_readback.json').open('x') as stream:json.dump(checked,stream,indent=2)
    print(json.dumps(checked))


if __name__ == '__main__':
    if sys.argv[1:]==['--readback-only']:readback_only()
    elif len(sys.argv)==1:main()
    else:raise SystemExit('Only --readback-only or no arguments supported')

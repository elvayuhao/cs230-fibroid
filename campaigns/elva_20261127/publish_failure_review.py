"""One numeric-only publication of the local failure/external review."""
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
ROOT=Path(__file__).resolve().parent/'run_outputs/qualitative_review_v1'

def payload():
    d=json.loads((ROOT/'analysis.json').read_text())
    t=json.loads((ROOT/'frozen_threshold_diagnostic.json').read_text())
    e=json.loads((ROOT/'external_audit.json').read_text())
    if len(d['patients'])!=36 or d['anchor']!='stage2_control' or d['n_lesions']!=176:
        raise RuntimeError('Wrong analysis cohort')
    if t['new_training'] or t['default_threshold_unchanged']!=.5 or e['status']!='local_outputs_checked':
        raise RuntimeError('Unaccepted diagnostic/export')
    if t['checkpoint_sha256']!='8c5b9f744e3cce81e0884fd790776f73da297def38d2a997ad7cfecd83314e55':
        raise RuntimeError('Wrong frozen checkpoint')
    for evidence in d['evidence']:
        if hashlib.sha256(Path(evidence['path']).read_bytes()).hexdigest()!=evidence['sha256']:
            raise RuntimeError('Underlying audited evidence changed')
    exported=(ROOT/'dist/external-data.js').read_text()
    manifest=json.loads(exported.removeprefix('window.EXTERNAL=').removesuffix(';'))
    for cohort in manifest['cohorts']:
        saved=ROOT.parent/'fuas'/cohort['id']/'results.json'
        if hashlib.sha256(saved.read_bytes()).hexdigest()!=cohort['report_sha256']:
            raise RuntimeError('External export changed since audit')
    if (e['n_patients'],e['n_slices'])!=(26,638) or not e['no_new_training']:
        raise RuntimeError('Wrong external coverage or new training')
    json.dumps([d,t,e],allow_nan=False)
    return d,t,e

def main():
    d,t,e=payload()
    receipt=ROOT/'publication.json'
    if receipt.exists():raise RuntimeError('Publication intent exists; inspect rather than rerun')
    import wandb
    from campaigns.elva_20261127.mean_teacher_wandb import private_project
    private_project()
    rid=hashlib.sha256(b'elva_failure_external_review_20261201_v1').hexdigest()[:12]
    record={'id':rid,'url':f'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/{rid}',
        'status':'starting','medical_images_uploaded':False,'new_training':False,
        'analysis_sha256':hashlib.sha256((ROOT/'analysis.json').read_bytes()).hexdigest()}
    with receipt.open('x') as f:json.dump(record,f,indent=2)
    os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
    run=None
    try:
        run=wandb.init(entity='elvayu-stanford-university',project='umd-fibroid',id=rid,resume='never',
            group='elva_20261201_failure_review',name='Failure review + frozen FUAS inference (no training)',
            job_type='exploratory-diagnostics',dir=str(ROOT),config={'validation_patients':36,'threshold_unchanged':.5,
            'checkpoint_sha256':t['checkpoint_sha256'],'medical_images_uploaded':False,'new_training':False,
            'limitations':d['limitations']+['No external fibroid GT, no accuracy/Dice','No matched ranking across protocols']})
        patient=wandb.Table(columns=['patient','method','protocol','phase','Dice'])
        for p in d['patients']:
            for m in d['methods']:
                for phase in ['best','final']:patient.add_data(p['id'],m['name'],m['group'],phase,p['metrics'][m['id']][phase])
        errors=wandb.Table(columns=['patient','anchor_Dice','error_pattern','persistent_under_point2','TP','FN','FP','FP_background','FP_wall'])
        for p in d['patients']:
            c=p['display_counts'];errors.add_data(p['id'],p['anchor_dice'],p['failure_type'],p['persistent_low'],c['tp'],c['fn'],c['fp'],p['fp_background'],p['fp_wall'])
        threshold=wandb.Table(columns=['threshold','Dice','component_recall','FP_per_patient','zero_Dice_patients'])
        for r in t['summary']:threshold.add_data(r['threshold'],r['patient_mean_dice'],r['component_recall'],r['fp_per_patient'],len(r['zero_dice_patients']))
        external=wandb.Table(columns=['batch','patient','slice','predicted_pixels','max_sigmoid_uncalibrated','fibroid_GT'])
        for identity in ['external_frozen_v2','external_frozen_batch2_v1']:
            r=json.loads((ROOT.parent/'fuas'/identity/'results.json').read_text())
            for s in r['rows']:external.add_data(identity,s['patient'],s['slice'],s['prediction_pixels'],s['max_score'],'unavailable')
        run.log({'review/patient_method_Dice':patient,'review/persistent_failure_patterns':errors,
            'diagnostic/thresholds_not_selected':threshold,'external/frozen_output_inventory':external,
            'diagnostic/Dice_vs_threshold':wandb.plot.line(threshold,'threshold','Dice',title='Frozen local diagnostic — no threshold selected'),
            'diagnostic/FP_vs_threshold':wandb.plot.line(threshold,'threshold','FP_per_patient',title='False-positive tradeoff — reused validation')})
        run.summary.update({'review/low_Dice_patients':d['n_low'],'review/persistent_low_count':len(d['persistent_low']),
            'review/zero_overlap_positive_slices':d['zero_overlap_positive_slices'],
            'external/total_patients':e['n_patients'],'external/total_slices':e['n_slices'],
            'external/new_patients':12,'external/new_slices':293,'external/Dice_available':False})
        run.finish();record['status']='finished';receipt.write_text(json.dumps(record,indent=2))
        print(json.dumps(record))
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}');receipt.write_text(json.dumps(record,indent=2))
        if run is not None:run.finish(exit_code=1)
        raise

if __name__=='__main__':main()

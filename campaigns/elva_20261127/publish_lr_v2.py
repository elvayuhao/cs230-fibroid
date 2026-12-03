"""Publish accepted LR comparison numbers; no MRI uploads or model mutation."""
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from campaigns.elva_20261127.audit_lr_v2 import EXECUTION,require_complete
from campaigns.elva_20261127.audit_pilot import metric_prefix
from fibroid.experiment import atomic_write_json

OUT=Path(__file__).resolve().parent/'run_outputs'
ENTITY='elvayu-stanford-university';PROJECT='umd-fibroid'


def accepted(output):
    root=output/'remote'/EXECUTION;require_complete(root)
    evidence=root/'LR_AUDIT.json';a=json.loads(evidence.read_text())
    if (a.get('status')!='lr_artifacts_passed' or a.get('execution')!=EXECUTION
            or a.get('primary_endpoint')!='final_epoch_12' or a.get('test_pixels_loaded')!=0
            or a.get('same_container_between_new_arms') is not True
            or [r.get('arm') for r in a.get('arms',[])]!=['lr1e4','lr3e5']
            or [r.get('phase') for r in a.get('paired',[])]!=['final','best']):
        raise RuntimeError('Independent complete LR audit required')
    if any(r['complete']['completed_epochs']!=12 for r in a['arms']):
        raise RuntimeError('Both arms require 12 epochs')
    return root,evidence,a


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import wandb
    root,evidence,a=accepted(OUT);record=root/'publication.json'
    if record.exists():raise RuntimeError('Publication intent exists; inspect, never duplicate blindly')
    digest=hashlib.sha256(evidence.read_bytes()).hexdigest()
    rid=hashlib.sha256(b'elva_lr_diagnostic_v2_audited').hexdigest()[:12]
    receipt={'id':rid,'url':f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{rid}',
             'audit_sha256':digest,'status':'starting','medical_images_uploaded':False}
    with record.open('x') as f:json.dump(receipt,f,indent=2)
    os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
    run=None
    try:
        run=wandb.init(entity=ENTITY,project=PROJECT,id=rid,resume='never',dir=str(root),
            name='Learning rate — audited 1e-4 vs 3e-5',group='elva_20261129_'+EXECUTION,
            job_type='independent-lr-audit',config={'execution':EXECUTION,'audit_sha256':digest,
                'primary_endpoint':'final_epoch_12','fold':0,'seed':0,'validation_patients':36,
                'test_pixels_loaded':0,'limitations':a['limitations'],'medical_images_uploaded':False})
        metrics=wandb.Table(columns=['arm','checkpoint','Dice','component_recall','small_voxel_proxy_recall',
                                    'FP_per_patient','predicted_foreground','GT_foreground','epoch'])
        patients=wandb.Table(columns=['arm','checkpoint','patient','Dice','FP_components','predicted_foreground'])
        streams={};fig,ax=plt.subplots(figsize=(8,4.8))
        for item in a['arms']:
            arm=item['arm'];h=json.loads((root/'results'/arm/'history.json').read_text());streams[arm]=h
            ax.plot([0]+[r['epoch'] for r in h],[item['complete']['w0_parity_dice']]+[r['val/dice'] for r in h],label=arm,marker='.')
            for phase in ('final','best'):
                r=item['results'][phase];s=r['summary'];pre=metric_prefix(s,phase)
                keys=['patient_dice','lesion_recall','small_voxel_proxy_recall','false_positives_per_patient',
                      'mean_foreground_fraction_pred','mean_foreground_fraction_gt']
                values=[s[f'{pre}/{k}'] for k in keys]
                metrics.add_data(arm,phase,*values,12 if phase=='final' else item['complete']['best_epoch'])
                for key,v in zip(keys,values):run.summary[f'{arm}/{phase}/{key}']=v
                for patient in r['patients']:
                    patients.add_data(arm,phase,patient['id'],patient['dice'],patient['false_positives'],patient['foreground_fraction_pred'])
        ax.set(xlabel='Additional epoch (0 = identical W0)',ylabel='Validation patient-mean Dice',
               ylim=(0,1),xlim=(0,12),title='Learning-rate diagnostic · final epoch primary · one fold/seed')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        chart=root/'audited_dice_curves.png';fig.savefig(chart,dpi=180);plt.close(fig)
        paired=wandb.Table(columns=['control','method','checkpoint','mean_Dice_delta','exploratory_95_low','exploratory_95_high'])
        for r in a['paired']:paired.add_data(r['control'],r['method'],r['phase'],r['mean_paired_dice_delta'],*r['exploratory_patient_bootstrap_95'])
        run.define_metric('epoch');run.define_metric('learning/*',step_metric='epoch')
        for epoch in range(13):
            row={'epoch':epoch}
            for item in a['arms']:
                arm=item['arm']
                if epoch==0:row[f'learning/{arm}/val/dice']=item['complete']['w0_parity_dice']
                else:
                    for key in ['val/dice','val/lesion_recall','val/small_voxel_proxy_recall','val/false_positives_per_patient','train/loss']:
                        row[f'learning/{arm}/{key}']=streams[arm][epoch-1][key]
            run.log(row)
        run.log({'comparison/metrics':metrics,'comparison/paired_patients':patients,
                 'comparison/paired_deltas':paired,'comparison/Dice_curves':wandb.Image(str(chart))})
        artifact=wandb.Artifact('lr-v2-independent-audit',type='validation-evidence');artifact.add_file(str(evidence));run.log_artifact(artifact)
        run.summary['independent_lr_audit_passed']=True
        run.summary['interpretation']='Final epoch primary. Jointly inspect Dice, recall and false positives; one fold/seed and repeated validation reuse cannot establish generalization.'
        run.finish();receipt['status']='finished';atomic_write_json(record,receipt);print(json.dumps(receipt))
    except BaseException as exc:
        receipt.update(status='failed',error=f'{type(exc).__name__}: {exc}');atomic_write_json(record,receipt)
        if run is not None:run.finish(exit_code=1)
        raise


if __name__=='__main__':main()

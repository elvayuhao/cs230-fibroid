"""Publish accepted two-arm recovery numbers; never train or upload MRI images."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from campaigns.elva_20261127.audit_pilot import metric_prefix
from fibroid.experiment import atomic_write_json

OUT=Path(__file__).resolve().parent/'run_outputs'
EXECUTION='rsc_recovery_v2'
ENTITY='elvayu-stanford-university'
PROJECT='umd-fibroid'


def resolve_recovery(output):
    root=output/'remote'/EXECUTION
    evidence=root/'RECOVERY_AUDIT.json'
    audit=json.loads(evidence.read_text())
    if (audit.get('status')!='recovery_artifacts_passed' or audit.get('execution')!=EXECUTION or
        audit.get('protocol')!='paired_repair_v2' or audit.get('control',{}).get('arm')!='control' or
        [a.get('arm') for a in audit.get('arms',[])]!=['rsc_continuous','rsc_schedule'] or
        audit.get('test_pixels_loaded')!=0 or (root/'FAILED.json').exists()):
        raise RuntimeError('Complete two-arm recovery audit required')
    for path in (root/'RECOVERY_COMPLETE.json', root/'results/RECOVERY_COMPLETE.json'):
        done=json.loads(path.read_text())
        if done.get('status')!='complete' or done.get('execution')!=EXECUTION:
            raise RuntimeError('Recovery completion required')
    entries=[audit['control']]+audit['arms']
    for a in entries:
        if a['complete']['completed_epochs']!=12:
            raise RuntimeError('Equal completed epochs required')
    return root,evidence,audit,entries


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import wandb
    root,evidence,audit,entries=resolve_recovery(OUT)
    record=root/'publication.json'
    if record.exists():raise RuntimeError('Publication already attempted; inspect rather than duplicate')
    digest=hashlib.sha256(evidence.read_bytes()).hexdigest()
    runid=hashlib.sha256(b'elva_20261129_rsc_recovery_v2_audited').hexdigest()[:12]
    os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
    provenance={'id':runid,'url':f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{runid}',
                'audit_sha256':digest,'status':'starting','medical_images_uploaded':False}
    # Exclusive local intent is recorded before any external write; no silent retries.
    with record.open('x') as f:json.dump(provenance,f,indent=2)
    run=None
    try:
        run=wandb.init(entity=ENTITY,project=PROJECT,id=runid,resume='never',
            name='RSC recovery v2 — audited control comparison',group='elva_20261129_rsc_recovery_v2',
            job_type='independent-recovery-audit',dir=str(root),
            config={'execution':EXECUTION,'audit_sha256':digest,'fold':0,'seed':0,
                    'validation_patients':36,'test_pixels_loaded':0,
                    'same_container_as_parent':False,'limitations':audit['limitations'],
                    'medical_images_uploaded':False})
        metrics=wandb.Table(columns=['arm','checkpoint','Dice','component_recall','small_voxel_proxy_recall',
                                    'FP_per_patient','predicted_foreground_fraction','GT_foreground_fraction','epoch'])
        patients=wandb.Table(columns=['arm','checkpoint','patient','Dice','FP_components','predicted_foreground_fraction'])
        streams={};fig,ax=plt.subplots(figsize=(8,4.8))
        for entry in entries:
            arm=entry['arm']
            folder=OUT/'remote/paired_repair_v2/results/control' if arm=='control' else root/'results'/arm
            history=json.loads((folder/'history.json').read_text());streams[arm]=history
            ax.plot([0]+[h['epoch'] for h in history],[entry['complete']['w0_parity_dice']]+[h['val/dice'] for h in history],label=arm,marker='.',linewidth=1.5)
            for phase in ('best','final'):
                result=entry['results'][phase];summary=result['summary'];prefix=metric_prefix(summary,phase)
                keys=['patient_dice','lesion_recall','small_voxel_proxy_recall','false_positives_per_patient',
                      'mean_foreground_fraction_pred','mean_foreground_fraction_gt']
                values=[summary[f'{prefix}/{k}'] for k in keys]
                metrics.add_data(arm,phase,*values,entry['complete']['best_epoch'] if phase=='best' else 12)
                for k,v in zip(keys,values):run.summary[f'{arm}/{phase}/{k}']=v
                for p in result['patients']:
                    patients.add_data(arm,phase,p['id'],p['dice'],p['false_positives'],p['foreground_fraction_pred'])
        ax.axvspan(3.5,9.5,alpha=.08,color='gray',label='Scheduled RSC active (epochs 4–9)')
        ax.set(xlabel='Additional epoch (0 = shared W0)',ylabel='Validation patient-mean Dice',
               ylim=(0,1),xlim=(0,12),title='RSC recovery vs archived control · one fold / seed')
        ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
        chart=root/'audited_dice_curves.png';fig.savefig(chart,dpi=180);plt.close(fig)
        paired=wandb.Table(columns=['control','method','checkpoint','mean_Dice_delta','exploratory_95_low','exploratory_95_high'])
        for p in audit['paired']:
            paired.add_data(p['control'],p['method'],p['phase'],p['mean_paired_dice_delta'],*p['exploratory_patient_bootstrap_95'])
        run.define_metric('epoch');run.define_metric('learning/*',step_metric='epoch')
        for epoch in range(13):
            row={'epoch':epoch}
            for entry in entries:
                arm=entry['arm']
                if epoch==0:row[f'learning/{arm}/val/dice']=entry['complete']['w0_parity_dice']
                else:
                    for k in ['val/dice','val/lesion_recall','val/small_voxel_proxy_recall','val/false_positives_per_patient','train/loss']:
                        row[f'learning/{arm}/{k}']=streams[arm][epoch-1][k]
            run.log(row)
        run.log({'comparison/metrics':metrics,'comparison/paired_patients':patients,
                 'comparison/paired_deltas':paired,'comparison/Dice_curves':wandb.Image(str(chart))})
        artifact=wandb.Artifact('rsc-recovery-v2-independent-audit',type='validation-evidence')
        artifact.add_file(str(evidence));run.log_artifact(artifact)
        run.summary['independent_recovery_audit_passed']=True
        run.summary['parent_five_arm_completion']=False
        run.summary['interpretation']='No established benefit. Scheduled best epoch 3 precedes RSC; different-container recovery, one fold/seed, repeated validation selection.'
        run.finish();provenance['status']='finished';atomic_write_json(record,provenance)
        print(json.dumps(provenance))
    except BaseException as exc:
        provenance.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        atomic_write_json(record,provenance)
        if run is not None:run.finish(exit_code=1)
        raise


if __name__=='__main__':main()

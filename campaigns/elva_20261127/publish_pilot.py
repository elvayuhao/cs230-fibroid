"""Publish an already-audited numerical comparison, never train or upload MRIs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from campaigns.elva_20261127.audit_pilot import PILOTS, metric_prefix, read
from fibroid.paired_continuation import ARMS as PAIRED_ARMS

HERE=Path(__file__).resolve().parent
ENTITY='elvayu-stanford-university'
PROJECT='umd-fibroid'
PUBLISH_PILOTS={**PILOTS,'paired_repair_v2':list(PAIRED_ARMS)}

def resolve_audited_pilot(output, pilot):
    if pilot not in PUBLISH_PILOTS:
        raise RuntimeError('Unsupported pilot')
    root=output/'remote'/pilot
    evidence=root/'AUDIT_PASSED.json'
    audit=read(evidence)
    if (audit.get('status')!='passed' or audit.get('pilot')!=pilot or
        [r['arm'] for r in audit.get('arms',[])]!=PUBLISH_PILOTS[pilot]):
        raise RuntimeError('Complete independent audit required')
    run_root=root/'results' if pilot=='paired_repair_v2' else root
    return root,run_root,evidence,audit

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',choices=PUBLISH_PILOTS,required=True)
    args=parser.parse_args()
    root,run_root,evidence,audit=resolve_audited_pilot(HERE/'run_outputs',args.pilot)
    record=root/'publication.json'
    if record.exists():raise RuntimeError('Publication record exists; inspect instead of duplicating')
    digest=hashlib.sha256(evidence.read_bytes()).hexdigest()
    runid=hashlib.sha256(f'elva_20261127_{args.pilot}_audited'.encode()).hexdigest()[:12]
    os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
    run=wandb.init(entity=ENTITY,project=PROJECT,id=runid,resume='never',
        name=f'{args.pilot} — audited comparison',group=f'elva_20261127_{args.pilot}',
        job_type='independent-validation-audit',dir=str(root),
        config={'audit_sha256':digest,'pilot':args.pilot,'fold':0,'seed':0,
                'split':'validation only','n_patients':36,'test_pixels_loaded':0,
                'limitations':audit['limitations'],'medical_images_uploaded_by_this_script':False})
    provenance={'id':run.id,'url':f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{run.id}',
                'sdk_url':run.url,'audit_sha256':digest,'status':'publishing'}
    record.write_text(json.dumps(provenance,indent=2))
    try:
        cols=['arm','checkpoint','Dice','component_recall','small_voxel_proxy_recall',
              'FP_per_patient','predicted_foreground_fraction','GT_foreground_fraction','epoch']
        metrics=wandb.Table(columns=cols)
        patients=wandb.Table(columns=['arm','checkpoint','patient','Dice','FP_components','predicted_foreground_fraction'])
        fig,ax=plt.subplots(figsize=(8,4.8))
        streams={}
        for arm in audit['arms']:
            name=arm['arm'];history=read(run_root/name/'history.json');streams[name]=history
            ax.plot([0]+[r['epoch'] for r in history],
                    [arm['complete']['w0_parity_dice']]+[r['val/dice'] for r in history],label=name,marker='.',linewidth=1.6)
            for phase in ['best','final']:
                result=arm['results'][phase];summary=result['summary'];prefix=metric_prefix(summary,phase)
                keys=['patient_dice','lesion_recall','small_voxel_proxy_recall',
                      'false_positives_per_patient','mean_foreground_fraction_pred','mean_foreground_fraction_gt']
                values=[summary[f'{prefix}/{k}'] for k in keys]
                metrics.add_data(name,phase,*values,arm['complete']['best_epoch'] if phase=='best' else 12)
                for k,v in zip(keys,values):run.summary[f'{name}/{phase}/{k}']=v
                for p in result['patients']:
                    patients.add_data(name,phase,p['id'],p['dice'],p['false_positives'],p['foreground_fraction_pred'])
        ax.set(xlabel='Additional epoch (0 = shared W0)',ylabel='Validation patient-mean Dice',ylim=(0,1),xlim=(0,12),
               title=('Paired repair v2 — one validation fold, one seed' if args.pilot=='paired_repair_v2'
                      else 'Matched sampling/continuation pilot — one fold, one seed'))
        ax.grid(alpha=.25);ax.legend();fig.tight_layout()
        chart=root/'audited_dice_curves.png';fig.savefig(chart,dpi=180);plt.close(fig)
        paired=wandb.Table(columns=['control','method','checkpoint','mean_Dice_delta','exploratory_95_low','exploratory_95_high'])
        for pair in audit['paired']:
            interval=pair.get('exploratory_patient_bootstrap_95',[None,None])
            paired.add_data(pair['control'],pair['method'],pair['phase'],pair['mean_paired_dice_delta'],*interval)
        run.define_metric('epoch');run.define_metric('learning/*',step_metric='epoch')
        for index in range(12):
            row={'epoch':index+1}
            for arm,history in streams.items():
                for key in ['val/dice','val/lesion_recall','val/small_voxel_proxy_recall','val/false_positives_per_patient','train/loss']:
                    row[f'learning/{arm}/{key}']=history[index][key]
            run.log(row)
        run.log({'comparison/metrics':metrics,'comparison/paired_patients':patients,
                 'comparison/paired_deltas':paired,'comparison/Dice_curves':wandb.Image(str(chart))})
        artifact=wandb.Artifact(f'{args.pilot}-independent-audit',type='validation-evidence')
        artifact.add_file(str(evidence));run.log_artifact(artifact)
        run.summary['independent_audit_passed']=True
        run.summary['interpretation']='Exploratory validation selection; not clinical evidence or a generalization claim.'
        run.finish()
        provenance['status']='finished';record.write_text(json.dumps(provenance,indent=2))
        print(json.dumps(provenance))
    except BaseException as exc:
        provenance.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        record.write_text(json.dumps(provenance,indent=2));run.finish(exit_code=1);raise

if __name__=='__main__':main()

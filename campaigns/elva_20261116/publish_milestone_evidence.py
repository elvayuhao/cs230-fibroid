"""Publish a new analysis-only W&B gallery; never mutate source training runs."""
import os,json
from pathlib import Path
import wandb
R=Path(__file__).resolve().parent/'run_outputs'
D=R/'milestone_v1'
if (D/'publication_receipt.json').exists():raise SystemExit('Already published: refuse duplicate')
os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
j=json.loads((D/'wandb_snapshot.json').read_text())
rows=[[r['id'],r['name'],r['state'],len(r['history'])] for r in j['runs']]
run=wandb.init(entity='elvayu-stanford-university',project='umd-fibroid',job_type='analysis',name='milestone_v1_verified_evidence_gallery',group='elva_20261116_milestone',dir=str(D),config={'analysis_only':True,'source_run_count':24,'new_training':False,'snapshot_utc':j['retrieved_utc']})
run.log({'inventory':wandb.Table(columns=['run_id','name','state','history_rows'],data=rows)})
plots=list(D.glob('*curves.png'))+list(D.glob('*all_metrics*.png'))+[R/'stage2_verified'/'learning_curves.png',R/'stage2_verified'/'paired_patient_dice.png',R/'stage2_verified'/'best_matched_overlays.png',R/'stage2_verified'/'final_matched_overlays.png',R/'elva_campaign_20261116'/'pilot_comparison.png',R/'elva_campaign_20261116'/'bn_recalibration_v1'/'bn_recalibration_v1'/'bn_comparison.png',R/'stage3_qc_v1'/'independent_analysis'/'qc_dashboard.png']
for p in plots:
    assert p.exists(),p
    run.log({'evidence/'+p.stem:wandb.Image(str(p),caption='Verified export: '+p.name+'; no new training')})
run.log({'stage3a_all_cases':[wandb.Image(str(p),caption=p.stem+'; training-only hypothetical edits') for p in sorted((R/'stage3_qc_v1'/'independent_analysis').glob('*_zoom.png'))]})
art=wandb.Artifact('milestone-v1-evidence',type='analysis')
art.add_file(str(D/'wandb_snapshot.json'))
run.log_artifact(art)
rid=run.id;run.finish()
api=wandb.Api(overrides={'base_url':'https://api.forge.coreweave.com'})
remote=api.run('elvayu-stanford-university/umd-fibroid/'+rid)
files=list(remote.files())
receipt={'run_id':rid,'url':'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/'+rid,'state':remote.state,'remote_file_count':len(files),'source_runs':24,'plot_files':len(plots),'zoom_panels':12}
(D/'publication_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2))

"""Publish train-only resolution audit statistics, not a segmentation experiment."""
from pathlib import Path
import json
import wandb

ROOT=Path(__file__).resolve().parent/'run_outputs/native_resolution_audit'
def main():
    marker=ROOT/'wandb.json'
    if marker.exists():raise RuntimeError('Audit already published')
    audit=json.loads((ROOT/'audit.json').read_text())
    assert audit['status']=='complete' and audit['test_pixels_loaded']==0
    run=wandb.init(entity='elvayu-stanford-university',project='umd-fibroid',group='elva_20261127_resolution',
        name='native-label-retention-audit-12-train',job_type='data_audit',dir=str(ROOT),
        config={k:v for k,v in audit.items() if k!='patients'},settings=wandb.Settings(base_url='https://api.forge.coreweave.com'))
    table=wandb.Table(columns=['train_patient','native_X','native_Y','native_slices','native_components','completely_lost_after_cache256'])
    for p in audit['patients']:
        table.add_data(p['patient'],*p['image_shape_xyz'],p['native_components'],p['lost_components'])
    run.log({'resolution/patients':table,'resolution/native_components':audit['native_components'],
        'resolution/lost_components':audit['completely_lost_components'],'resolution/audited_train_patients':audit['n_patients']})
    artifact=wandb.Artifact(f'native-audit-{run.id}',type='data-audit');artifact.add_file(str(ROOT/'audit.json'));run.log_artifact(artifact)
    marker.write_text(json.dumps({'id':run.id,'url':f'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/{run.id}'},indent=2))
    run.finish()

if __name__=='__main__':main()

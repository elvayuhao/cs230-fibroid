"""Upload only 14 central frames whose input contact sheet was visually reviewed."""
from pathlib import Path
import json
import wandb

ROOT=Path(__file__).resolve().parent/'run_outputs/fuas/external_frozen_v2'
def main():
    marker=ROOT/'reviewed_images_published.json'
    if marker.exists():raise RuntimeError('Already published; no duplicate write')
    results=json.loads((ROOT/'results.json').read_text())
    meta=json.loads((ROOT/'wandb.json').read_text())
    rows=[]
    for pid in results['patient_ids']:
        items=[r for r in results['rows'] if r['patient']==pid]
        rows.append(items[len(items)//2])
    run=wandb.init(entity='elvayu-stanford-university',project='umd-fibroid',id=meta['id'],resume='must',
        dir=str(ROOT),settings=wandb.Settings(base_url='https://api.forge.coreweave.com'))
    table=wandb.Table(columns=['patient','slice','input_prediction_score','ground_truth'])
    for row in rows:
        table.add_data(row['patient'],row['slice'],wandb.Image(str(ROOT/row['image']),
            caption='External FUAS: input | prediction | uncalibrated score; no reference mask; not diagnosis'),'unavailable')
    run.log({'external/reviewed_central_frames':table})
    run.summary['external/visually_reviewed_frames_uploaded']=len(rows)
    run.summary['external/all_selected_outputs_local']=True
    run.finish()
    marker.write_text(json.dumps({'n_frames':len(rows),'frames':[{'patient':r['patient'],'slice':r['slice']} for r in rows],
        'privacy_review':'No visible direct identifiers in the predeclared central-frame contact sheet; not all-frame OCR verification',
        'wandb_run':meta['id'],'all_345_images_uploaded':False},indent=2))

if __name__=='__main__':main()

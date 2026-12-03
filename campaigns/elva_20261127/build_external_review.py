"""Audit saved local external exports and build a separate qualitative viewer."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE/'run_outputs/fuas'
DEST=HERE/'run_outputs/qualitative_review_v1/dist'

def validate_export(root):
    report=json.loads((root/'results.json').read_text())
    if report['status']!='complete_qualitative_only' or report['ground_truth_available'] is not False:
        raise ValueError('Not a completed unlabeled qualitative export')
    if report['n_slices']!=len(report['rows']) or report['n_patients']!=len(set(report['patient_ids'])):
        raise ValueError('Wrong output coverage')
    seen=set()
    for pid in report['patient_ids']:
        rows=sorted([r for r in report['rows'] if r['patient']==pid],key=lambda r:r['slice'])
        with np.load(root/f'{pid}.npz',allow_pickle=False) as d:
            probs=d['probability'];inputs=d['inputs']
        if probs.shape!=inputs.shape or probs.shape!=(len(rows),256,256):raise ValueError('Wrong volume geometry')
        if not np.isfinite(probs).all() or not np.isfinite(inputs).all() or probs.min()<0 or probs.max()>1:
            raise ValueError('Nonfinite/out-of-range output')
        for r,prob in zip(rows,probs):
            key=(pid,r['slice'])
            if key in seen or r['ground_truth'] is not None:raise ValueError('Duplicate/fabricated GT')
            seen.add(key)
            if int((prob>=.5).sum())!=r['prediction_pixels'] or abs(float(prob.max())-r['max_score'])>1e-7:
                raise ValueError('Saved probability inventory mismatch')
            with Image.open(root/r['image']) as im:
                im.load()
                if im.size!=(768,256):raise ValueError('Incorrect panel dimensions')
    return report

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    cohorts=[]
    for identity,name in [('external_frozen_batch2_v1','新增12位 · 293切片'),('external_frozen_v2','之前14位 · 345切片')]:
        root=ROOT/identity;r=validate_export(root)
        cohorts.append({'id':identity,'name':name,'report':r,'prefix':os.path.relpath(root,DEST)+'/',
            'report_sha256':hashlib.sha256((root/'results.json').read_bytes()).hexdigest()})
    a,b=cohorts
    if set(a['report']['patient_ids']) & set(b['report']['patient_ids']):raise ValueError('Reused external patients')
    if {r['source_sha256'] for r in a['report']['rows']} & {r['source_sha256'] for r in b['report']['rows']}:
        raise ValueError('Exact image duplicate across reviewed cohorts')
    manifest={'status':'local_outputs_checked','n_patients':sum(c['report']['n_patients'] for c in cohorts),
        'n_slices':sum(c['report']['n_slices'] for c in cohorts),'cohorts':cohorts,
        'no_new_training':True,'no_new_cloud_gpu':True,'clinical_accuracy_unknown':True}
    (DEST/'external-data.js').write_text('window.EXTERNAL='+json.dumps(manifest,allow_nan=False)+';')
    (DEST.parent/'external_audit.json').write_text(json.dumps({k:v for k,v in manifest.items() if k!='cohorts'},indent=2))
    for name in ['external.html','external.js']:shutil.copyfile(HERE/'review_dashboard'/name,DEST/name)
    print(json.dumps({k:v for k,v in manifest.items() if k!='cohorts'}))

if __name__=='__main__':main()

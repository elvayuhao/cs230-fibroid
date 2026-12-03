"""Bounded local-only frozen inference on previously unreviewed FUAS patients.

No optimizer, cloud call, W&B upload, GT inference, or test-set tuning.
Patient selection uses IDs and source hashes only, before seeing predictions.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from fibroid.model import UNet

ROOT = Path(__file__).resolve().parent / "run_outputs/fuas"
OUT = ROOT / "external_frozen_batch2_v1"
CKPT = REPO / "campaigns/elva_20261116/run_outputs/stage2_downloads/control/standard_control_s1_f0_1479f0ea9c5743e8/fold0/best.pt"
EXPECTED_CKPT = "8c5b9f744e3cce81e0884fd790776f73da297def38d2a997ad7cfecd83314e55"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def select_cases(inventory, previous, n=12):
    old_ids = set(previous['patient_ids'])
    old_hashes = {r['source_sha256'] for r in previous['rows']}
    candidates = {}
    for r in inventory['images']:
        if r['modality'] == 'T2WI' and r['patient'] not in old_ids:
            candidates.setdefault(r['patient'], []).append(r)
    selected, used = [], set(old_hashes)
    for pid in sorted(candidates):
        rows = sorted(candidates[pid], key=lambda r: r['index'])
        hashes = [r['sha256'] for r in rows]
        if len(set(hashes)) != len(hashes) or used.intersection(hashes):
            continue
        if len({tuple(r['size']) for r in rows}) != 1:
            continue
        selected.extend(rows); used.update(hashes)
        if len({r['patient'] for r in selected}) == n:
            break
    if len({r['patient'] for r in selected}) != n:
        raise ValueError('Insufficient distinct unused, consistent T2WI patients')
    return selected

def preprocess(volume):
    a = np.asarray(volume, np.float32)
    if a.ndim != 3 or not np.isfinite(a).all() or a.std() < 1e-6:
        raise ValueError('Invalid/constant source stack')
    lo, hi = np.percentile(a, [.5, 99.5])
    a = np.clip(a, lo, hi)
    a = ((a-a.mean())/(a.std()+1e-6)).astype(np.float32)
    return F.interpolate(torch.from_numpy(a)[:, None], size=(256,256), mode='bilinear', antialias=True)

def main():
    if OUT.exists():
        raise RuntimeError('New output identity already exists; never overwrite or implicit rerun')
    if sha(CKPT) != EXPECTED_CKPT or shutil.disk_usage(ROOT).free < 6*1024**3:
        raise RuntimeError('Checkpoint/disk preflight failed')
    inv = json.loads((ROOT/'inventory.json').read_text())
    previous = json.loads((ROOT/'external_frozen_v2/results.json').read_text())
    selected = select_cases(inv, previous)
    # Validate every source path/hash before any image decode or output mutation.
    for row in selected:
        p = ROOT/row['path']
        if p.is_symlink() or not p.resolve().is_relative_to((ROOT/'extracted').resolve()) or sha(p) != row['sha256']:
            raise RuntimeError('Source integrity/path mismatch')
    OUT.mkdir()
    plan = {'selection':'First12 sorted unused T2WI patients; exclude exact image duplicates within/across old/new cohort; no prediction-based selection',
        'patient_ids':sorted({r['patient'] for r in selected}), 'source_rows':selected,
        'checkpoint_sha256':EXPECTED_CKPT, 'training':False, 'ground_truth_available':False,
        'paid_cloud_jobs':0, 'images_uploaded':False}
    (OUT/'PREDECLARED.json').write_text(json.dumps(plan, indent=2))
    try:
        torch.set_num_threads(4)
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        model = UNet(1).to(device).eval()
        ck = torch.load(CKPT, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        started=time.time(); rows=[]
        for pid in plan['patient_ids']:
            if time.time()-started > 1200:
                raise RuntimeError('Local20minute inference bound reached; preserve partial output')
            scans=[r for r in selected if r['patient']==pid]
            raw=np.stack([np.array(Image.open(ROOT/r['path']).convert('L'),np.float32) for r in scans])
            inputs=preprocess(raw)
            with torch.inference_mode():
                probs=torch.cat([model(b.to(device)).sigmoid()[:,0].cpu() for b in inputs.split(8)]).numpy()
            if not np.isfinite(probs).all() or probs.min()<0 or probs.max()>1:
                raise RuntimeError('Invalid probabilities')
            np.savez_compressed(OUT/f'{pid}.npz', probability=probs, inputs=inputs[:,0].numpy())
            # Actual normalized network input, displayed with fixed per-stack window.
            x=inputs[:,0].numpy();lo,hi=x.min(),x.max()
            gray=np.rint(255*(x-lo)/max(float(hi-lo),1e-6)).clip(0,255).astype(np.uint8)
            for j,(scan,prob) in enumerate(zip(scans,probs)):
                rgb=np.repeat(gray[j,...,None],3,axis=-1);pred=prob>=.5
                overlay=rgb.copy();overlay[pred]=(.45*rgb[pred]+.55*np.array([255,205,35])).astype(np.uint8)
                heat=(.5*rgb+.5*255*np.stack([prob,np.zeros_like(prob),1-prob],axis=-1)).astype(np.uint8)
                name=f'{pid}_{scan["index"]:03d}.jpg'
                Image.fromarray(np.concatenate([rgb,overlay,heat],axis=1)).save(OUT/name,quality=91)
                rows.append({'patient':pid,'slice':scan['index'],'image':name,'prediction_pixels':int(pred.sum()),
                    'max_score':float(prob.max()),'source_sha256':scan['sha256'],'ground_truth':None})
            print(f'EXTERNAL NEW {pid}: {len(scans)} slices; GT unavailable',flush=True)
        if sha(CKPT)!=EXPECTED_CKPT or any(not torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items()):
            raise RuntimeError('Frozen checkpoint/model changed')
        report={k:v for k,v in plan.items() if k!='source_rows'}
        report.update(status='complete_qualitative_only', model='Stage2 control best epoch8', device=str(device),
            cohort='FUAS (different cohort from UMD), additional local subset',
            source_url='https://doi.org/10.6084/m9.figshare.32508117',license='CC BY4.0',
            n_patients=len(plan['patient_ids']),n_slices=len(rows),threshold=.5,rows=rows,
            elapsed_seconds=time.time()-started,model_unchanged=True,
            panel_order=['Actual model input (display window)','Prediction yellow','Uncalibrated sigmoid score blue0/red1'],
            preprocessing='T2WI JPEG, per-patient .5/99.5 clipping and z-score, bilinear256x256; aspect ratio warped to match source model. No orientation correction or tuning.',
            limitations=['No fibroid pixel GT: no Dice/accuracy/recall','JPEG not raw MRI; sequence/orientation from folder unverified',
                'Prediction-independent new subset, but reviewed cases become development data, not future untouched external test',
                'Exact duplicate checks do not establish patient independence across institutions',
                'All images stay local; no all-frame privacy certification or cloud upload','Research only, not clinical diagnosis'])
        (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        print(json.dumps({k:report[k] for k in ['status','n_patients','n_slices','elapsed_seconds','device']}))
    except BaseException as exc:
        (OUT/'FAILED.json').write_text(json.dumps({'type':type(exc).__name__,'error':str(exc)}))
        raise

if __name__=='__main__': main()

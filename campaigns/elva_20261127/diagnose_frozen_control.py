"""Local frozen checkpoint diagnostics, not threshold selection or training."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image, ImageDraw
import torch
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from fibroid.model import UNet
from fibroid.metrics import dice_score, lesion_scores, false_positive_counts
HERE=Path(__file__).resolve().parent
OUT=HERE/'run_outputs/qualitative_review_v1'
OLD=HERE.parent/'elva_20261116/run_outputs'
HIST=OLD/'results_browser_20261124'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    target=OUT/'frozen_threshold_diagnostic.json'
    if target.exists():raise RuntimeError('Preserve existing diagnosis; no implicit rerun')
    ckpt=next((OLD/'stage2_downloads/control').glob('*/fold0/best.pt'))
    expected='8c5b9f744e3cce81e0884fd790776f73da297def38d2a997ad7cfecd83314e55'
    if sha(ckpt)!=expected:raise RuntimeError('Wrong frozen checkpoint')
    manifest=json.loads((HIST/'full_validation_export.json').read_text())
    analysis=json.loads((OUT/'analysis.json').read_text());thresholds=[.1,.3,.5]
    model=UNet(1).eval();model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=False)['model'])
    state={k:v.clone() for k,v in model.state_dict().items()}
    device='mps' if torch.backends.mps.is_available() else 'cpu';model.to(device);torch.set_num_threads(4)
    records=[];delta=[]
    for p in manifest['patients']:
        pid=p['id'];path=HIST/'validation_cache'/f'{pid}.npz'
        if sha(path)!=next(c['sha256'] for c in manifest['cache'] if c['id']==pid):raise RuntimeError('Cache changed')
        with np.load(path,allow_pickle=False) as d:x=d['image'].astype(np.float32);gt=d['mask']==3
        with torch.inference_mode():probs=torch.cat([model(b.to(device)).sigmoid()[:,0].cpu() for b in torch.from_numpy(x)[:,None].split(8)]).numpy()
        if not np.isfinite(probs).all():raise RuntimeError('Nonfinite')
        gap=abs(dice_score(probs>=.5,gt)-p['models']['control']['saved_patient_dice']);delta.append(gap)
        if gap>.005:raise RuntimeError('Material backend mismatch; no diagnostic conclusion')
        lesions=lesion_scores(probs,gt);fps=false_positive_counts(probs,gt,thresholds)
        for t,fp in zip(thresholds,fps):
            records.append({'patient':pid,'threshold':t,'dice':dice_score(probs>=t,gt),'false_positives':fp,
                'detected':sum(score>=t for _,score in lesions),'n_lesions':len(lesions),
                'gt_voxels':int(gt.sum()),'pred_voxels':int((probs>=t).sum())})
    if sha(ckpt)!=expected or any(not torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items()):raise RuntimeError('Frozen model changed')
    summary=[]
    for t in thresholds:
        rs=[r for r in records if r['threshold']==t]
        summary.append({'threshold':t,'patient_mean_dice':float(np.mean([r['dice'] for r in rs])),
            'component_recall':sum(r['detected'] for r in rs)/sum(r['n_lesions'] for r in rs),
            'fp_per_patient':float(np.mean([r['false_positives'] for r in rs])),
            'zero_dice_patients':[r['patient'] for r in rs if r['dice']==0]})
    target.write_text(json.dumps({'status':'local_frozen_diagnostic_complete','checkpoint_sha256':expected,
        'thresholds':thresholds,'default_threshold_unchanged':.5,'new_training':False,'device':device,
        'max_backend_patient_dice_delta':max(delta),'summary':summary,'patients':records,
        'note':'Exploratory reused-validation diagnostic, NOT a calibrated/selected threshold or new model score. Original saved metrics remain official.'},indent=2,allow_nan=False))
    # Fixed eight lowest-anchor patient Dice cases; largest GT slice for visibility.
    data=json.loads((HIST/'browser_data.json').read_text())['full_validation'];byid={p['id']:p for p in data['patients']}
    canvas=Image.new('RGB',(1120,8*305+65),'#0b151b');draw=ImageDraw.Draw(canvas)
    for j,t in enumerate(['INPUT MRI','REFERENCE (CYAN)','PREDICTION (YELLOW)','ERRORS: TP/FN/FP']):draw.text((j*280+8,12),t,fill='white')
    for i,case in enumerate(analysis['patients'][:8]):
        p=byid[case['id']];z=p['largest_gt_slice'];s=p['slices'][z];r=p['models']['control']['slices'][z]
        bg=Image.open(HIST/'dist'/s['input']).convert('RGBA')
        panels=[bg]
        for name in [s['truth_color'],r['prediction_color'],r['error']]:
            panels.append(Image.alpha_composite(bg,Image.open(HIST/'dist'/name).convert('RGBA')))
        y=45+i*305
        for j,img in enumerate(panels):canvas.paste(img.convert('RGB'),(j*280+8,y))
        draw.text((8,y+262),f'{case["id"]} | patient Dice {case["anchor_dice"]:.4f} | slice {z} | {case["failure_type"]}',fill='#8de0cc')
    canvas.save(OUT/'eight_persistent_low_cases.jpg',quality=93)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

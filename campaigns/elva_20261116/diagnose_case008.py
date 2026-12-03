"""Read-only local checkpoint diagnosis; no training, threshold selection or test data."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from scipy import ndimage

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from fibroid.model import UNet
from fibroid.metrics import dice_score, lesion_scores, false_positive_counts
from fibroid.data import load_meta, split_patients

ROOT=Path(__file__).resolve().parent/'run_outputs'
CACHE=ROOT/'results_browser_20261124/validation_cache'
OUT=ROOT/'case008_diagnostic_20261124'
IDS=['UMD_221129_001','UMD_221129_008','UMD_221129_023']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def quantiles(values):
    return {k:float(v) for k,v in zip(['min','median','p90','p99','max'],np.quantile(values,[0,.5,.9,.99,1]))}


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    # CPU is adequate for three small volumes and avoids interpretation of
    # previously observed MPS/CUDA pixel-level parity differences as learning.
    meta=load_meta(ROOT/'stage3_qc_v1/cache')
    train,val,test=split_patients(meta,0)
    assert set(IDS).issubset(val) and not set(IDS).intersection(train+test)
    result={'date':'2026-11-24','split':'validation','new_training':False,
            'test_pixels_loaded':False,'device':'cpu','threshold_sweep':'diagnostic only, not a selected operating point',
            'patients':{},'models':{}}
    cases={}
    for pid in IDS:
        with np.load(CACHE/f'{pid}.npz') as d:
            images=d['image'].astype(np.float32);labels=d['mask'];gt=labels==3
        z=int(gt.sum((1,2)).argmax());mask=gt[z];pts=np.argwhere(mask)
        lo=pts.min(0);hi=pts.max(0);eig=np.linalg.eigvalsh(np.cov(pts.T))
        ring=ndimage.binary_dilation(mask,iterations=3)&~mask
        profile=[{'slice':i,'gt_pixels':int(g.sum())} for i,g in enumerate(gt) if g.any()]
        result['patients'][pid]={'selected_slice':z,'image_shape':list(images.shape),
           'slice_gt_pixels':int(mask.sum()),'slice_gt_fraction':float(mask.mean()),
           'slice_bbox_yx':[[int(x) for x in lo],[int(x) for x in hi]],
           'slice_bbox_height_width':(hi-lo+1).tolist(),
           'shape_principal_axis_ratio_pixels':float(np.sqrt(eig[-1]/eig[0])),
           '3d_gt_voxels':int(gt.sum()),'gt_slice_profile':profile,
           'label_values':np.unique(labels).tolist(),
           'intensity_gt':quantiles(images[z][mask]),'intensity_3px_ring':quantiles(images[z][ring]),
           'note':'Shape measured in resized pixel coordinates, not physical size or clinical subtype.',
           'models':{}}
        cases[pid]=(images,gt,z)
    for arm in ['control','random5','rsc5']:
        fold=next((ROOT/'stage2_downloads'/arm).glob('*/fold0'))
        path=fold/'best.pt';hash_before=sha(path)
        ck=torch.load(path,map_location='cpu',weights_only=False)
        model=UNet(1,variant='standard').eval();model.load_state_dict(ck['model'])
        saved=json.loads((fold/'validation_diagnostics.json').read_text())['best']['patients']
        saved={p['id']:p for p in saved}
        state={k:v.clone() for k,v in model.state_dict().items()}
        for pid,(images,gt,z) in cases.items():
            prob=np.concatenate([torch.sigmoid(model(torch.from_numpy(images[i:i+32].copy()).unsqueeze(1)))[:,0].numpy() for i in range(0,len(images),32)])
            assert np.isfinite(prob).all()
            thresholds=np.array([.5,.3,.1,.05,.01,.001])
            counts=false_positive_counts(prob,gt,thresholds=thresholds)
            sweeps=[]
            for t,fp in zip(thresholds,counts):
                pred=prob>=t;tp=int((pred&gt).sum());fn=int((~pred&gt).sum())
                sweeps.append({'threshold':float(t),'volume_dice':dice_score(pred,gt),
                  'voxel_recall':float(tp/gt.sum()),'tp_voxels':tp,'fn_voxels':fn,
                  'fp_voxels':int((pred&~gt).sum()),'fp_components':int(fp),
                  'slice_tp_pixels':int((pred[z]&gt[z]).sum()),'slice_fp_pixels':int((pred[z]&~gt[z]).sum())})
            score=dice_score(prob>=.5,gt)
            assert abs(score-saved[pid]['dice'])<=.005
            result['patients'][pid]['models'][arm]={
              'original_patient_dice':saved[pid]['dice'],'local_patient_dice':score,
              'selected_slice_gt_probability':quantiles(prob[z][gt[z]]),
              'selected_slice_global_max_probability':float(prob[z].max()),
              'volume_gt_probability':quantiles(prob[gt]),'volume_global_max_probability':float(prob.max()),
              'lesion_detection_scores':lesion_scores(prob,gt),
              'threshold_diagnostics':sweeps,
              'neighbor_slices':[{'slice':i,'gt_pixels':int(gt[i].sum()),'pred_pixels':int((prob[i]>=.5).sum()),
                                  'gt_max_probability':float(prob[i][gt[i]].max()) if gt[i].any() else None} for i in range(max(0,z-2),min(len(gt),z+3))]}
            np.savez_compressed(OUT/f'{pid}_{arm}_probabilities.npz',probability=prob)
            print(pid,arm,json.dumps(result['patients'][pid]['models'][arm]['selected_slice_gt_probability']),flush=True)
        assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        assert sha(path)==hash_before
        result['models'][arm]={'sha256':hash_before,'epoch':ck['epoch'],'unchanged':True}
    (OUT/'diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('DONE',OUT/'diagnosis.json',flush=True)


if __name__=='__main__':main()

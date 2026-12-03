"""Training-only raw-mask preservation audit. No new GPU job or test pixels."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
import modal

REPO=Path(__file__).resolve().parents[2];sys.path.insert(0,str(REPO))
from fibroid.data import read_nifti
from fibroid.experiment import atomic_write_json
ROOT=Path(__file__).resolve().parent/'run_outputs/native_resolution_audit'

def main():
    split=json.loads((ROOT.parent/'remote/sampling_v1/slice_uniform/split_ids.json').read_text())
    ids=split['train'][:12] # fixed alphabetical sample, not chosen by validation performance.
    assert not set(ids)&set(split['validation']+split['test_not_loaded'])
    ROOT.mkdir(exist_ok=True);torch.set_num_threads(4)
    volume=modal.Volume.from_name('umd-fibroid');rows=[]
    for pid in ids:
        files=volume.listdir('/UMD/'+pid)
        selected=[e for e in files if str(e.path).endswith(('_t2.nii.gz','_seg.nii.gz','_seq.nii.gz'))]
        if len(selected)!=2:raise RuntimeError(f'{pid}: image/mask pair not unique')
        local=ROOT/'raw'/pid;local.mkdir(parents=True,exist_ok=True)
        hashes={}
        for entry in selected:
            name=Path(entry.path).name;dest=local/name
            if not dest.exists():
                tmp=dest.with_suffix(dest.suffix+'.partial')
                with tmp.open('xb') as f:
                    for block in volume.read_file('/'+str(entry.path).lstrip('/')):f.write(block)
                if tmp.stat().st_size!=entry.size:raise RuntimeError('Incomplete raw download')
                tmp.rename(dest)
            hashes[name]=hashlib.sha256(dest.read_bytes()).hexdigest()
        image_path=next(local.glob('*_t2.nii.gz'))
        mask_path=next(p for p in local.glob('*.nii.gz') if p!=image_path)
        image,spacing=read_nifti(image_path);labels,_=read_nifti(mask_path)
        if image.shape!=labels.shape or image.ndim!=3:raise RuntimeError('Native image/mask shape mismatch')
        if not np.isfinite(image).all() or not set(np.unique(labels)).issubset(range(5)):raise RuntimeError('Raw values invalid')
        native=torch.from_numpy(labels.transpose(2,1,0).copy().astype(np.int64))
        components,n=ndimage.label(native.numpy()==3)
        onehot=F.one_hot(native,5).permute(0,3,1,2).float()
        reduced=F.interpolate(onehot,size=(256,256),mode='area').argmax(1)
        # Footprint comparison only: nearest project resized reference back to
        # native grid; this is NOT an image enhancement or prediction.
        back=F.interpolate((reduced==3).float()[:,None],size=native.shape[-2:],mode='nearest')[:,0].numpy()>0
        native_lesions=[]
        for k in range(1,n+1):
            component=components==k;size=int(component.sum());kept=int((component&back).sum())
            native_lesions.append({'native_voxels':size,'resized_reference_overlap_native_voxels':kept,'completely_lost':kept==0})
        row={'patient':pid,'image_shape_xyz':list(image.shape),'native_spacing':list(spacing),
            'hashes':hashes,'native_components':n,'native_myoma_voxels':int((native==3).sum()),
            'cached_myoma_voxels':int((reduced==3).sum()),'lost_components':sum(x['completely_lost'] for x in native_lesions),
            'lesions':native_lesions,'native_inplane_above256':bool(image.shape[0]>256 and image.shape[1]>256)}
        rows.append(row);print(pid,'native',image.shape,'lost',row['lost_components'],'/',n,flush=True)
        atomic_write_json(ROOT/'audit_partial.json',{'patients':rows,'test_pixels_loaded':0})
    report={'status':'complete','patient_selection':'First 12 alphabetical training IDs, no validation/test selection',
        'n_patients':len(rows),'test_pixels_loaded':0,'patients':rows,
        'native_components':sum(r['native_components'] for r in rows),'completely_lost_components':sum(r['lost_components'] for r in rows),
        'interpretation':'Reference-resampling audit, not model accuracy. Six-connected components are annotation fragments, not necessarily distinct clinical fibroids.',
        'geometry_caution':'UMD mask affine may be absent; index pairing follows original dataset; shapes/labels checked, physical alignment not independently certified.'}
    atomic_write_json(ROOT/'audit.json',report)

if __name__=='__main__':main()

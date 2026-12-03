"""Scientific figure from cached validation pixels and frozen-model outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent/'run_outputs'
OUT=ROOT/'case008_diagnostic_20261124'
CACHE=ROOT/'results_browser_20261124/validation_cache'
d=json.loads((OUT/'diagnosis.json').read_text())
fig,axes=plt.subplots(2,3,figsize=(12.6,8.0),layout='constrained')
fig.patch.set_facecolor('#f4f7fa')
for col,(pid,case) in enumerate(d['patients'].items()):
    with np.load(CACHE/f'{pid}.npz') as f:
        image=f['image'].astype(np.float32);gt=f['mask']==3
    with np.load(OUT/f'{pid}_control_probabilities.npz') as f: prob=f['probability']
    z=case['selected_slice'];cy,cx=np.argwhere(gt[z]).mean(0).round().astype(int)
    half=40;cy=int(np.clip(cy,half,256-half));cx=int(np.clip(cx,half,256-half))
    ys=slice(cy-half,cy+half);xs=slice(cx-half,cx+half)
    x=image[z,ys,xs];g=gt[z,ys,xs];p=prob[z,ys,xs]
    axes[0,col].imshow(x,cmap='gray',vmin=image[z].min(),vmax=image[z].max(),interpolation='nearest')
    axes[0,col].contour(g,levels=[.5],colors=['#38dceb'],linewidths=1.4)
    axes[0,col].set_title(f'{pid[-3:]} | slice {z}\nReference area {case["slice_gt_pixels"]} pixels',fontsize=13,fontweight='bold')
    axes[0,col].set_xlabel(f'Elongation ratio {case["shape_principal_axis_ratio_pixels"]:.2f}\nCyan = dataset reference contour',fontsize=11)
    im=axes[1,col].imshow(p,cmap='magma',vmin=0,vmax=1,interpolation='nearest')
    axes[1,col].contour(g,levels=[.5],colors=['#38dceb'],linewidths=1.2)
    score=case['models']['control']['selected_slice_gt_probability']['max']
    axes[1,col].set_title(f'Model score inside reference: max {score:.5f}',fontsize=12)
    axes[1,col].set_xlabel('Frozen control model | no threshold applied',fontsize=10)
    for row in [0,1]:
        axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
axes[0,0].set_ylabel('MRI crop + reference',fontsize=12,fontweight='bold')
axes[1,0].set_ylabel('Unthresholded model score',fontsize=12,fontweight='bold')
fig.colorbar(im,ax=axes[1,:],shrink=.82,pad=.015,label='Sigmoid score (not calibrated clinical probability)')
fig.suptitle('Why was case 008 missed?\nElongated reference region; model score is near zero, not just below 0.5',fontsize=16,fontweight='bold')
fig.supxlabel('All crops show 80 × 80 pixels on the resized 256² grid; not a comparison of physical sizes.\nLocal CPU inference from unchanged control epoch-8 checkpoint. Research diagnosis only; not clinical interpretation.',fontsize=10,color='#465963')
fig.savefig(OUT/'case008_probability_and_shape.png',dpi=170,facecolor=fig.get_facecolor())
print(OUT/'case008_probability_and_shape.png')

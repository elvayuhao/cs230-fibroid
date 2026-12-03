"""Independent Stage3 output audit and descriptive report; never trains a model.

Run from repository root with .conda-env/bin/python. --publish is a separate,
receipt-guarded step and only creates an analysis run in Elva's project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, stats
import torch
from fibroid.data import load_meta, split_patients
from fibroid.model import UNet

BASE = ROOT / "campaigns/elva_20261116/run_outputs/stage3_qc_v1"
AUDIT, CACHE, OUT = BASE / "audit", BASE / "cache", BASE / "independent_analysis"
METHODS = ("ring_median", "harmonic")
ENTITY, PROJECT = "elvayu-stanford-university", "umd-fibroid"
GROUP = "elva_20261116_counterfactual_qc_v1"


def read(path):
    def reject(x):
        raise ValueError(f"Nonfinite JSON token {x}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def jump(im, mask):
    a = np.abs(np.diff(im.astype(float), axis=0))[mask[1:] != mask[:-1]]
    b = np.abs(np.diff(im.astype(float), axis=1))[mask[:, 1:] != mask[:, :-1]]
    return float(np.concatenate((a, b)).mean())


def metrics(z, y):
    p = torch.sigmoid(z.float())
    return dict(fg=float(z[y].mean()), score=float((z[y].mean()-z[~y].mean())/2),
                dice=float((2*(p*y).sum()+1)/(p.sum()+y.sum()+1)))


def crop(mask, size=40):
    yy, xx = np.where(mask)
    yc, xc = (yy.min()+yy.max())//2, (xx.min()+xx.max())//2
    half = max(size//2, (yy.max()-yy.min()+1)//2+8, (xx.max()-xx.min()+1)//2+8)
    return (slice(max(0, yc-half), min(mask.shape[0], yc+half+1)),
            slice(max(0, xc-half), min(mask.shape[1], xc+half+1)))


def case_panel(pid, original, edited):
    im = original['image']
    masks = [original[k].astype(bool) for k in ('edit_roi', 'sham0', 'sham1', 'sham2')]
    vmin, vmax = np.percentile(im, [1, 99])
    dmax = max(float(np.abs(a-im).max()) for a in edited.values())
    fig, axes = plt.subplots(4, 5, figsize=(13, 10))
    for i, (name, mask) in enumerate(zip(('lesion', 'sham0', 'sham1', 'sham2'), masks)):
        sl = crop(mask)
        arrays = [im, edited[('ring_median', name)], edited[('harmonic', name)],
                  edited[('ring_median', name)]-im, edited[('harmonic', name)]-im]
        for j, a in enumerate(arrays):
            ax = axes[i, j]
            ax.imshow(a[sl], cmap='gray' if j < 3 else 'coolwarm',
                      vmin=vmin if j < 3 else -dmax, vmax=vmax if j < 3 else dmax)
            ax.contour(mask[sl], levels=[.5], colors=['#00d4c7'], linewidths=.7)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.set_ylabel(name, fontsize=10)
            if i == 0: ax.set_title(('Original', 'Median fill', 'Harmonic fill', 'Median minus original', 'Harmonic minus original')[j], fontsize=10)
    fig.suptitle(f"{pid} | TRAINING-ONLY / HYPOTHETICAL EDITS\nSame image scale across panels; common symmetric difference scale ±{dmax:.3g}; cyan=edit support", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(OUT / f'{pid}_zoom.png', dpi=140); plt.close(fig)


def audit_and_plot():
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError('Analysis already exists; inspect it, do not overwrite')
    summary, manifest, identity = (read(AUDIT / p) for p in ('summary.json','selection_manifest.json','launch_identity.json'))
    assert summary['status'] == 'complete' and summary['n_eligible'] == 12
    train, val, test = split_patients(load_meta(CACHE), 0, exclude_irregular=False)
    assert (len(train),len(val),len(test)) == (204,36,60)
    assert not set(train)&set(val) and not set(train)&set(test) and not set(val)&set(test)
    assert manifest['inspect_ids'] == sorted(train)[:24]
    assert all(r['id'] in train and r['id'] not in val+test for r in manifest['considered'])
    assert manifest['selected_ids'] == summary['selected_ids']
    assert len(set(summary['selected_ids'])) == 12
    w0 = ROOT / summary['config']['warm_start']
    assert sha(w0) == identity['w0_sha256'] == 'b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3'
    assert sha(CACHE/'folds.json') == identity['folds_sha256']
    torch.set_num_threads(4)
    model = UNet(1, variant='standard').eval()
    ckpt = torch.load(w0, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)
    initial = {k:v.clone() for k,v in model.state_dict().items()}
    captured = {}
    def hook(_m, _i, o): captured['features'] = o.detach().clone()
    handle = model.encoders[-1].register_forward_hook(hook)
    def forward(im):
        with torch.no_grad(): z = model(torch.from_numpy(im)[None,None])
        assert torch.isfinite(z).all()
        return z, captured['features'].clone()
    OUT.mkdir(parents=True)
    rows, ablations, agreement, output_hashes = [], [], [], {}
    for pid in summary['selected_ids']:
        case = AUDIT/'cases'/pid
        rec = read(case/'record.json')
        assert rec['archive_sha256'] == sha(CACHE/f'{pid}.npz')
        assert rec['target_definition'] == 'all_myoma_pixels_on_slice'
        assert rec['n_drop'] == 13 and rec['n_channels'] == 256
        with np.load(case/'original.npz') as z:
            original = {k:z[k] for k in z.files}
        im, labels, roi = original['image'], original['labels'], original['edit_roi'].astype(bool)
        with np.load(CACHE/f'{pid}.npz') as archive:
            np.testing.assert_array_equal(im, archive['image'][rec['slice_index']])
            np.testing.assert_array_equal(labels, archive['mask'][rec['slice_index']])
        np.testing.assert_array_equal(original['full_myoma'], labels==3)
        assert roi.sum() == rec['edit_roi_area'] and (labels==3).sum() == rec['full_myoma_area']
        assert 8 <= roi.sum() <= 256 and not (roi & (labels!=3)).any()
        masks = {'lesion':roi, **{f'sham{i}': original[f'sham{i}'].astype(bool) for i in range(3)}}
        used = np.zeros_like(roi)
        for i, t in enumerate(rec['shams']):
            mask = masks[f'sham{i}']; yy,xx = np.where(roi)
            translated = np.zeros_like(roi); translated[yy+t['dy'],xx+t['dx']] = True
            np.testing.assert_array_equal(mask, translated)
            assert (labels[mask]==1).all() and not (mask&used).any()
            assert (ndimage.distance_transform_edt(labels!=3)[mask] > 3).all()
            used |= mask
        z0, f0 = forward(im)
        y = torch.from_numpy(labels==3)[None,None]
        clean = metrics(z0,y)
        for key, rk in [('fg','clean_fg_mean_logit'),('score','clean_score'),('dice','clean_soft_dice')]:
            np.testing.assert_allclose(clean[key], rec['ablation'][rk], rtol=1e-5, atol=1e-7)
        edited = {}; raw_by_method = {}
        for method in METHODS:
            m = rec['methods'][method]; raw_all = []; energies = []
            for i, (name, mask) in enumerate(masks.items()):
                with np.load(case/f'{method}_{name}.npz') as dat:
                    e, diff = dat['edited'], dat['diff']
                    np.testing.assert_array_equal(dat['mask'], mask)
                assert e.dtype == np.float32 and np.isfinite(e).all()
                np.testing.assert_array_equal(e[~mask], im[~mask])
                np.testing.assert_array_equal(diff, e-im)
                assert e.min() >= im.min() and e.max() <= im.max()
                stat = m['lesion_edit_stats'] if i == 0 else m['sham_edit_stats'][i-1]
                energy = float(np.sqrt(np.mean((e[mask].astype(float)-im[mask])**2)))
                energies.append(energy)
                np.testing.assert_allclose(energy,stat['rms_edit_energy'],atol=1e-10)
                np.testing.assert_allclose([jump(im,mask),jump(e,mask)],
                    [stat['boundary_discontinuity']['before'],stat['boundary_discontinuity']['after']],atol=1e-10)
                yy,xx=np.ogrid[-5:6,-5:6]
                ring = ndimage.binary_dilation(mask,structure=(yy*yy+xx*xx<=25))&~mask&(labels==1)
                assert ring.sum() >= 8
                if method=='ring_median': np.testing.assert_array_equal(e[mask],np.full(mask.sum(),np.median(im[ring]),dtype=np.float32))
                _, fe = forward(e)
                raw = (fe-f0).abs().mean((0,2,3)).numpy()
                denom = f0.abs().mean((0,2,3)).numpy()+1e-6
                savedraw = m['lesion_sensitivity_raw'] if i==0 else m['sham_sensitivity_raw'][i-1]
                savednorm = m['lesion_sensitivity_normalized'] if i==0 else m['sham_sensitivity_normalized'][i-1]
                np.testing.assert_allclose(raw, savedraw, rtol=1e-5,atol=2e-8)
                np.testing.assert_allclose(raw/denom,savednorm,rtol=1e-5,atol=2e-7)
                np.testing.assert_allclose(denom,m['lesion_denom'],rtol=1e-6)
                raw_all.append(raw); edited[(method,name)]=e
            contrast = raw_all[0].astype(float)-np.median(np.asarray(raw_all[1:],dtype=float),axis=0)
            np.testing.assert_allclose(contrast,m['contrast_raw'],rtol=1e-5,atol=2e-8)
            raw_by_method[method]=contrast
            rows.append(dict(patient=pid,method=method,area=int(roi.sum()),
                full_myoma_area=int((labels==3).sum()),lesion_energy=energies[0],
                sham_energy_median=float(np.median(energies[1:])),energy_ratio=float(energies[0]/np.median(energies[1:])),
                mean_raw_contrast=float(contrast.mean()),mean_normalized_contrast=float(np.mean(m['contrast_normalized'])),
                rsc_overlap_raw=m['rsc_overlap_raw'],rsc_overlap_normalized=m['rsc_overlap_normalized'],
                near_zero_channels=int(sum(m['lesion_near_zero_denom'])),
                lesion_boundary_before=m['lesion_edit_stats']['boundary_discontinuity']['before'],
                lesion_boundary_after=m['lesion_edit_stats']['boundary_discontinuity']['after']))
        a=rec['ablation']['ablations']
        ablations.append(dict(patient=pid,clean_soft_dice=clean['dice'],rsc_delta=a[0]['soft_dice_delta'],
            random_mean_delta=float(np.mean([x['soft_dice_delta'] for x in a[1:]])),
            rsc_score_delta=a[0]['score_delta'],random_mean_score_delta=float(np.mean([x['score_delta'] for x in a[1:]]))))
        overlap = len(set(np.argsort(-raw_by_method[METHODS[0]])[:13])&set(np.argsort(-raw_by_method[METHODS[1]])[:13]))
        agreement.append(dict(patient=pid,raw_rank_spearman=float(stats.spearmanr(*raw_by_method.values()).statistic),top13_overlap=overlap))
        case_panel(pid,original,edited)
        for path in case.iterdir(): output_hashes[str(path.relative_to(AUDIT))]=sha(path)
        print(f'Independent audit passed: {pid}',flush=True)
    handle.remove()
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in initial.items())
    assert all(p.grad is None for p in model.parameters())
    agg={}
    for method in METHODS:
        r=[x for x in rows if x['method']==method]
        agg[method]=dict(energy_ratio_median=float(np.median([x['energy_ratio'] for x in r])),
            energy_ratio_min=float(min(x['energy_ratio'] for x in r)),energy_ratio_max=float(max(x['energy_ratio'] for x in r)),
            raw_overlap_mean=float(np.mean([x['rsc_overlap_raw'] for x in r])),
            normalized_overlap_mean=float(np.mean([x['rsc_overlap_normalized'] for x in r])),
            positive_mean_raw_contrast_patients=sum(x['mean_raw_contrast']>0 for x in r),
            near_zero_channels=sum(x['near_zero_channels'] for x in r),
            energy_ratio_vs_raw_contrast_spearman=float(stats.spearmanr([x['energy_ratio'] for x in r],[x['mean_raw_contrast'] for x in r]).statistic))
    result=dict(status='independent_audit_passed',n_patients=12,n_considered=len(manifest['considered']),
        excluded=[{'id':x['id'],'reason':x['reason']} for x in manifest['considered'] if not x['eligible']],
        independent_model_forwards=108,methods=agg,rows=rows,ablations=ablations,agreement=agreement,
        method_rank_spearman_median=float(np.median([x['raw_rank_spearman'] for x in agreement])),
        method_top13_overlap_median=float(np.median([x['top13_overlap'] for x in agreement])),
        rsc_soft_dice_delta_median=float(np.median([x['rsc_delta'] for x in ablations])),
        random_soft_dice_delta_median=float(np.median([x['random_mean_delta'] for x in ablations])),
        source_identity=identity,selected_ids=summary['selected_ids'],output_sha256=output_hashes,
        checks=['TRAIN only','W0/folds/archive hashes','full-myoma target','support translation/clearance/rings',
                'exact unchanged exterior','finite/bounded edits','RMS energy and pairwise boundary jumps',
                '108 independent full-forward feature recomputations','unchanged model/BN/no gradients'],
        gate='HOLD: shape-matched shams are not edit-energy matched; no causal or efficacy claim',
        caveat='12 selected TRAIN patients; hypothetical local edits, not verified healthy tissue. No new training or validation improvement.')
    dump(OUT/'verified_summary.json',result)
    for name in ('summary.json','config.json','launch_identity.json','selection_manifest.json'):
        output_hashes[name]=sha(AUDIT/name)
    dump(OUT/'source_output_hashes.json',output_hashes)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    colors=['#176a9c','#c75932']
    for method,color in zip(METHODS,colors):
        r=[x for x in rows if x['method']==method]; x=np.arange(12)
        axes[0,0].plot(x,[a['energy_ratio'] for a in r],'-o',label=method,color=color)
        axes[0,1].scatter([a['energy_ratio'] for a in r],[a['mean_raw_contrast'] for a in r],label=method,color=color)
        axes[1,0].plot(x,[a['rsc_overlap_raw'] for a in r],'-o',label=method+' raw',color=color)
        axes[1,0].plot(x,[a['rsc_overlap_normalized'] for a in r],':x',label=method+' normalized',color=color)
    axes[0,0].axhline(1,color='gray',ls='--'); axes[0,0].set_title('Lesion / median sham RMS edit energy (1 = equal)')
    axes[0,0].set_ylabel('Energy ratio'); axes[0,0].legend(fontsize=8)
    axes[0,1].axhline(0,color='gray',ls='--'); axes[0,1].set_title('Appearance-change magnitude is a possible confound')
    axes[0,1].set_xlabel('Energy ratio'); axes[0,1].set_ylabel('Mean raw lesion-minus-sham feature contrast')
    axes[1,0].axhline(169/256,color='gray',ls='--',label='Uniform-set expected overlap (descriptive)')
    axes[1,0].set_title('RSC13 overlap with top13 edit-sensitive channels'); axes[1,0].set_ylabel('Channels / 13'); axes[1,0].legend(fontsize=7)
    axes[1,1].plot(np.arange(12),[x['rsc_delta'] for x in ablations],'-o',label='RSC13')
    axes[1,1].plot(np.arange(12),[x['random_mean_delta'] for x in ablations],'-o',label='Mean of 3 fixed random13 masks')
    axes[1,1].axhline(0,color='gray',ls='--'); axes[1,1].set_title('Original-image bottleneck ablation, NOT training')
    axes[1,1].set_ylabel('Soft Dice change'); axes[1,1].legend(fontsize=8)
    for ax in (axes[0,0],axes[1,0],axes[1,1]):
        ax.set_xticks(np.arange(12),[p[-3:] for p in summary['selected_ids']],rotation=45)
        ax.set_xlabel('Training patient suffix (fixed selection)')
    fig.suptitle('Stage 3A | TRAINING-ONLY QC — no new model training or validation result',fontsize=13)
    fig.tight_layout(); fig.savefig(OUT/'qc_dashboard.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','ablations','agreement','output_sha256')},indent=2))


def publish():
    import wandb
    result=read(OUT/'verified_summary.json')
    receipt=OUT/'wandb_publish_receipt.json'
    assert not receipt.exists(), 'Analysis run already reserved/published; no duplicate'
    for rel,digest in read(OUT/'source_output_hashes.json').items():
        assert sha(AUDIT/rel)==digest, f'Source output changed: {rel}'
    runid=wandb.util.generate_id()
    dump(receipt,dict(run_id=runid,state='reserved'))
    run=wandb.init(id=runid,entity=ENTITY,project=PROJECT,group=GROUP,job_type='analysis',
        name='stage3a_training_only_edit_qc',dir=str(OUT),
        settings=wandb.Settings(base_url='https://api.forge.coreweave.com'),
        config=dict(training=False,test_evaluation=False,cohort='12 TRAIN patients',
                    edit_methods=list(METHODS),source_identity=result['source_identity'],
                    limits=result['caveat']))
    table=wandb.Table(columns=list(result['rows'][0]))
    for row in result['rows']: table.add_data(*row.values())
    ab=wandb.Table(columns=list(result['ablations'][0]))
    for row in result['ablations']: ab.add_data(*row.values())
    run.log({'qc/patient_method_table':table,'qc/original_image_ablation':ab,
        'qc/dashboard':wandb.Image(str(OUT/'qc_dashboard.png')),
        'qc/all_patient_edits':[wandb.Image(str(OUT/f'{pid}_zoom.png'),caption=pid+' TRAINING-ONLY / HYPOTHETICAL EDITS') for pid in result['selected_ids']]})
    run.summary['audit_status']=result['status'];run.summary['next_training_gate']=result['gate']
    run.summary['n_patients']=12;run.summary['new_training_runs']=0
    for method,vals in result['methods'].items():
        for k,v in vals.items():run.summary[f'qc/{method}/{k}']=v
    run.summary['caveat']=result['caveat']
    artifact=wandb.Artifact('stage3a-verified-qc-summary',type='analysis')
    artifact.add_file(str(OUT/'verified_summary.json'))
    artifact.add_file(str(OUT/'source_output_hashes.json'))
    run.log_artifact(artifact)
    run.finish()
    dump(receipt,dict(run_id=runid,state='finished',url=f'https://forge.coreweave.com/wandb/{ENTITY}/{PROJECT}/runs/{runid}'))
    print(json.dumps(read(receipt),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--publish',action='store_true');args=p.parse_args()
    publish() if args.publish else audit_and_plot()

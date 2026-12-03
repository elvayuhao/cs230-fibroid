"""Independent read-only model audit of the energy-matched diagnostic outputs.

Uses full-model forward hooks instead of the runner's encoder helper. No optimizer,
test/validation arrays, downloads, or cloud compute. Publication is a separate step.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from fibroid.model import UNet

RUN=ROOT/'campaigns/elva_20261116/run_outputs'
A=RUN/'stage3_qc_v1/audit'
B=RUN/'stage3_qc_energy_matched_v1'
OUT=B/'independent_analysis'
W0=RUN/'elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt'
METHODS=('ring_median','harmonic')
ROLES=('lesion','sham0','sham1','sham2')
DOSES=(.25,.5,1.)

def read(p):
    return json.loads(Path(p).read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def boundary(im,m):
    return float(np.concatenate([np.abs(np.diff(im.astype(float),axis=0))[m[1:]!=m[:-1]],np.abs(np.diff(im.astype(float),axis=1))[m[:,1:]!=m[:,:-1]]]).mean())
def crop(m):
    yy,xx=np.where(m); cy,cx=(yy.min()+yy.max())//2,(xx.min()+xx.max())//2
    h=max(20,int(max(np.ptp(yy),np.ptp(xx)))//2+8)
    return (slice(max(0,cy-h),min(m.shape[0],cy+h+1)),slice(max(0,cx-h),min(m.shape[1],cx+h+1)))

def audit():
    if OUT.exists():raise RuntimeError('Independent audit exists; refuse overwrite')
    sm=read(B/'summary.json');old=read(A/'summary.json')
    assert sm['status']=='complete' and sm['n_complete_patients']==12 and sm['n_failures']==0
    pids=sm['fixed_patient_ids'];assert pids==old['selected_ids'] and len(set(pids))==12
    expected=read(RUN/'stage3_qc_v1/independent_analysis/source_output_hashes.json')
    for rel,h in expected.items():assert sha(A/rel)==h,rel
    assert sha(W0)=='b707c8d60a39f56c83f6193a478abee3ab5379f0e05cfbde8e336b57e277cdf3'
    torch.set_num_threads(4)
    model=UNet(1,variant='standard').eval()
    model.load_state_dict(torch.load(W0,map_location='cpu',weights_only=False)['model'])
    state={k:v.clone() for k,v in model.state_dict().items()}
    box={};calls=0
    def hook(_m,_i,o):box['f']=o.detach().clone()
    handle=model.encoders[-1].register_forward_hook(hook)
    def forward(im):
        nonlocal calls
        with torch.no_grad():z=model(torch.from_numpy(im)[None,None])
        calls+=1;assert torch.isfinite(z).all() and torch.isfinite(box['f']).all()
        return box['f'].clone()
    OUT.mkdir()
    rows=[];vectors={};round_errors=[];original_hashes={};noise=None
    for pid in pids:
        with np.load(A/'cases'/pid/'original.npz') as z:o={k:z[k] for k in z.files}
        im=o['image'].astype(np.float32);labels=o['labels'];assert np.array_equal(o['full_myoma'],labels==3)
        masks={'lesion':o['edit_roi'].astype(bool),**{f'sham{i}':o[f'sham{i}'].astype(bool) for i in range(3)}}
        assert len({int(m.sum()) for m in masks.values()})==1
        f0=forward(im);denom=f0.abs().mean((0,2,3)).numpy()+1e-6
        if noise is None:noise=float((forward(im)-f0).abs().max())
        ar=read(A/'cases'/pid/'record.json');pr=read(B/'cases'/pid/'patient_summary.json')
        assert pr['rsc_drop_indices']==ar['rsc_drop_indices'] and pr['full_myoma_area']==int((labels==3).sum())
        rsc=set(pr['rsc_drop_indices']);edit_one={}
        for method in METHODS:
            rec=read(B/'cases'/pid/method/'record.json')
            old_ed={}
            for role in ROLES:
                with np.load(A/'cases'/pid/f'{method}_{role}.npz') as z:old_ed[role]=z['edited'].copy()
            energy={role:float(np.sqrt(np.mean((old_ed[role].astype(float)[masks[role]]-im[masks[role]])**2))) for role in ROLES}
            e_star=min(energy.values());assert abs(rec['e_star']-e_star)<1e-12
            if e_star<=1e-6:
                assert rec['status']=='uninformative';continue
            assert rec['status']=='complete'
            old_con=np.asarray(ar['methods'][method]['contrast_raw']);old_mean=float(old_con.mean())
            for a in DOSES:
                saved=rec['dose_results'][str(a)];raw=[];norm=[];ens=[];jumps=[]
                for role in ROLES:
                    m=masks[role];s=a*e_star/energy[role];assert 0<s<=1
                    expect=im.astype(float).copy();expect[m]+=s*(old_ed[role].astype(float)[m]-im[m]);expect=expect.astype(np.float32)
                    path=B/'cases'/pid/method/f'dose_{a:g}'/f'{role}.npz'
                    with np.load(path) as z:ed=z['edited'].copy();diff=z['rounded_diff'].copy();mask=z['mask'].astype(bool)
                    assert ed.dtype==np.float32 and np.isfinite(ed).all()
                    np.testing.assert_array_equal(mask,m);np.testing.assert_array_equal(ed,expect)
                    np.testing.assert_array_equal(ed[~m],im[~m]);np.testing.assert_array_equal(diff,(ed.astype(float)-im.astype(float)).astype(diff.dtype))
                    en=float(np.sqrt(np.mean((ed.astype(float)[m]-im[m])**2)));ens.append(en)
                    assert abs(en-a*e_star)<=1e-7+1e-4*a*e_star
                    np.testing.assert_allclose(en,saved['measured_rms'][role],rtol=1e-8,atol=1e-12)
                    np.testing.assert_allclose(s,saved['stats'][role]['scale'],rtol=1e-12)
                    jumps.append(boundary(ed,m)-boundary(im,m))
                    f=forward(ed);rawv=(f-f0).abs().mean((0,2,3)).numpy();normv=rawv/denom
                    sr=saved['sensitivity']['roles'][role]
                    np.testing.assert_allclose(rawv,sr['raw_abs_diff'],rtol=1e-5,atol=2e-8)
                    np.testing.assert_allclose(normv,sr['normalized'],rtol=1e-5,atol=2e-7)
                    np.testing.assert_allclose(denom,sr['denom'],rtol=1e-6)
                    raw.append(rawv);norm.append(normv)
                    if a==1:edit_one[(method,role)]=ed
                    original_hashes[str(path.relative_to(B))]=sha(path)
                assert max(ens)-min(ens)<=1e-7+1e-4*max(ens)
                round_errors.append((max(ens)-min(ens))/(a*e_star))
                con=raw[0]-np.median(np.asarray(raw[1:]),axis=0);cn=norm[0]-np.median(np.asarray(norm[1:]),axis=0)
                np.testing.assert_allclose(con,saved['sensitivity']['contrast_raw'],rtol=1e-5,atol=2e-8)
                np.testing.assert_allclose(cn,saved['sensitivity']['contrast_normalized'],rtol=1e-5,atol=2e-7)
                overlap=len(rsc&set(np.argsort(-con)[:13]));overn=len(rsc&set(np.argsort(-cn)[:13]))
                np.testing.assert_allclose(overlap/13,saved['sensitivity']['rsc_overlap_fraction_raw'])
                rows.append(dict(patient=pid,method=method,dose=a,target_energy=a*e_star,energy_ratio=ens[0]/np.median(ens[1:]),max_energy_spread=max(ens)-min(ens),mean_raw_contrast=float(con.mean()),mean_norm_contrast=float(cn.mean()),rsc_overlap=overlap,rsc_overlap_normalized=overn,stage3a_mean_raw_contrast=old_mean,stage3a_overlap=ar['methods'][method]['rsc_overlap_raw'],boundary_delta_contrast=jumps[0]-float(np.median(jumps[1:])),near_zero_denominators=int(np.sum(denom<=2e-6))))
                vectors[(pid,method,a)]=con
        # Common image/difference scales; zoomed fixed supports, both methods at dose 1.
        fig,axs=plt.subplots(4,5,figsize=(13,10));vmin,vmax=np.percentile(im,[1,99]);dm=max(float(np.abs(e-im).max()) for e in edit_one.values())
        for i,role in enumerate(ROLES):
            m=masks[role];sl=crop(m);aa=[im,edit_one[('ring_median',role)],edit_one[('harmonic',role)],edit_one[('ring_median',role)]-im,edit_one[('harmonic',role)]-im]
            for j,z in enumerate(aa):
                ax=axs[i,j];ax.imshow(z[sl],cmap='gray' if j<3 else 'coolwarm',vmin=vmin if j<3 else -dm,vmax=vmax if j<3 else dm);ax.contour(m[sl],levels=[.5],colors=['#00d4c7'],linewidths=.7);ax.set_xticks([]);ax.set_yticks([])
                if j==0:ax.set_ylabel(role)
                if i==0:ax.set_title(['Original','Median partial edit','Harmonic partial edit','Median difference','Harmonic difference'][j],fontsize=9)
        fig.suptitle(f'{pid} | Energy-matched dose 1 | TRAINING ONLY\nPARTIAL HYPOTHETICAL PERTURBATIONS, not healthy tissue; common scales',fontsize=12);fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/f'{pid}_zoom.png',dpi=135);plt.close(fig)
        print('Independent audit passed',pid,flush=True)
    handle.remove();assert all(torch.equal(v,model.state_dict()[k]) for k,v in state.items());assert all(p.grad is None for p in model.parameters())
    agg=[];agreement=[]
    for method in METHODS:
        for a in DOSES:
            rr=[r for r in rows if r['method']==method and r['dose']==a]
            agg.append(dict(method=method,dose=a,n=len(rr),positive=sum(r['mean_raw_contrast']>0 for r in rr),raw_contrast_median=float(np.median([r['mean_raw_contrast'] for r in rr])),norm_contrast_median=float(np.median([r['mean_norm_contrast'] for r in rr])),overlap_mean=float(np.mean([r['rsc_overlap'] for r in rr])),overlap_normalized_mean=float(np.mean([r['rsc_overlap_normalized'] for r in rr])),sign_flips_vs_stage3a=sum((r['mean_raw_contrast']>0)!=(r['stage3a_mean_raw_contrast']>0) for r in rr)))
    for a in DOSES:
        for pid in pids:
            x,y=vectors[(pid,METHODS[0],a)],vectors[(pid,METHODS[1],a)]
            agreement.append(dict(patient=pid,dose=a,rank_spearman=float(spearmanr(x,y).statistic),top13_overlap=len(set(np.argsort(-x)[:13])&set(np.argsort(-y)[:13]))))
    result=dict(status='independent_audit_passed',n_patients=12,n_records=len(rows),independent_full_forwards=calls,clean_repeat_max_abs_feature_difference=noise,max_relative_RMS_spread=max(round_errors),aggregates=agg,rows=rows,agreement=agreement,all_stage3a_hashes_unchanged=True,model_state_unchanged=True,w0_sha256=sha(W0),no_new_training=True)
    dump(OUT/'verified_summary.json',result);dump(OUT/'output_hashes.json',original_hashes)
    plots()
    print(json.dumps({'status':result['status'],'aggregates':agg,'forwards':calls,'max_relative_RMS_spread':max(round_errors)},indent=2))

def plots():
    """Re-render presentation figures from verified numbers, without model execution."""
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    j=read(OUT/'verified_summary.json');assert j['status']=='independent_audit_passed'
    rows=j['rows'];pids=list(dict.fromkeys(r['patient'] for r in rows))
    fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for k,method in enumerate(METHODS):
        for i,pid in enumerate(pids):
            rr=[r for r in rows if r['method']==method and r['patient']==pid]
            color=plt.get_cmap('tab20')(i)
            axs[0,k].plot([r['dose'] for r in rr],[r['mean_raw_contrast'] for r in rr],marker='o',label=pid[-3:],color=color)
            axs[1,k].scatter([r['boundary_delta_contrast'] for r in rr],[r['mean_raw_contrast'] for r in rr],s=15,label=pid[-3:],color=color)
        axs[0,k].axhline(0,color='black',lw=.8);axs[0,k].set_title(method+' | all 12 patients');axs[0,k].set_xlabel('Predeclared dose');axs[0,k].set_ylabel('Mean raw lesion-minus-sham feature contrast');axs[0,k].legend(ncol=3,fontsize=7)
        axs[1,k].set_xlabel('Lesion-minus-sham boundary-jump change');axs[1,k].set_ylabel('Mean raw feature contrast');axs[1,k].grid(alpha=.2)
    fig.suptitle('Stage3B: equal RMS does not imply lesion-specific or causal evidence\nTraining-only W0 diagnostic; no validation improvement',fontsize=13);fig.savefig(OUT/'matched_dashboard.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,method in zip(axs,METHODS):
        rr=[r for r in rows if r['method']==method and r['dose']==1.]
        ax.scatter([r['stage3a_mean_raw_contrast'] for r in rr],[r['mean_raw_contrast'] for r in rr])
        for r in rr:ax.annotate(r['patient'][-3:],(r['stage3a_mean_raw_contrast'],r['mean_raw_contrast']),fontsize=7)
        ax.axhline(0,color='gray',lw=.7);ax.axvline(0,color='gray',lw=.7);ax.set_title(method);ax.set_xlabel('Stage3A unmatched mean raw contrast');ax.set_ylabel('Stage3B energy-matched dose-1 contrast')
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(5))
        for axis in (ax.xaxis,ax.yaxis):
            fmt=ScalarFormatter(useMathText=True);fmt.set_powerlimits((0,0));axis.set_major_formatter(fmt)
    fig.suptitle('Same patients/W0/supports: amplitude matching changes interpretation');fig.savefig(OUT/'before_after_matching.png',dpi=160);plt.close(fig)

def publish():
    receipt=OUT/'publication_receipt.json'
    if receipt.exists():raise RuntimeError('Already published; refuse duplicate')
    j=read(OUT/'verified_summary.json');assert j['status']=='independent_audit_passed'
    import wandb
    os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
    run=wandb.init(entity='elvayu-stanford-university',project='umd-fibroid',job_type='analysis',name='stage3b_energy_matched_qc_verified',group='elva_20261116_counterfactual_qc_v1',dir=str(OUT),config={'analysis_only':True,'training_patients':12,'no_new_training':True,'doses':list(DOSES),'w0_sha256':j['w0_sha256']})
    columns=list(j['rows'][0]);run.log({'patient_dose_table':wandb.Table(columns=columns,data=[[r[k] for k in columns] for r in j['rows']])})
    for name in ['matched_dashboard','before_after_matching']:
        run.log({name:wandb.Image(str(OUT/f'{name}.png'),caption='Training-only diagnostic, no efficacy claim')})
    run.log({'all_cases':[wandb.Image(str(p),caption=p.stem+'; partial hypothetical edits') for p in sorted(OUT.glob('*_zoom.png'))]})
    run.summary.update({k:j[k] for k in ['n_patients','n_records','independent_full_forwards','max_relative_RMS_spread','no_new_training']})
    art=wandb.Artifact('stage3b-verified-audit',type='analysis');art.add_file(str(OUT/'verified_summary.json'));art.add_file(str(OUT/'output_hashes.json'));run.log_artifact(art)
    rid=run.id;run.finish();remote=wandb.Api(overrides={'base_url':'https://api.forge.coreweave.com'}).run('elvayu-stanford-university/umd-fibroid/'+rid)
    result={'run_id':rid,'url':'https://forge.coreweave.com/wandb/elvayu-stanford-university/umd-fibroid/runs/'+rid,'state':remote.state,'remote_files':len(list(remote.files()))}
    dump(receipt,result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--publish',action='store_true');g.add_argument('--plots',action='store_true');args=p.parse_args()
    publish() if args.publish else (plots() if args.plots else audit())

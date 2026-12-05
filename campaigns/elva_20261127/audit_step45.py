"""Independent-code saved-checkpoint/stream audit and fixed paired endpoints.

This reads actual artifacts; it never trains, selects a new threshold, accesses
the test set, launches a provider, or grants independent human/agent acceptance.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from fibroid.model import UNet
from fibroid.paired_continuation import batches, assert_batch_match
from fibroid.paired_augmentation import tensor_digest
from fibroid.rsc_suppress import select_gated_indices
from campaigns.elva_20261127 import step45_science as science
from campaigns.elva_20261127.step45_local import read_bound, rebind, parsed, ancestors, assert_paths, identity

PROBABILITY_ATOL=1e-6
BOOTSTRAP_SEED=20261203
BOOTSTRAP_DRAWS=10000
STRUCTURE=ndimage.generate_binary_structure(3,1)


def labels(d,settings):
    if d!=science.labeled(d,settings.synthetic_only):raise ValueError('Artifact missing mandatory provenance')
    return d


def numeric_metrics(prob,case,cutoff):
    truth=case['myoma'].numpy();pred=prob>=.5;rawlabels=case['labels'].numpy()
    if prob.shape!=truth.shape or not np.isfinite(prob).all() or ((prob<0)|(prob>1)).any():
        raise ValueError('Prediction shape/range/nonfinite')
    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
    components,n=ndimage.label(truth,STRUCTURE);lesions=[]
    for k in range(1,n+1):
        mask=components==k;size=int(mask.sum());hit=int((mask&pred).sum())
        values=np.sort(prob[mask])[::-1];score=float(values[max(1,math.ceil(size*.1))-1])
        lesions.append(dict(voxels=size,score=score,detected=hit>=math.ceil(size*.1),
            small_voxel_proxy=cutoff is not None and size<=cutoff))
    pc,count=ndimage.label(pred,STRUCTURE)
    touches=set(np.unique(pc[truth]).tolist())-{0}
    return dict(id=case['id'],dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
        false_positives=count-len(touches),lesions=lesions,tp=tp,fp=fp,fn=fn,
        foreground_fraction_gt=float(truth.mean()),foreground_fraction_pred=float(pred.mean()),
        fp_wall=int((pred&~truth&(rawlabels==1)).sum()),
        fp_background=int((pred&~truth&(rawlabels==0)).sum()))


def cutoff_from_train(cases):
    sizes=[]
    for case in cases:
        c,n=ndimage.label(case['myoma'].numpy(),STRUCTURE)
        sizes.extend(np.bincount(c.ravel())[1:].tolist())
    return float(np.quantile(sizes,.25)) if sizes else None


def summarize(rows,cutoff):
    lesions=[r for p in rows for r in p['lesions']];small=[r for r in lesions if r['small_voxel_proxy']]
    return dict(patient_mean_dice=float(np.mean([p['dice'] for p in rows])),
        component_detected=sum(r['detected'] for r in lesions),component_total=len(lesions),
        small_detected=sum(r['detected'] for r in small),small_total=len(small),
        small_train_q25_voxels=cutoff,fp_components_per_patient=float(np.mean([p['false_positives'] for p in rows])),
        fp_pixels=sum(p['fp'] for p in rows),fp_wall_pixels=sum(p['fp_wall'] for p in rows),
        fp_background_pixels=sum(p['fp_background'] for p in rows),
        predicted_foreground_patient_mean=float(np.mean([p['foreground_fraction_pred'] for p in rows])),
        reference_foreground_patient_mean=float(np.mean([p['foreground_fraction_gt'] for p in rows])))


def paired_statistics(reports, patient_ids):
    """All nine arms/best+final, fixed primary endpoints, no outcome filtering."""
    if set(reports)!=set(science.ARMS) or len(patient_ids)!=len(set(patient_ids)) or not patient_ids:
        raise ValueError('Paired membership incomplete')
    values={}
    for arm in science.ARMS:
        if set(reports[arm])!={'best','final'}:raise ValueError('Need best AND final')
        for selection in ('best','final'):
            rows=reports[arm][selection]['patients']
            if [p['id'] for p in rows]!=patient_ids:raise ValueError('Paired patient ordering differs')
            x=np.array([p['dice'] for p in rows],dtype=np.float64)
            if not np.isfinite(x).all() or ((x<0)|(x>1)).any():raise ValueError('Invalid Dice')
            values[arm,selection]=x
    comparisons=list(science.PRIMARY)+[(a,'clean') for a in science.ARMS if a!='clean']
    comparisons += [(f'cf_{suffix}',f'{other}_{suffix}') for suffix in ('continuous','schedule') for other in ('sham','random')]
    comparisons += [(f'{kind}_schedule',f'{kind}_continuous') for kind in ('rsc','cf','sham','random')]
    draws=np.random.default_rng(BOOTSTRAP_SEED).integers(0,len(patient_ids),(BOOTSTRAP_DRAWS,len(patient_ids)))
    out=[]
    for selection in ('final','best'):
        for a,b in comparisons:
            delta=values[a,selection]-values[b,selection]
            dose_confounded={a.rsplit('_',1)[-1],b.rsplit('_',1)[-1]}=={'continuous','schedule'}
            out.append(dict(arm=a,reference=b,selection=selection,
                endpoint='PRIMARY_FINAL_EPOCH12' if selection=='final' and (a,b) in science.PRIMARY else 'SECONDARY',
                mean_difference=float(delta.mean()),patient_differences=delta.tolist(),
                exploratory_unadjusted_bootstrap95=np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
                suppression_dose_confounded=dose_confounded,isolated_timing_effect=False))
    return dict(patients=patient_ids,draws=BOOTSTRAP_DRAWS,seed=BOOTSTRAP_SEED,resampling_unit='patient',
        comparisons=out,confirmatory_significance_claim=False,clinical_generalization_claim=False,
        limitation='One fold/seed, reused validation, unadjusted exploratory intervals; best is secondary.')


def expected_files(cases):
    names={'STARTED.json','ranking.json','TRAINING_COMPLETE_PENDING_AUDIT.json'}
    for arm in science.ARMS:
        names.add(f'{arm}/TRAINED.json')
        for e in range(13):
            for suffix in ('json','pt'):names.add(f'{arm}/epochs/epoch_{e:02d}.{suffix}')
        for e in range(1,13):names.add(f'{arm}/streams/epoch_{e:02d}.json')
        for sel in ('best','final'):
            names.update((f'{arm}/{sel}.pt',f'{arm}/{sel}_metrics.json',f'{arm}/qualitative_{sel}.json'))
            for c in cases:
                names.add(f"{arm}/qualitative/{sel}/{c['id']}.npz")
                for z in range(len(c['image'])):names.add(f"{arm}/qualitative/{sel}/{c['id']}_{z:03d}.jpg")
    return names


class Artifacts:
    def __init__(self,root,cases):
        self.root=Path(root).absolute();self.names=expected_files(cases);self.tokens={}
        self.bound=ancestors(self.root)
        for p in self.root.rglob('*'):self.bound[p]=identity(p)
        self.check_inventory()

    def check_inventory(self):
        assert_paths(self.bound)
        actual=set()
        for p in self.root.rglob('*'):
            if p.is_symlink():raise ValueError('Aliased artifact')
            if p.is_file():actual.add(str(p.relative_to(self.root)))
            elif not p.is_dir():raise ValueError('Nonregular artifact')
        if actual!=self.names:raise ValueError('Missing/extra/failure artifact inventory')

    def raw(self,name):
        if name not in self.names:raise ValueError('Unexpected artifact request')
        path=self.root/name
        if identity(path)!=self.bound[path]:raise RuntimeError('Artifact replaced during audit')
        raw,t=read_bound(path);old=self.tokens.get(name)
        if old and (old['sha256']!=t['sha256'] or old['bound']!=t['bound']):raise RuntimeError('Artifact changed during audit')
        self.tokens[name]=t;return raw

    def json(self,name,settings):return labels(parsed(self.raw(name)),settings)

    def finish(self):
        self.check_inventory()
        if set(self.tokens)!=self.names:raise ValueError('Some artifacts were not inspected')
        for t in self.tokens.values():rebind(t)
        self.check_inventory()
        return {n:t['sha256'] for n,t in sorted(self.tokens.items())}


def check_checkpoint(raw,arm,epoch,initial,ranking_sha,settings,device):
    saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False);labels(saved,settings)
    if saved['identity']!=science.IDENTITY or saved['arm']!=arm or saved['epoch']!=epoch or saved['ranking_sha256']!=ranking_sha:
        raise ValueError('Checkpoint identity/ranking mismatch')
    expected=dict(widths=list(settings.widths),batch=settings.batch,steps=settings.steps,epochs=12,lr=1e-4,weight_decay=1e-4,seed=0,threshold=.5)
    if saved['settings']!=expected or set(saved['model'])!=set(initial):raise ValueError('Checkpoint settings/model keys')
    if science.state_hash(saved['model'])!=saved['state_sha256']:raise ValueError('Checkpoint state hash')
    for name,value in saved['model'].items():
        if value.shape!=initial[name].shape or not torch.isfinite(value).all():raise ValueError('Model shape/nonfinite')
        if any(x in name for x in ('running_mean','running_var','num_batches_tracked')) and not torch.equal(value,initial[name]):
            raise ValueError('Frozen BN buffers drifted')
    if epoch==0 and science.state_hash(saved['model'])!=science.state_hash(initial):raise ValueError('W0 state differs')
    opt=saved['optimizer'];params=opt['param_groups']
    if len(params)!=1 or params[0]['lr']!=1e-4 or params[0]['weight_decay']!=1e-4:raise ValueError('Optimizer config')
    if epoch==0 and opt['state']:raise ValueError('Optimizer not fresh')
    if epoch and set(opt['state'])!=set(params[0]['params']):raise ValueError('Optimizer parameter membership')
    for state in opt['state'].values():
        if float(state['step'])!=epoch*settings.steps or not all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v)):
            raise ValueError('Optimizer step/nonfinite')
    if not {'torch','numpy'}<=set(saved['rng']):raise ValueError('Missing RNG')
    if device=='mps' and ('mps' not in saved['rng'] or saved['rng']['mps'].dtype!=torch.uint8):raise ValueError('Missing MPS RNG')
    return saved


@torch.no_grad()
def infer(model,case,device):
    model.eval();parts=[]
    for first in range(0,len(case['image']),32):
        x=case['image'][first:first+32,None].float().to(device)
        parts.append(model(x).sigmoid()[:,0].cpu().numpy())
    return np.concatenate(parts)


def audit(root,train,val,split,initial,ranking_raw,ranking_sha,*,settings,device,deadline):
    science.validate_cases(train,val,split,settings)
    ranking=science.decode_ranking(ranking_raw,ranking_sha,split,settings)
    artifacts=Artifacts(root,val);start=artifacts.json('STARTED.json',settings)
    if artifacts.raw('ranking.json')!=ranking_raw or start['split']!=split or start['arms']!=list(science.ARMS):
        raise ValueError('Run start/ranking identity')
    if start['initial_state_sha256']!=science.state_hash(initial) or start['ranking_sha256']!=ranking_sha:
        raise ValueError('Start W0/ranking hash')
    complete=artifacts.json('TRAINING_COMPLETE_PENDING_AUDIT.json',settings)
    if set(complete['arms'])!=set(science.ARMS) or complete['optimizer_updates_total']!=9*12*settings.steps or complete['full_study_accepted'] is not False:
        raise ValueError('Incomplete or overclaimed study')
    epoch_rows={};reports={};max_error=0.;cutoff=cutoff_from_train(train)
    for arm in science.ARMS:
        science._deadline(deadline);trained=artifacts.json(f'{arm}/TRAINED.json',settings)
        if trained!={**complete['arms'][arm],**science.FLAGS,'synthetic_only':settings.synthetic_only}:
            raise ValueError('Arm result differs from completion packet')
        if trained['updates']!=12*settings.steps or trained['final_epoch']!=12 or len(trained['history'])!=13:
            raise ValueError('Arm not full duration')
        history=[]
        for e in range(13):
            d=artifacts.json(f'{arm}/epochs/epoch_{e:02d}.json',settings);row=d['history'];history.append(row)
            if row!=trained['history'][e] or row['epoch']!=e or row['updates']!=e*settings.steps:
                raise ValueError('Epoch history incomplete/mismatch')
            if d['report']['patient_ids']!=split['validation']:raise ValueError('Epoch validation membership')
            mean=float(np.mean([p['dice'] for p in d['report']['patients']]))
            if mean!=row['patient_mean_dice']:raise ValueError('Epoch mean Dice mismatch')
            raw=artifacts.raw(f'{arm}/epochs/epoch_{e:02d}.pt')
            if science.sha(raw)!=trained['checkpoint_sha256'][str(e)]:raise ValueError('Epoch checkpoint raw hash')
            ck=check_checkpoint(raw,arm,e,initial,ranking_sha,settings,device)
            if ck['state_sha256']!=row['state_sha256'] or ck['best_epoch']!=row['best_epoch']:raise ValueError('Epoch checkpoint history')
            if e<=3:
                if arm=='clean':epoch_rows[e]=d
                elif arm.endswith('_schedule') and (d['report']!=epoch_rows[e]['report'] or row['state_sha256']!=epoch_rows[e]['history']['state_sha256']):
                    raise ValueError('Scheduled clean parity lost before epoch4')
        best=int(np.argmax([r['patient_mean_dice'] for r in history]))
        if trained['best_epoch']!=best or trained['best_dice']!=history[best]['patient_mean_dice'] or trained['final_dice']!=history[12]['patient_mean_dice']:
            raise ValueError('Best/final selection mismatch')
        reports[arm]={}
        for selection,epoch in (('best',best),('final',12)):
            science._deadline(deadline);raw=artifacts.raw(f'{arm}/{selection}.pt')
            if science.sha(raw)!=trained['checkpoint_sha256'][str(epoch)]:raise ValueError('Selected checkpoint bytes')
            ck=check_checkpoint(raw,arm,epoch,initial,ranking_sha,settings,device)
            model=UNet(1,channels=settings.widths).to(device);model.load_state_dict(ck['model'],strict=True);model.eval()
            metrics=artifacts.json(f'{arm}/{selection}_metrics.json',settings)
            qual=artifacts.json(f'{arm}/qualitative_{selection}.json',settings)
            expected_order=[(c['id'],z) for c in val for z in range(len(c['image']))]
            if [(r['patient'],r['slice']) for r in qual['rows']]!=expected_order:raise ValueError('Qualitative coverage/order')
            qmap={(r['patient'],r['slice']):r for r in qual['rows']};patients=[]
            for c,old in zip(val,metrics['report']['patients']):
                prob=infer(model,c,device)
                with np.load(io.BytesIO(artifacts.raw(f"{arm}/qualitative/{selection}/{c['id']}.npz")),allow_pickle=False) as z:
                    if z.files!=['probability']:raise ValueError('Probability archive members')
                    stored=z['probability'].copy()
                if stored.dtype!=np.float32 or stored.shape!=prob.shape:raise ValueError('Probability dtype/shape')
                error=float(np.max(np.abs(stored-prob)));max_error=max(max_error,error)
                if not np.isfinite(error) or error>PROBABILITY_ATOL or not np.array_equal(stored>=.5,prob>=.5):
                    raise ValueError('Saved probabilities fail independent reinference')
                row=numeric_metrics(prob,c,cutoff);patients.append(row)
                for key in ('id','dice','false_positives','foreground_fraction_gt','foreground_fraction_pred'):
                    if old[key]!=row[key]:raise ValueError('Saved patient metrics differ')
                if len(old['lesions'])!=len(row['lesions']):raise ValueError('Lesion membership differs')
                for oldlesion,new in zip(old['lesions'],row['lesions']):
                    if any(oldlesion[k]!=new[k] for k in ('voxels','detected','small_voxel_proxy')) or abs(oldlesion['score']-new['score'])>PROBABILITY_ATOL:
                        raise ValueError('Lesion detection differs')
                truth=c['myoma'].numpy();pred=prob>=.5;lab=c['labels'].numpy()
                for z in range(len(prob)):
                    q=qmap[c['id'],z];filename=f"qualitative/{selection}/{c['id']}_{z:03d}.jpg"
                    if q['image']!=filename:raise ValueError('Panel path')
                    expected=dict(tp=int((truth[z]&pred[z]).sum()),fp=int((~truth[z]&pred[z]).sum()),fn=int((truth[z]&~pred[z]).sum()),
                        fp_wall=int((pred[z]&~truth[z]&(lab[z]==1)).sum()),fp_background=int((pred[z]&~truth[z]&(lab[z]==0)).sum()))
                    if any(q[k]!=v for k,v in expected.items()):raise ValueError('Panel error counts')
                    with Image.open(io.BytesIO(artifacts.raw(f'{arm}/{filename}'))) as im:
                        if im.size!=(settings.size*4,settings.size) or im.format!='JPEG':raise ValueError('Panel format/dimensions')
                        im.verify()
            if len(patients)!=len(val) or metrics['epoch']!=epoch or metrics['report']['patient_ids']!=split['validation']:
                raise ValueError('Selection patient membership/epoch')
            reports[arm][selection]=dict(epoch=epoch,patients=patients,summary=summarize(patients,cutoff))
            del model,ck
    replayed=0;mask_rows=0
    for epoch in range(1,13):
        streams={a:artifacts.json(f'{a}/streams/epoch_{epoch:02d}.json',settings)['rows'] for a in science.ARMS}
        if any(len(v)!=settings.steps for v in streams.values()):raise ValueError('Stream length')
        for step,(x,y,record) in enumerate(batches(train,1,settings.batch,epoch,0,settings.steps)):
            science._deadline(deadline)
            if tensor_digest(x)!=record['full_augmented_input'] or tensor_digest(y)!=record['augmented_targets']:raise ValueError('Actual replay tensor mismatch')
            gate=select_gated_indices(settings.batch,base_seed=0,epoch=epoch,batch_idx=step).tolist();replayed+=1
            for arm in science.ARMS:
                row=streams[arm][step];assert_batch_match(record,row);enabled=science.active(arm,epoch)
                if row['active'] is not enabled or row['gate']!=gate or not np.isfinite(row['loss']):raise ValueError('Stream active/gate/loss')
                expected=[ranking['plans'][pid][arm.split('_')[0]] for pid,z in record['identities']]
                if row['protected']!=expected or len(row['drops'])!=settings.batch:raise ValueError('Protected membership')
                for i,dropped in enumerate(row['drops']):
                    n=settings.count if enabled and i in gate else 0
                    if len(dropped)!=n or len(set(dropped))!=n or any(type(v)is not int or not 0<=v<settings.widths[-1] for v in dropped) or set(dropped)&set(expected[i]):
                        raise ValueError('Drop count/range/protection invariant')
                mask_rows+=1
    hashes=artifacts.finish()
    return science.labeled(dict(status='MAIN_BINARY_AND_INDEPENDENT_CODE_AUDIT_PASSED_PENDING_REVIEW',
        arms=reports,paired=paired_statistics(reports,split['validation']),input_batches_replayed=replayed,
        arm_mask_rows_checked=mask_rows,checkpoints_decoded=9*15,selected_checkpoint_reinferences=18,
        probability_max_abs_error=max_error,probability_atol=PROBABILITY_ATOL,artifact_sha256=hashes,
        all_intermediate_gradients_reconstructed=False,all_panels_visually_inspected=False,
        full_study_accepted=False,independent_reviewer_binary_inference=False),settings.synthetic_only)

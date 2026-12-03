"""Full native-pilot auditor, separate from training; never starts an optimizer.

Paid launch approval remains outside this module. CLI acceptance requires the
production protocol, original W0, reviewed source and exact raw/cache bindings.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from campaigns.elva_20261127 import native_artifact_audit as a
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_store as s
from campaigns.elva_20261127 import native_patches as n
from campaigns.elva_20261127.audit_pilot import check, paired_dice_summary
from fibroid import paired_continuation as p
from fibroid.paired_augmentation import paired_augment, tensor_digest
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet


def audit_tensor_streams(folder,train,metadata,cfg):
    """Replay every recorded input from disk, not merely recorded hash equality."""
    checked=0
    for epoch in range(1,cfg['epochs']+1):
        plan=a.replay_plan(metadata,cfg,epoch)
        saved=q.read(folder/'streams'/f'epoch_{epoch:02d}.json')
        check(len(saved)==cfg['steps_per_epoch'],'Native tensor replay batch count')
        for step,row in enumerate(saved):
            coordinates=plan[step*cfg['batch_size']:(step+1)*cfg['batch_size']]
            images,targets=zip(*(n.crop_patch(train[c['patient']],c) for c in coordinates))
            original,truth=torch.stack(images),torch.stack(targets)
            viewed=n.detail_view(original,cfg['arm'])
            key=cfg['seed']*1000000+epoch*10000+step
            inputs,_,evidence=paired_augment(viewed,truth,key)
            check(tensor_digest(original)==row['source_native_sha256'],'Native source tensor replay')
            check(tensor_digest(inputs)==row['model_input_sha256'],'Native actual model input replay')
            for name,value in evidence.items():
                check(row[name]==value,'Native augmentation tensor replay: '+name)
            checked+=1
    return checked


@torch.no_grad()
def audit_model_outputs(folder,val,initial,cfg,*,device='cpu',atol=2e-6):
    """Re-infer ALL best/final probabilities from the saved model checkpoints.

Run in the same reviewed cloud runtime. This verifies model/output linkage;
counting metrics from an unrelated saved probability array is insufficient.
"""
    model=UNet(1,channels=tuple(cfg['model_channels'])).to(device)
    model.load_state_dict(initial);bn=FrozenBNRunningStats(model);counts={}
    for phase in ('best','final'):
        path=folder/('best.pt' if phase=='best' else 'last.pt')
        ck=torch.load(path,map_location=device,weights_only=False)
        model.load_state_dict(ck['model']);model.eval();bn.enforce(model)
        max_error=0.
        for pid in cfg['validation_ids']:
            image=val[pid]['image']
            actual=n.sliding_predict(model,image,cfg['arm'],device=device,size=cfg['patch_size'],
                                     stride=cfg['stride'],batch_size=cfg['batch_size'])
            with np.load(folder/f'qualitative/{phase}/{pid}.npz',allow_pickle=False) as saved:
                expected=saved['probability']
            check(actual.shape==expected.shape,'Native recomputed probability geometry')
            error=float(np.max(np.abs(actual-expected)));max_error=max(max_error,error)
            check(np.isfinite(error) and error<=atol,'Native checkpoint/probability linkage')
            check(np.array_equal(actual>=cfg['threshold'],expected>=cfg['threshold']),
                  'Native recomputed threshold decisions')
        bn.assert_unchanged(model)
        counts[phase]={'patients':len(cfg['validation_ids']),'max_absolute_error':max_error,'atol':atol}
    return counts


def inspect_artifacts(root,train,val,metadata,cutoff,initial,configs,*,device='cpu'):
    """Full tensor/model checks, no production acceptance marker from this helper."""
    root=Path(root);done=q.read(root/'TWO_ARMS_COMPLETE.json')
    check(not (root/'FAILED.json').exists(),'Native pilot retained failure')
    check(done['execution']==q.EXECUTION and done['status']=='training_complete_audit_pending',
          'Native optimization completion status')
    check([c['arm'] for c in configs]==list(n.ARMS) and q.read(root/'configs.json')==configs,
          'Native two-arm exact config inventory')
    check({k:v for k,v in configs[0].items() if k!='arm'}==
          {k:v for k,v in configs[1].items() if k!='arm'},'Native common protocol')
    saved=torch.load(root/'initialization.pt',map_location='cpu',weights_only=True)
    check(q.parameter_digest(saved)==q.parameter_digest(initial)==done['initialization_sha256'],
          'Native original W0 exact tensor parity')
    check(q.read(root/'training_metadata_proof.json')==q.metadata_proof(metadata),'All TRAIN coordinates bound')
    results=[]
    for i,cfg in enumerate(configs):
        folder=root/cfg['arm'];reference=None if i==0 else root/n.ARMS[0]
        result=a.audit_arm(folder,initial,cfg,metadata,val,cutoff,reference)
        check(done['arms'][i]==result['complete'],'Native root/arm completion parity')
        result['replayed_tensor_batches']=audit_tensor_streams(folder,train,metadata,cfg)
        result['model_output_verification']=audit_model_outputs(folder,val,initial,cfg,device=device)
        result['scope']='complete tensor, model and artifact checks; source/raw production gates separate'
        results.append(result)
    return results


def production_audit(root,cache,raw_root,own_root,w0,review_path,source_root,split_path,*,device='cuda'):
    """Only this strict production gate can write NATIVE_AUDIT.json."""
    root=Path(root).resolve();own_root=Path(own_root).resolve()
    review=q.read(review_path)
    check(root==q.child(own_root,q.EXECUTION+'/results'),'Native audit output identity')
    marker=root.parent/'NATIVE_AUDIT.json'
    check(not marker.exists(),'Native audit already exists; do not silently overwrite')
    check(review.get('status')=='approved_native_detail_pilot' and review.get('protocol')==q.PROTOCOL
          and review.get('execution')==q.EXECUTION and review.get('arms')==list(n.ARMS)
          and review.get('training_source_sha256')==q.TRAINING_SHA==p.source_digest(),
          'Native production audit review/source')
    q.require_runtime_inventory(review['source_files'])
    source_hash=q.verify_source_files(source_root,review['source_files'])
    check(n.file_hash(split_path)==review['split_file_sha256'],'Native original split file')
    split=q.read(split_path);p.validate_split(split,(204,36,60))
    manifest=q.read(Path(cache)/'MANIFEST.json');q.manifest_check(manifest,split)
    check(n.file_hash(Path(cache)/'MANIFEST.json')==review['cache_manifest_sha256'],
          'Native reviewed raw/cache manifest')
    check(Path(cache).resolve()==Path(review['canonical_cache']).resolve()
          and Path(cache).resolve().is_relative_to(own_root),'Native own reviewed cache')
    check(not Path(raw_root).resolve().is_relative_to(own_root),'Native input separate')
    train=s.NativeStore(cache,split['train'],role='train');val=s.NativeStore(cache,split['validation'],role='validation')
    train.verify_all();val.verify_all();raw=s.verify_sources(raw_root,manifest)
    metadata,cutoff=train.training_metadata();initial=q.load_initial(w0)
    configs=q.read(root/'configs.json')
    for cfg in configs:
        check(all(cfg[k]==v for k,v in q.PROTOCOL.items()),'Native final fixed protocol')
        check(cfg['provenance']['review_sha256']==n.file_hash(review_path)
              and cfg['provenance']['source_files_sha256']==source_hash
              and cfg['provenance']['w0_file_sha256']==p.W0_EXPECTED_SHA256
              and cfg['cache_manifest_sha256']==review['cache_manifest_sha256']
              and cfg['train_ids']==split['train'] and cfg['validation_ids']==split['validation']
              and cfg['test_not_loaded']==split['test_not_loaded'],'Native final bound provenance')
    results=inspect_artifacts(root,train,val,metadata,cutoff,initial,configs,device=device)
    # Hash every retained artifact, including images; avoid trusting just filenames.
    inventory={str(f.relative_to(root)):n.file_hash(f) for f in sorted(root.rglob('*'))
               if f.is_file() and 'wandb' not in f.relative_to(root).parts}
    q.verify_source_files(source_root,review['source_files']);s.verify_sources(raw_root,manifest)
    train.verify_all();val.verify_all()
    result={'status':'native_artifacts_passed','execution':q.EXECUTION,
            'review_sha256':n.file_hash(review_path),'source_files_sha256':source_hash,
            'cache_manifest_sha256':review['cache_manifest_sha256'],'raw_source_check':raw,
            'w0_file_sha256':p.W0_EXPECTED_SHA256,'split':split,'test_pixels_loaded':0,
            'grid':'native voxel index; not directly comparable to historical resized-grid Dice',
            'geometry_caution':s.GEOMETRY_CAUTION,'results':results,
            'paired':[paired_dice_summary(results[0],results[1],phase) for phase in ('best','final')],
            'artifact_inventory':inventory,'artifact_inventory_sha256':p.json_sha(inventory),
            'limitations':'One fold/seed; reused validation; exploratory comparisons, no clinical/generalization claim.'}
    p.atomic_write_json(marker,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','cache','raw-root','own-root','w0','review','source-root','split'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    p.require_pinned_remote_cpu()
    if not torch.cuda.is_available():raise RuntimeError('Same reviewed CUDA audit runtime required')
    production_audit(args.root,args.cache,args.raw_root,args.own_root,args.w0,args.review,args.source_root,args.split)


if __name__=='__main__':main()

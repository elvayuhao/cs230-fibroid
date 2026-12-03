"""Bounded REAL-data preparation/profiling, NOT a model-efficacy experiment.

Must run inside a separately reviewed/charged cloud call. No Modal invocation,
automatic retry, budget mutation, test pixels, or production training here.
"""
import argparse
import math
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch

from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_store as s
from campaigns.elva_20261127 import native_training_core as c
from campaigns.elva_20261127 import native_patches as n
from fibroid import paired_continuation as p
from fibroid.frozen_bn import FrozenBNRunningStats
from fibroid.model import UNet

NAME='native_smoke_v1'
SMOKE_STEPS=8
MAX_CACHE_BYTES=24*1024**3
MAX_PROBABILITY_BYTES=2*1024**3


def workload(manifest,*,size=256,stride=128):
    """Geometry-only workload census; never choose a case using lesion labels."""
    rows=[]
    for r in manifest['patients']:
        z,y,x=r['shape_zyx']
        count=z*len(n.axis_starts(y,size,stride))*len(n.axis_starts(x,size,stride))
        rows.append({'patient':r['id'],'split':r['split'],'shape_zyx':[z,y,x],
                     'tiles':count,'voxels':z*y*x})
    validation=[r for r in rows if r['split']=='validation']
    selected=sorted(validation,key=lambda r:(-r['tiles'],-r['voxels'],r['patient']))[:3]
    return {'patients':rows,'profile_validation_ids':[r['patient'] for r in selected],
            'selection':'Three largest validation sliding workloads; geometry only, no lesion/score selection',
            'validation_tiles':sum(r['tiles'] for r in validation),
            'validation_voxels':sum(r['voxels'] for r in validation),
            'validation_probability_bytes':sum(r['voxels'] for r in validation)*4}


def estimate_bound(timing,census,*,epochs=12,steps=291):
    """Conservative estimate, NOT an auto-approved timeout or spending allowance.

Each arm: epoch0 +12 epochs +selected best +best/final independent re-inference
    =16 full validation passes. Final training probability arrays are reused.
Threefold headroom plus30min export/audit/network allowance; a reviewer must
still inspect real GPU/RAM/storage and set a bounded call explicitly.
"""
    if set(timing)!=set(n.ARMS):raise ValueError('Both smoke arm measurements required')
    total=0.
    for arm,row in timing.items():
        if row['optimizer_updates']!=SMOKE_STEPS or row['train_seconds']<=0:
            raise ValueError('Real optimizer timing incomplete')
        inference=row['validation_cases']
        if ([r['patient'] for r in inference]!=census['profile_validation_ids'] or not inference
                or any(r['seconds']<=0 or r['tiles']<1 for r in inference)):
            raise ValueError('Real full-image inference timing incomplete')
        sec_per_tile=max(r['seconds']/r['tiles'] for r in inference)
        total+=row['train_seconds']/SMOKE_STEPS*steps*epochs
        total+=sec_per_tile*census['validation_tiles']*(epochs+4)
    return {'measured_extrapolated_seconds':total,
            'candidate_timeout_seconds':int(math.ceil((3*total+1800)/300)*300),
            'headroom_multiplier':3,'fixed_export_replay_network_allowance_seconds':1800,
            'authorization':'Not a paid launch approval; separate review/reservation required'}


def synchronize(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()


def profile(train,val,metadata,cutoff,initial,census,out,*,device='cuda',protocol=None):
    """Tiny local fixtures may use smaller tensors; CLI always uses real protocol."""
    protocol=dict(q.PROTOCOL if protocol is None else protocol)
    if census['validation_probability_bytes']>MAX_PROBABILITY_BYTES:
        raise MemoryError('Full native validation exceeds the reviewed retention bound')
    out=Path(out);out.mkdir(exist_ok=False)
    split={'train':train.ids,'validation':val.ids,'test_not_loaded':train.manifest['split']['test_not_loaded']}
    timings={};reference=None;initial_sha=q.parameter_digest(initial)
    for arm in n.ARMS:
        cfg=q.config(arm,split,n.file_hash(train.root/'MANIFEST.json'),initial,cutoff,
                     {'purpose':'resource-smoke-only'},protocol={**protocol,'steps_per_epoch':SMOKE_STEPS})
        model=UNet(1,channels=tuple(cfg['model_channels'])).to(device);model.load_state_dict(initial)
        bn=FrozenBNRunningStats(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        synchronize(device);start=time.monotonic()
        trained=c.train_epoch(model,optimizer,bn,train,metadata,cfg,1,device=device,reference=reference)
        synchronize(device);elapsed=time.monotonic()-start
        p.atomic_write_json(out/(arm+'_streams.json'),trained['rows'])
        c.checkpoint(out/(arm+'_smoke_last.pt'),model,optimizer,bn,cfg,1,0,0.,trained['rows'])
        if arm=='reduced_detail':reference=trained['rows']
        model.eval();bn.enforce(model);cases=[]
        for pid in census['profile_validation_ids']:
            case=val[pid];synchronize(device);start=time.monotonic()
            probability=n.sliding_predict(model,case['image'],arm,device=device,size=cfg['patch_size'],
                stride=cfg['stride'],batch_size=cfg['batch_size'])
            synchronize(device);seconds=time.monotonic()-start
            if (probability.shape!=tuple(case['image'].shape) or not np.isfinite(probability).all()
                    or probability.min()<0 or probability.max()>1):
                raise FloatingPointError('Native real-data smoke inference invalid')
            geometry=next(r for r in census['patients'] if r['patient']==pid)
            cases.append({'patient':pid,'tiles':geometry['tiles'],'seconds':seconds,
                          'probability_bytes':probability.nbytes})
            del probability
        bn.assert_unchanged(model)
        if q.parameter_digest(initial)!=initial_sha:raise RuntimeError('Smoke altered initial W0')
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes (local tests only).
        timings[arm]={'train_seconds':elapsed,'optimizer_updates':trained['steps'],
                      'validation_cases':cases,'process_peak_rss_bytes':int(peak*(1 if sys.platform=='darwin' else 1024)),
                      'gpu_peak_allocated_bytes':int(torch.cuda.max_memory_allocated()) if str(device).startswith('cuda') else 0,
                      'initialization_sha256':initial_sha,'stream_sha256':trained['stream_sha256']}
        p.atomic_write_json(out/'TIMING_PARTIAL.json',timings)
        del model,optimizer
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return timings


def run(raw_root,cache,own_root,out,split_path,w0,review_path,source_root):
    review=q.read(review_path)
    if (review.get('status')!='approved_native_resource_smoke' or review.get('execution')!=NAME
            or review.get('training_source_sha256')!=q.TRAINING_SHA or p.source_digest()!=q.TRAINING_SHA
            or review.get('protocol')!=q.PROTOCOL or review.get('smoke_steps')!=SMOKE_STEPS
            or review.get('max_cache_bytes')!=MAX_CACHE_BYTES or review.get('test_pixels_loaded')!=0
            or review.get('user_authorized_continuation') is not True):
        raise ValueError('Explicit bounded native smoke review required')
    own_root=Path(own_root).resolve();out=Path(out).resolve();cache=Path(cache).resolve()
    if (out!=q.child(own_root,NAME+'/results') or cache!=q.child(own_root,NAME+'/cache')
            or out.exists() or cache.exists() or Path(raw_root).resolve().is_relative_to(own_root)):
        raise ValueError('Smoke input/output identity reused or unsafe')
    q.require_runtime_inventory(review['source_files'])
    q.verify_source_files(source_root,review['source_files'])
    if n.file_hash(split_path)!=review['split_file_sha256']:raise ValueError('Reviewed smoke split mismatch')
    split=q.read(split_path);p.validate_split(split,(204,36,60));initial=q.load_initial(w0)
    out.mkdir(parents=True,exist_ok=False)
    try:
        start=time.monotonic()
        manifest=s.build_cache(raw_root,cache,split,allowed_output=own_root,max_array_bytes=MAX_CACHE_BYTES)
        cache_seconds=time.monotonic()-start;q.manifest_check(manifest,split)
        train=s.NativeStore(cache,split['train'],role='train');val=s.NativeStore(cache,split['validation'],role='validation')
        metadata,cutoff=train.training_metadata();census=workload(manifest)
        p.atomic_write_json(out/'WORKLOAD.json',census)
        if census['validation_probability_bytes']>MAX_PROBABILITY_BYTES:raise MemoryError('Native validation RAM bound')
        timings=profile(train,val,metadata,cutoff,initial,census,out/'profile',device='cuda')
        train.verify_all();val.verify_all();raw=s.verify_sources(raw_root,manifest)
        q.verify_source_files(source_root,review['source_files'])
        report={'status':'native_resource_smoke_complete','execution':NAME,
                'cache_manifest_sha256':n.file_hash(cache/'MANIFEST.json'),
                'w0_file_sha256':p.W0_EXPECTED_SHA256,'review_sha256':n.file_hash(review_path),
                'source_files_sha256':p.json_sha(review['source_files']),'split_sha256':p.json_sha(split),
                'test_pixels_loaded':0,'raw_source_check':raw,'processed_array_bytes':manifest['array_bytes'],
                'cache_preparation_seconds':cache_seconds,'workload':census,'timing':timings,
                'estimate':estimate_bound(timings,census),'environment':p.numerical_environment(),
                'gpu_name':torch.cuda.get_device_name(),'small_voxel_cutoff_training_only':cutoff,
                'purpose':'Resource feasibility only. Smoke weights are NEVER used to initialize production.',
                'geometry_caution':s.GEOMETRY_CAUTION}
        p.atomic_write_json(out/'SMOKE_COMPLETE.json',report)
        return report
    except BaseException as exc:
        p.atomic_write_json(out/'FAILED.json',{'type':type(exc).__name__,'error':str(exc)})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw-root','cache','own-root','out','split','w0','review','source-root'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args();torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    p.require_pinned_remote_cpu()
    if not torch.cuda.is_available():raise RuntimeError('Real reviewed GPU required for smoke')
    run(args.raw_root,args.cache,args.own_root,args.out,args.split,args.w0,args.review,args.source_root)


if __name__=='__main__':main()

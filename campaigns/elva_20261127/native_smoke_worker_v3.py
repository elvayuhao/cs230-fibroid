"""Pure training/resource worker: intentionally no dependency on Modal SDK."""
import argparse
from pathlib import Path
import time
import torch
from campaigns.elva_20261127 import native_pipeline as q
from campaigns.elva_20261127 import native_resource_smoke as base
from campaigns.elva_20261127 import native_store as s

NAME='native_smoke_v3'
ROOT=Path('/runs/elva_campaign_20261127')
SOURCE=Path('/opt/elva')
W0=Path('/runs/elva_campaign_20261116/immutable_w0/standard_s1_fold0_best.pt')

def worker(review_path):
    """Same data/profile math as v1; only exclusive output identity changes."""
    review=q.read(review_path)
    files=review['source_files'];q.require_runtime_inventory(files);q.verify_source_files(SOURCE,files)
    if (review.get('execution')!=NAME or review.get('protocol')!=q.PROTOCOL
            or review.get('status')!='approved_native_resource_smoke'
            or review.get('smoke_steps')!=base.SMOKE_STEPS or review.get('test_pixels_loaded')!=0):
        raise ValueError('Pure-worker v3 protocol mismatch')
    if q.p.source_digest()!=q.TRAINING_SHA:raise RuntimeError('Frozen training source changed')
    for relative,sha in review['required_evidence'].items():
        if q.patches.file_hash(q.child(ROOT,relative))!=sha:raise ValueError('Pure worker prior evidence changed')
    split_path=ROOT/'paired_repair_v2/results/split_ids.json'
    split=q.read(split_path);q.p.validate_split(split,(204,36,60))
    initial=q.load_initial(W0);dest=ROOT/NAME;cache=dest/'cache';out=dest/'results'
    if out.exists() or cache.exists():raise RuntimeError('No repeated v3 smoke/cache identity')
    out.mkdir(parents=True,exist_ok=False)
    try:
        start=time.monotonic()
        manifest=s.build_cache('/data/UMD',cache,split,allowed_output=ROOT,max_array_bytes=base.MAX_CACHE_BYTES)
        cache_seconds=time.monotonic()-start;q.manifest_check(manifest,split)
        train=s.NativeStore(cache,split['train'],role='train');val=s.NativeStore(cache,split['validation'],role='validation')
        metadata,cutoff=train.training_metadata();census=base.workload(manifest)
        q.p.atomic_write_json(out/'WORKLOAD.json',census)
        if census['validation_probability_bytes']>base.MAX_PROBABILITY_BYTES:raise MemoryError('Native validation RAM bound')
        timings=base.profile(train,val,metadata,cutoff,initial,census,out/'profile',device='cuda')
        train.verify_all();val.verify_all();raw=s.verify_sources('/data/UMD',manifest)
        q.verify_source_files(SOURCE,files)
        report={'status':'native_resource_smoke_complete','execution':NAME,
            'cache_manifest_sha256':q.patches.file_hash(cache/'MANIFEST.json'),
            'w0_file_sha256':q.p.W0_EXPECTED_SHA256,'review_sha256':q.patches.file_hash(review_path),
            'source_files_sha256':q.p.json_sha(files),'split_sha256':q.p.json_sha(split),
            'test_pixels_loaded':0,'raw_source_check':raw,'processed_array_bytes':manifest['array_bytes'],
            'canonical_cache':str(cache.resolve()),'cache_preparation_seconds':cache_seconds,
            'workload':census,'timing':timings,'estimate':base.estimate_bound(timings,census),
            'environment':q.p.numerical_environment(),'gpu_name':torch.cuda.get_device_name(),
            'small_voxel_cutoff_training_only':cutoff,'geometry_caution':s.GEOMETRY_CAUTION,
            'purpose':'Resource feasibility only; never reuse these smoke weights in production.'}
        q.p.atomic_write_json(out/'SMOKE_COMPLETE.json',report)
    except BaseException as exc:
        q.p.atomic_write_json(out/'FAILED.json',{'type':type(exc).__name__,'error':str(exc)})
        raise



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker-review',required=True);args=parser.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    q.p.require_pinned_remote_cpu()
    if not torch.cuda.is_available():raise RuntimeError('Reviewed CUDA smoke required')
    worker(args.worker_review)


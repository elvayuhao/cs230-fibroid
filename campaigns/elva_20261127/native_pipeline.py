"""Native-detail production orchestration. No implicit Modal launch or retry.

The cloud wrapper must supply a reviewed, immutable source bundle. This module
does not reserve money and cannot by itself authorize paid execution.
"""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch

from campaigns.elva_20261127 import native_runner as runner
from campaigns.elva_20261127 import native_store as store
from campaigns.elva_20261127 import native_patches as patches
from campaigns.elva_20261127.efficiency_runner import parameter_digest
from fibroid import paired_continuation as p
from fibroid.model import UNet

EXECUTION = runner.EXECUTION
TRAINING_SHA = '4014c054a0044e233a8ad0ab4eef8217f2f0c5cb7e545c9ab6478ba7d2754540'
PROTOCOL = dict(epochs=12, steps_per_epoch=291, batch_size=16, patch_size=256,
                stride=128, model_channels=[32, 64, 128, 256], seed=0,
                lr=1e-4, weight_decay=1e-4, threshold=.5,
                initialization='raw_w0', frozen_bn_running_stats=True,
                bn_affine_trainable=True)
NORMALIZATION = 'per-volume clip .5/99.5 percentiles, z-score, float32; no resizing'
RUNTIME_FILES = tuple('campaigns/elva_20261127/'+name for name in (
    'native_pipeline.py','native_runner.py','native_training_core.py','native_store.py',
    'native_patches.py','native_artifact_audit.py','audit_native.py','native_resource_smoke.py',
    'efficiency_runner.py','audit_pilot.py'))


def read(path):
    return json.loads(Path(path).read_text())


def child(root, relative):
    """Canonicalize BOTH sides: Modal volume mounts may be symlinks."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('Native evidence path escapes its bound root')
    return path


def verify_source_files(root, inventory):
    if not inventory or not all(isinstance(v, str) and len(v) == 64 for v in inventory.values()):
        raise ValueError('Explicit native source inventory required')
    for relative, sha in inventory.items():
        if patches.file_hash(child(root, relative)) != sha:
            raise ValueError('Native source changed: ' + relative)
    return p.json_sha(inventory)


def require_runtime_inventory(inventory):
    if not set(RUNTIME_FILES).issubset(inventory):
        raise ValueError('Complete native runtime source binding required')


def load_initial(w0, *, expected_sha=p.W0_EXPECTED_SHA256, channels=(32,64,128,256)):
    before = patches.file_hash(w0)
    if before != expected_sha:
        raise ValueError('Original immutable W0 file hash mismatch')
    ck = torch.load(w0, map_location='cpu', weights_only=False)
    model = UNet(1, channels=tuple(channels))
    model.load_state_dict(ck['model'], strict=True)
    initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if patches.file_hash(w0) != before or any(not torch.isfinite(v).all() for v in initial.values()):
        raise ValueError('Changed or nonfinite native W0')
    return initial


def metadata_proof(metadata):
    """Compact binding of ALL positive coordinates; no huge JSON coordinate list."""
    rows = []
    for row in metadata:
        positives = []
        for z, coords in sorted(row['positive_centers'].items()):
            array = np.asarray(coords, dtype=np.int32)
            positives.append({'slice':z, 'count':len(array),
                              'sha256':runner.c.tensor_digest(torch.from_numpy(array))})
        rows.append({'id':row['id'], 'shape':row['shape'], 'positive_coordinates':positives})
    return {'patients':rows, 'sha256':p.json_sha(rows), 'selection':'TRAIN labels only; all positive pixels'}


def manifest_check(manifest, split):
    p.validate_split(split)
    if (manifest['split'] != split or manifest['split_sha256'] != p.json_sha(split)
            or manifest['normalization'] != NORMALIZATION or manifest['test_pixels_loaded'] != 0
            or [r['id'] for r in manifest['patients']] != split['train'] + split['validation']):
        raise ValueError('Native raw-cache protocol mismatch')
    for row in manifest['patients']:
        role = 'train' if row['id'] in split['train'] else 'validation'
        if (row['split'] != role or row['geometry_caution'] != store.GEOMETRY_CAUTION
                or len(row['shape_zyx']) != 3 or min(row['shape_zyx']) < 1
                or not np.isfinite(row['spacing_xyz']).all() or min(row['spacing_xyz']) <= 0
                or row['voxel_ml'] <= 0 or not np.isfinite(row['voxel_ml'])):
            raise ValueError('Native geometry/scope invalid')


def config(arm, split, manifest_sha, initial, cutoff, binding, *, protocol=None):
    """Small protocol injection is for local real-loop tests; CLI fixes PROTOCOL."""
    if arm not in patches.ARMS or cutoff is None or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('Native arm or TRAIN cutoff invalid')
    return {**(PROTOCOL if protocol is None else protocol), 'execution':EXECUTION, 'arm':arm,
            'train_ids':split['train'], 'validation_ids':split['validation'],
            'test_not_loaded':split['test_not_loaded'], 'split_sha256':p.json_sha(split),
            'cache_manifest_sha256':manifest_sha, 'initialization_sha256':parameter_digest(initial),
            'small_voxel_cutoff_training_only':cutoff, 'provenance':binding,
            'normalization':NORMALIZATION, 'grid':'native voxel index',
            'geometry_caution':store.GEOMETRY_CAUTION,
            'detail_order':'native crop -> view transform -> shared augmentation',
            'inference':'full-image sliding; no GT-guided crops', 'fold':0}


def execute_two_arms(train, val, metadata, cutoff, initial, out, configs, *, device='cuda',
                     sink_factory=runner.Sink):
    """No source, budget or launch acceptance here; strict preflight is in main."""
    out = Path(out)
    if ([c['arm'] for c in configs] != list(patches.ARMS)
            or {k:v for k,v in configs[0].items() if k!='arm'} !=
               {k:v for k,v in configs[1].items() if k!='arm'}):
        raise ValueError('Exactly two matched native configs required')
    out.mkdir(parents=True, exist_ok=False)
    initial_hash = parameter_digest(initial)
    try:
        torch.save(initial, out/'initialization.pt')
        p.atomic_write_json(out/'configs.json', configs)
        p.atomic_write_json(out/'training_metadata_proof.json', metadata_proof(metadata))
        summaries = []
        for cfg in configs:
            if parameter_digest(initial) != initial_hash:
                raise RuntimeError('Native W0 mutated between arms')
            reference = None if cfg['arm']=='reduced_detail' else out/'reduced_detail'
            summaries.append(runner.train_arm(train,val,metadata,cutoff,initial,out/cfg['arm'],cfg,
                device=device,reference=reference,sink_factory=sink_factory))
        p.atomic_write_json(out/'TWO_ARMS_COMPLETE.json', {'status':'training_complete_audit_pending',
            'execution':EXECUTION, 'arms':summaries, 'test_pixels_loaded':0,
            'initialization_sha256':initial_hash})
        return summaries
    except BaseException as exc:
        p.atomic_write_json(out/'FAILED.json', {'type':type(exc).__name__, 'error':str(exc)})
        raise


def production_preflight(review, *, source_root, raw_root, cache, own_root, out, split_path, w0):
    """No permissive allow-any flags in the production entrypoint."""
    roots = [Path(pth).resolve() for pth in (raw_root,cache,own_root,out)]
    raw_root, cache, own_root, out = roots
    if (review.get('status') != 'approved_native_detail_pilot' or review.get('execution') != EXECUTION
            or review.get('protocol') != PROTOCOL or review.get('training_source_sha256') != TRAINING_SHA
            or p.source_digest() != TRAINING_SHA or review.get('test_pixels_loaded') != 0
            or review.get('arms') != list(patches.ARMS)
            or review.get('user_authorized_continuation') is not True):
        raise ValueError('Native production review/protocol required')
    if (out != child(own_root, EXECUTION+'/results') or out.exists()
            or not cache.is_relative_to(own_root) or cache==own_root
            or raw_root.is_relative_to(own_root) or own_root.is_relative_to(raw_root)):
        raise ValueError('Native production output/input identity invalid')
    require_runtime_inventory(review['source_files'])
    verify_source_files(source_root, review['source_files'])
    if (patches.file_hash(split_path) != review['split_file_sha256']
            or patches.file_hash(w0) != p.W0_EXPECTED_SHA256
            or patches.file_hash(cache/'MANIFEST.json') != review['cache_manifest_sha256']):
        raise ValueError('Native split/cache/W0 identity mismatch')
    split = read(split_path); p.validate_split(split, (204,36,60))
    manifest = read(cache/'MANIFEST.json'); manifest_check(manifest,split)
    if str(cache) != str(Path(review['canonical_cache']).resolve()):
        raise ValueError('Native reviewed cache path mismatch')
    smoke = child(own_root, review['smoke_evidence_relative'])
    if patches.file_hash(smoke) != review['smoke_evidence_sha256']:
        raise ValueError('Bounded real-data resource evidence required')
    evidence = read(smoke)
    if (evidence.get('status')!='native_resource_smoke_complete'
            or evidence.get('cache_manifest_sha256')!=review['cache_manifest_sha256']
            or evidence.get('w0_file_sha256')!=p.W0_EXPECTED_SHA256
            or evidence.get('test_pixels_loaded')!=0):
        raise ValueError('Native smoke provenance invalid')
    return split,manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('review','source-root','raw-root','cache','own-root','out','split','w0'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args();review=read(args.review)
    split,manifest=production_preflight(review,source_root=args.source_root,raw_root=args.raw_root,
        cache=args.cache,own_root=args.own_root,out=args.out,split_path=args.split,w0=args.w0)
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);random.seed(0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    p.require_pinned_remote_cpu()
    if not torch.cuda.is_available():raise RuntimeError('Reviewed CUDA resource required')
    store.verify_sources(args.raw_root,manifest)
    train=store.NativeStore(args.cache,split['train'],role='train')
    val=store.NativeStore(args.cache,split['validation'],role='validation')
    train.verify_all();val.verify_all();metadata,cutoff=train.training_metadata()
    initial=load_initial(args.w0)
    binding={'review_sha256':patches.file_hash(args.review), 'source_files_sha256':p.json_sha(review['source_files']),
             'training_source_sha256':TRAINING_SHA,'w0_file_sha256':p.W0_EXPECTED_SHA256,
             'split_file_sha256':review['split_file_sha256'], 'environment':p.numerical_environment()}
    configs=[config(arm,split,review['cache_manifest_sha256'],initial,cutoff,binding) for arm in patches.ARMS]
    execute_two_arms(train,val,metadata,cutoff,initial,args.out,configs)
    # Completion of optimization is not scientific acceptance. The independent
    # auditor must still check source, raw/cache bytes, all outputs and streams.
    verify_source_files(args.source_root,review['source_files'])
    p.atomic_write_json(Path(args.out)/'RAW_RECHECK.json',store.verify_sources(args.raw_root,manifest))


if __name__ == '__main__':
    main()
